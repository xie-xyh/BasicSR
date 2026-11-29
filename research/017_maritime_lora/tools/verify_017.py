"""Verification, unit tests, gradient-balance audit, and VRAM profiler for 017 MaritimeLoRA.

Run on hust GPU 1:
    CUDA_VISIBLE_DEVICES=1 python research/017_maritime_lora/tools/verify_017.py --profile
"""
import argparse
import copy
import time
from pathlib import Path

import torch
import yaml

from basicsr.archs.maritime_lora_arch import MaritimeLoRANet
from basicsr.data import build_dataset
from basicsr.losses import build_loss
from basicsr.models import build_model

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_lora_modes_and_merge(device):
    bb_opt = dict(
        widths=[24, 48, 96], depths=[1, 1, 3], use_reparam=True, use_cd=True,
        channel_spatial_attn=True, use_aniso_lk=True, lfm_cutoff_img=0.025,
        lfm_edge_img=0.01, lfm_mod_grids=[8, 16], lk_strip=15, lk_square=7,
        fcsf_scene_context=True, fcsf_alpha_bias=-1.2, basr_symmetric=True,
        basr_scene_gate=True, basr_g_max=4.0, use_l2_aniso_lk=True,
        l2_lk_strip=9, l2_lk_square=5, use_mimo_input=True, use_deep_supervision=False)
    x = torch.rand(2, 3, 97, 113, device=device)

    for mode in ('physics_4groups', 'physics_gated', 'dual_lora', 'full_plus_physics', 'uniform_all'):
        net = MaritimeLoRANet(backbone_opt=bb_opt, lora_mode=mode, rank=8).to(device).eval()
        summary = net.lora_param_summary()
        with torch.no_grad():
            y_init = net(x)
            with net.disable_lora():
                y_base = net(x)
        init_diff = float((y_init - y_base).abs().max().item())
        assert init_diff == 0.0, f'{mode}: step-0 identity failed ({init_diff})'

        # Perturb lora_b and gates, then verify lossless merge_lora()
        with torch.no_grad():
            for n, p in net.named_parameters():
                if p.requires_grad:
                    p.normal_(0.0, 0.05)
            y_before = net(x)
            net.merge_lora()
            y_after = net(x)
        merge_diff = float((y_before - y_after).abs().max().item())
        assert merge_diff < 5e-5, f'{mode}: merge_lora diff too large ({merge_diff})'
        print(f'[PASS] mode={mode:18s} layers={summary["num_lora_layers"]:2d} '
              f'trainable={summary["trainable_params"]:7,d} ({summary["trainable_pct"]:5.2f}%) '
              f'init_diff={init_diff:.2e} merge_diff={merge_diff:.2e}')


def profile_real_config(cfg_path: Path, device):
    print(f'\n--- Profiling real config: {cfg_path.name} ---')
    opt = yaml.safe_load((REPO_ROOT / cfg_path).read_text())
    opt['is_train'] = True
    opt['dist'] = False
    opt['rank'] = 0
    opt['world_size'] = 1
    opt['path'] = dict(opt.get('path', {}))
    opt['path']['experiments_root'] = '/tmp/verify_017_exp'
    opt['path']['models'] = '/tmp/verify_017_exp/models'
    opt['path']['training_states'] = '/tmp/verify_017_exp/training_states'

    # Check dataset
    ds_opt = dict(opt['datasets']['train'])
    ds_opt['phase'] = 'train'
    ds_opt['scale'] = 1
    ds = build_dataset(ds_opt)
    print(f'Dataset {ds_opt["name"]}: len={len(ds)}, keys={list(ds[0].keys())}')

    # Build model on GPU
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model(opt)
    bare = model.get_bare_model(model.net_g)
    s = bare.lora_param_summary()
    print(f'Real 014d LoRA summary: {s}')

    # Verify exact step-0 identity on real 014d weights
    bs = int(ds_opt['batch_size_per_gpu'])
    batch = {k: [] for k in ds[0].keys() if isinstance(ds[0][k], torch.Tensor)}
    for i in range(bs):
        item = ds[i]
        for k in batch:
            batch[k].append(item[k])
    batch = {k: torch.stack(v, dim=0) for k, v in batch.items()}

    with torch.no_grad():
        lq = batch['lq'].to(device)
        y0 = bare(lq)
        with bare.disable_lora():
            z0 = bare(lq)
        id_err = float((y0 - z0).abs().max().item())
    assert id_err == 0.0, f'014d step-0 identity diff={id_err}'
    print(f'[PASS] Real 014d folded step-0 identity max_diff={id_err:.2e}')

    # Run 4 real optimize_parameters steps and measure speed & VRAM
    t0 = time.time()
    for it in range(1, 5):
        model.feed_data(batch)
        model.optimize_parameters(it)
    torch.cuda.synchronize(device)
    dt = (time.time() - t0) / 4.0
    alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    resv_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    logs = {k: round(float(v), 5) for k, v in model.get_current_log().items()}
    print(f'[PASS] 4 iters: {dt:.3f} s/iter | peak alloc={alloc_gb:.2f} GiB | resv={resv_gb:.2f} GiB')
    print(f'       losses/diags @ iter4: {logs}')

    # Check gradient flow: trainable params updated, frozen backbone unchanged
    trainable_nz = sum(1 for p in bare.parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0)
    trainable_tot = sum(1 for p in bare.parameters() if p.requires_grad)
    frozen_with_grad = sum(1 for p in bare.parameters() if (not p.requires_grad) and p.grad is not None)
    assert frozen_with_grad == 0, f'Frozen backbone got grad on {frozen_with_grad} tensors!'
    print(f'[PASS] Grad audit: trainable active={trainable_nz}/{trainable_tot}, frozen_with_grad={frozen_with_grad}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', action='store_true')
    parser.add_argument(
        '--cfg', default='options/train/MaritimeLoRA/train_MaritimeLoRA_017c_dual_gated.yml', type=Path)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_lora_modes_and_merge(device)
    if args.profile:
        profile_real_config(args.cfg, device)


if __name__ == '__main__':
    main()
