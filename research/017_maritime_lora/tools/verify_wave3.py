"""Full-stack verification for 016b/c (3-class CoOp prompts) & 017 Wave-3 (CLIP Surgery / RN101 / Anti-Grain LoRA)."""
import tempfile
from pathlib import Path

import torch
import yaml

import basicsr
from basicsr.archs import build_network
from basicsr.archs.haze_prompt_arch import HazePromptLearner
from basicsr.data import build_dataset
from basicsr.losses import build_loss


def main():
    print(f'basicsr version: {basicsr.__version__}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    clip_root = 'experiments/pretrained_models/clip'

    # 1. Verify 016b (RN101 3-class CoOp) forward, backward, anchor reg, export, reload
    for c_name in ('RN101', 'ViT-B/32'):
        learner = HazePromptLearner(
            clip_model=c_name,
            clip_download_root=clip_root,
            context_length=8,
            num_classes=3,
            learn_context_only=True,
            init_texts=[
                'hazy foggy maritime photo over water',
                'clear crisp natural maritime photo over water',
                'grainy noisy maritime photo with color blotches and artifacts',
            ],
            temperature=30.0,
        ).to(device)
        trainable = [p for p in learner.parameters() if p.requires_grad]
        assert len(trainable) == 1 and trainable[0].shape == (3, 8, 512), f'Bad trainable: {[p.shape for p in trainable]}'
        x = torch.randn(2, 3, 224, 224, device=device)
        logits = learner(x)
        assert logits.shape == (2, 3) and torch.isfinite(logits).all()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 2], device=device)) + 0.1 * learner.prompt_anchor_l2()
        loss.backward()
        assert trainable[0].grad is not None and trainable[0].grad.abs().sum() > 0

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'haze_prompt.pth'
            learner.export_coa_prompt(str(p))
            with torch.no_grad():
                tf_ref = learner.encode_text(normalize=True)
            reloaded = HazePromptLearner(
                clip_model=c_name,
                clip_download_root=clip_root,
                context_length=8,
                num_classes=3,
                prompt_init=str(p),
            ).to(device).eval()
            with torch.no_grad():
                tf_rel = reloaded.encode_text(normalize=True)
            diff = float((tf_ref - tf_rel).abs().max().item())
            assert diff < 5e-3, f'Reload diff too large for {c_name}: {diff}'
            print(f'[PASS] 016 CoOp-3c ({c_name}): logits={tuple(logits.shape)}, reload_max_diff={diff:.2e}')

    # 2. Verify UnpairedHazePromptDataset 3-class artifact generation
    cfg_016b = yaml.safe_load(Path('options/train/HazePrompt/train_HazePrompt_016b_rn101_coop3.yml').read_text())
    tr_opt = dict(cfg_016b['datasets']['train'], phase='train')
    ds = build_dataset(tr_opt)
    seen_labels = set()
    for i in range(0, len(ds), max(1, len(ds) // 15)):
        s = ds[i]
        assert s['lq'].shape == (3, 224, 224) and torch.isfinite(s['lq']).all()
        seen_labels.add(int(s['label'].item()))
        if len(seen_labels) == 3:
            break
    assert seen_labels == {0, 1, 2}, f'Expected 3 classes, got {seen_labels}'
    print(f'[PASS] UnpairedHazePromptDataset 3-class: len={len(ds)}, labels={sorted(seen_labels)}')

    # 3. Verify 015e strict load + lowfreq_physics & lowfreq_physics_affine step-0 identity + gradient flow
    cfg_015e = yaml.safe_load(Path('options/train/MaritimeSFNet/train_MaritimeSFNet_015e_owh_100k_ddp.yml').read_text())
    bb_opt = dict(cfg_015e['network_g'])
    bb_opt['activation_checkpointing'] = False
    ckpt_015e = 'experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth'
    assert Path(ckpt_015e).is_file(), f'Missing {ckpt_015e}'

    for mode in ('lowfreq_physics', 'lowfreq_physics_affine'):
        net = build_network(dict(
            type='MaritimeLoRANet',
            backbone_opt=bb_opt,
            backbone_ckpt=ckpt_015e,
            backbone_param_key='params_ema',
            lora_mode=mode,
            rank=8,
            smooth_affine_opt=dict(hidden=32, grids=(8, 16)),
        )).to(device)
        s = net.lora_param_summary()
        assert s['full_rank_layers'] == 0, f'Unexpected full_rank_layers in {mode}: {s}'
        img = torch.rand(1, 3, 256, 256, device=device)
        with torch.no_grad():
            y_lora = net(img)
            with net.disable_lora():
                y_base = net(img)
            id_err = float((y_lora - y_base).abs().max().item())
        assert id_err == 0.0, f'Step-0 identity failed for {mode}: {id_err}'
        print(f'[PASS] MaritimeLoRANet({mode}) on 015e: trainable={s["trainable_params"]:,d} ({s["trainable_pct"]:.2f}%), full_rank=0, init_err={id_err:.2e}')

    # 4. Verify CLIPRN101PerceptualLoss + MaritimeCLIPGuidanceLoss (RN101, CS-RN101, CS-ViT-B/32) + AntiGrainGuardLoss
    l_cmse = build_loss(dict(type='CLIPRN101PerceptualLoss', loss_weight=1.0, clip_download_root=clip_root)).to(device)
    l_ag = build_loss(dict(type='AntiGrainGuardLoss')).to(device)
    x_h = torch.rand(2, 3, 256, 256, device=device)
    z0 = torch.rand(2, 3, 256, 256, device=device)
    for spec in ('RN101', 'CS-RN101', 'CS-ViT-B/32'):
        l_guide = build_loss(dict(
            type='MaritimeCLIPGuidanceLoss',
            clip_model=spec,
            prompt_source='zero_shot',
            bank_name='maritime_ortho_3c',
            clip_download_root=clip_root,
        )).to(device)
        y = z0.clone().detach().requires_grad_(True)
        lp, lh, la, diag = l_guide(y, x_h, z0)
        lm = l_cmse(y, z0)
        lag_hf, lag_ch, lag_r = l_ag(y, z0)
        tot = lp + lh + la + lm + lag_hf + lag_ch + lag_r
        tot.backward()
        assert torch.isfinite(tot) and y.grad is not None and torch.isfinite(y.grad).all() and y.grad.abs().sum() > 0
        print(f'[PASS] Losses({spec}): lp={lp.item():.4f} lh={lh.item():.4f} la={la.item():.4f} lm={lm.item():.4f} grad_norm={y.grad.norm().item():.4f}')

    print('\nALL WAVE-3 VERIFICATIONS PASSED!')


if __name__ == '__main__':
    main()
