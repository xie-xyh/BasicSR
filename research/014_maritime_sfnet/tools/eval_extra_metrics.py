"""Compute LPIPS-VGG on saved official OWH test images + live fold_reparam() benchmark.

Usage:
    CUDA_VISIBLE_DEVICES=1 python research/014_maritime_sfnet/tools/eval_extra_metrics.py \
        --official-cfg options/test/MaritimeSFNet/test_MaritimeSFNet_014d_owh_official.yml
"""
import argparse
import copy
import json
import time
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
import yaml
from torchvision.transforms.functional import normalize

from basicsr.archs import build_network
from basicsr.utils import img2tensor

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_rgb_norm(path: Path) -> torch.Tensor:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'Failed to read image: {path}')
    img = img.astype(np.float32) / 255.0
    t = img2tensor(img, bgr2rgb=True, float32=True)
    normalize(t, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], inplace=True)
    return t.unsqueeze(0)


@torch.no_grad()
def evaluate_lpips(cfg: dict, results_dir: Path) -> dict:
    loss_fn = lpips.LPIPS(net='vgg').cuda().eval()
    exp_name = cfg['name']
    suffix = cfg['val'].get('suffix') or exp_name
    out = {}
    for _, ds in sorted(cfg['datasets'].items()):
        ds_name = ds['name']
        gt_dir = REPO_ROOT / ds['dataroot_gt']
        rest_dir = results_dir / 'visualization' / ds_name
        gt_files = sorted(p for p in gt_dir.iterdir() if p.is_file())
        vals = []
        for gt_path in gt_files:
            stem = gt_path.stem
            cand = rest_dir / f'{stem}_{suffix}.png'
            if not cand.is_file():
                cand = rest_dir / f'{stem}.png'
            if not cand.is_file():
                raise FileNotFoundError(f'Missing restored image for {gt_path.name} in {rest_dir}')
            t_gt = _load_rgb_norm(gt_path).cuda(non_blocking=True)
            t_sr = _load_rgb_norm(cand).cuda(non_blocking=True)
            vals.append(float(loss_fn(t_sr, t_gt).item()))
        out[ds_name] = {
            'count': len(vals),
            'lpips_vgg_mean': round(float(np.mean(vals)), 6),
            'lpips_vgg_std': round(float(np.std(vals)), 6),
        }
        print(f'  [{ds_name}] n={len(vals)} | LPIPS(VGG) = {out[ds_name]["lpips_vgg_mean"]:.6f}')
    return out


@torch.no_grad()
def benchmark_fold_reparam(cfg: dict) -> dict:
    ckpt_path = REPO_ROOT / cfg['path']['pretrain_network_g']
    param_key = cfg['path'].get('param_key_g', 'params_ema')
    net = build_network(cfg['network_g'])
    sd = torch.load(ckpt_path, map_location='cpu')
    net.load_state_dict(sd[param_key], strict=True)
    net = net.cuda().eval()

    params_train = sum(p.numel() for p in net.parameters())
    net_folded = copy.deepcopy(net)
    net_folded.fold_reparam()
    params_folded = sum(p.numel() for p in net_folded.parameters())

    torch.manual_seed(0)
    x = torch.rand(1, 3, 512, 512, device='cuda')
    y_raw = net(x)
    y_fold = net_folded(x)
    max_diff = float((y_raw - y_fold).abs().max().item())

    def _bench(model, n_warm=20, n_runs=100):
        for _ in range(n_warm):
            _ = model(x)
        torch.cuda.synchronize()
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        med = float(np.median(times))
        return round(med, 3), round(1000.0 / med, 2)

    ms_raw, fps_raw = _bench(net)
    ms_fold, fps_fold = _bench(net_folded)
    gpu_name = torch.cuda.get_device_name(0)
    res = {
        'gpu': gpu_name,
        'input_shape': [1, 3, 512, 512],
        'params_train': params_train,
        'params_folded': params_folded,
        'param_reduction_pct': round((1.0 - params_folded / params_train) * 100.0, 2),
        'fold_max_abs_diff': max_diff,
        'latency_raw_ms': ms_raw,
        'fps_raw': fps_raw,
        'latency_folded_ms': ms_fold,
        'fps_folded': fps_fold,
    }
    print(f'  [fold_reparam @ {gpu_name}] {params_train/1e6:.3f}M -> {params_folded/1e6:.3f}M '
          f'(-{res["param_reduction_pct"]}%), max_diff={max_diff:.2e}, '
          f'raw={ms_raw} ms ({fps_raw} FPS) -> folded={ms_fold} ms ({fps_fold} FPS)')
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--official-cfg', required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.official_cfg).read_text())
    results_dir = REPO_ROOT / 'results' / cfg['name']
    assert results_dir.is_dir(), f'Official results dir not found: {results_dir}'

    print(f'=== Extra Evaluation for {cfg["name"]} ===')
    lpips_res = evaluate_lpips(cfg, results_dir)
    fold_res = benchmark_fold_reparam(cfg)
    summary = {'exp_name': cfg['name'], 'lpips': lpips_res, 'fold_benchmark': fold_res}
    out_path = results_dir / 'eval_extra_summary.json'
    out_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Saved extra summary to {out_path}')


if __name__ == '__main__':
    main()
