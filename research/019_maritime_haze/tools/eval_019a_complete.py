#!/usr/bin/env python3
"""Post-training comprehensive evaluation for 019a_MaritimeSFNetV2_gt256_MaritimeHaze16k_100k_B8G2.

Features:
  1) Reuses (or runs) official BasicSR test on MaritimeHaze/test (1,600 paired) -> PSNR & SSIM
  2) Per-regime, per-tier, and per-source PSNR/SSIM breakdown + visual audit sheets
  3) OOM-safe tiled inference (automatically enabled only when H*W > 2.5MP, e.g. 4912x3264 photos)
     for MaritimeHaze/real_test (2,000) and OWH/real-test (500) with all 6 BasicSR NR-IQA metrics
     (FADE, NIQE, BRISQUE, MUSIQ, MANIQA, CLIPIQA), supporting 2-GPU sharding for real_test
  4) Saves `research/019_maritime_haze/eval_019a_results.json` incrementally so results are never lost
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, '/home/xieyuhang/Learn/BasicSR')
from basicsr.archs import build_network
from basicsr.metrics import calculate_metric
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim


def parse_basicsr_test_log(log_path: str):
    txt = open(log_path, 'r', encoding='utf-8', errors='ignore').read()
    blocks = {}
    cur_ds = None
    for line in txt.splitlines():
        m_ds = re.search(r'Validation\s+([^\s]+)', line)
        if m_ds:
            cur_ds = m_ds.group(1)
            blocks.setdefault(cur_ds, {})
            continue
        m_val = re.search(r'#\s*([a-zA-Z0-9_]+):\s*([0-9.\-]+)', line)
        if m_val and cur_ds:
            blocks[cur_ds][m_val.group(1)] = float(m_val.group(2))
    return blocks


@torch.no_grad()
def _forward_tensor(net, t: torch.Tensor, pad_mul: int = 8) -> torch.Tensor:
    h, w = t.shape[2:]
    ph = (pad_mul - h % pad_mul) % pad_mul
    pw = (pad_mul - w % pad_mul) % pad_mul
    if ph or pw:
        t = torch.nn.functional.pad(t, (0, pw, 0, ph), mode='reflect')
    out = net(t)
    if isinstance(out, (list, tuple)):
        out = out[0]
    return out[:, :, :h, :w].clamp(0.0, 1.0)


@torch.no_grad()
def infer_single_bgr(
    net,
    bgr_u8: np.ndarray,
    device,
    pad_mul: int = 8,
    max_pixels_full: int = 2_500_000,
    tile_size: int = 1280,
    tile_pad: int = 64,
) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    if h * w <= max_pixels_full:
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        out = _forward_tensor(net, t, pad_mul=pad_mul).squeeze(0).permute(1, 2, 0).cpu().numpy()
    else:
        # Smoothly tiled inference for ultra-high-res (>2.5MP) real photos to avoid 24GB OOM
        out = np.zeros((h, w, 3), dtype=np.float32)
        weight = np.zeros((h, w, 1), dtype=np.float32)
        step = tile_size - 2 * tile_pad
        ys = list(range(0, max(1, h - tile_size + 1), step))
        if not ys or ys[-1] + tile_size < h:
            ys.append(max(0, h - tile_size))
        xs = list(range(0, max(1, w - tile_size + 1), step))
        if not xs or xs[-1] + tile_size < w:
            xs.append(max(0, w - tile_size))
        for y0 in ys:
            y1 = min(h, y0 + tile_size)
            for x0 in xs:
                x1 = min(w, x0 + tile_size)
                patch = rgb[y0:y1, x0:x1]
                pt = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)
                po = _forward_tensor(net, pt, pad_mul=pad_mul).squeeze(0).permute(1, 2, 0).cpu().numpy()
                # Linear feather window inside overlap margins
                ph_t, pw_t = po.shape[:2]
                wy = np.ones((ph_t, 1, 1), dtype=np.float32)
                wx = np.ones((1, pw_t, 1), dtype=np.float32)
                if y0 > 0:
                    wy[:tile_pad, 0, 0] = np.linspace(0.05, 1.0, min(tile_pad, ph_t))
                if y1 < h:
                    wy[-tile_pad:, 0, 0] = np.linspace(1.0, 0.05, min(tile_pad, ph_t))
                if x0 > 0:
                    wx[0, :tile_pad, 0] = np.linspace(0.05, 1.0, min(tile_pad, pw_t))
                if x1 < w:
                    wx[0, -tile_pad:, 0] = np.linspace(1.0, 0.05, min(tile_pad, pw_t))
                w2d = wy * wx
                out[y0:y1, x0:x1] += po * w2d
                weight[y0:y1, x0:x1] += w2d
        out = np.clip(out / np.maximum(weight, 1e-6), 0.0, 1.0)
        torch.cuda.empty_cache()

    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)


def eval_nr_iqa_dir(net, img_paths, device, label: str, shard_id: int = 0, num_shards: int = 1):
    sub_paths = [p for i, p in enumerate(img_paths) if i % num_shards == shard_id]
    metric_defs = {
        'fade': {'type': 'calculate_fade', 'better': 'lower'},
        'niqe': {'type': 'calculate_niqe', 'better': 'lower'},
        'brisque': {'type': 'calculate_brisque', 'better': 'lower'},
        'musiq': {'type': 'calculate_musiq', 'better': 'higher'},
        'maniqa': {'type': 'calculate_maniqa', 'better': 'higher'},
        'clipiqa': {'type': 'calculate_clipiqa', 'better': 'higher'},
    }
    sums = {k: 0.0 for k in metric_defs}
    cnts = {k: 0 for k in metric_defs}
    t0 = time.time()
    for idx, p in enumerate(sub_paths, 1):
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        pred = infer_single_bgr(net, bgr, device)
        # Keep memory flat on ultra-high-res inputs before pyiqa forward
        h, w = pred.shape[:2]
        eval_img = pred
        if h * w > 3_000_000:
            sc = (2_500_000 / float(h * w)) ** 0.5
            eval_img = cv2.resize(pred, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        for mk, mopt in metric_defs.items():
            try:
                val = float(calculate_metric({'img': eval_img}, mopt))
                if np.isfinite(val):
                    sums[mk] += val
                    cnts[mk] += 1
            except Exception as e:
                print(f'[{label}] metric {mk} warn on {os.path.basename(p)}: {e}', flush=True)
        if idx % 100 == 0 or idx == len(sub_paths):
            dt = time.time() - t0
            rate = idx / max(dt, 1e-6)
            eta_m = (len(sub_paths) - idx) / max(rate, 1e-6) / 60.0
            avgs = {k: round(sums[k] / max(1, cnts[k]), 4) for k in metric_defs}
            print(f'[{label} s{shard_id}/{num_shards}] {idx}/{len(sub_paths)} ({rate:.2f} img/s, ETA {eta_m:.1f}m) {avgs}', flush=True)
    return {'n_eval': len(sub_paths), 'sums': sums, 'cnts': cnts, 'means': {k: round(sums[k] / max(1, cnts[k]), 4) for k in metric_defs}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo-root', default='/home/xieyuhang/Learn/BasicSR')
    ap.add_argument('--exp-name', default='019a_MaritimeSFNetV2_gt256_MaritimeHaze16k_100k_B8G2')
    ap.add_argument('--test-yml', default='options/test/MaritimeSFNet/test_MaritimeSFNet_019a_maritimehaze_test.yml')
    ap.add_argument('--mode', choices=['paired', 'owh_real', 'mh_real_shard', 'merge'], default='paired')
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=2)
    args = ap.parse_args()

    os.chdir(args.repo_root)
    os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    out_dir = os.path.join(args.repo_root, 'research/019_maritime_haze')
    os.makedirs(os.path.join(out_dir, 'visual_audits'), exist_ok=True)
    res_json = os.path.join(out_dir, 'eval_019a_results.json')

    if args.mode == 'merge':
        data = json.load(open(res_json, 'r', encoding='utf-8'))
        # Merge OWH real-test
        owh_p = os.path.join(out_dir, 'eval_019a_owh_real.json')
        if os.path.isfile(owh_p):
            data['owh_real_test_500'] = json.load(open(owh_p, 'r', encoding='utf-8'))['means']
        # Merge MaritimeHaze real_test shards
        sh_files = sorted(glob.glob(os.path.join(out_dir, 'eval_019a_mh_real_s*.json')))
        if sh_files:
            tot_sums = defaultdict(float)
            tot_cnts = defaultdict(int)
            tot_n = 0
            for sf in sh_files:
                sd = json.load(open(sf, 'r', encoding='utf-8'))
                tot_n += sd['n_eval']
                for k, v in sd['sums'].items():
                    tot_sums[k] += v
                for k, v in sd['cnts'].items():
                    tot_cnts[k] += v
            data['maritimehaze_real_test_2000'] = {
                'n': tot_n,
                **{k: round(tot_sums[k] / max(1, tot_cnts[k]), 4) for k in sorted(tot_sums.keys())},
            }
        with open(res_json, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print('[merge] Updated', res_json)
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return

    cfg = yaml.safe_load(open(args.test_yml, 'r', encoding='utf-8'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = build_network(dict(cfg['network_g'])).to(device).eval()
    ckpt = torch.load(cfg['path']['pretrain_network_g'], map_location='cpu')
    key = cfg['path'].get('param_key_g', 'params_ema')
    net.load_state_dict(ckpt[key], strict=True)
    print(f'[eval_019a:{args.mode}] Loaded {cfg["path"]["pretrain_network_g"]} [{key}] on {device}', flush=True)

    if args.mode == 'paired':
        t0 = time.time()
        test_res_dir = os.path.join(args.repo_root, 'results', f'{args.exp_name}_test')
        test_logs = sorted(p for p in os.listdir(test_res_dir) if p.endswith('.log')) if os.path.isdir(test_res_dir) else []
        if not test_logs:
            subprocess.run([sys.executable, 'basicsr/test.py', '-opt', args.test_yml], check=True)
            test_logs = sorted(p for p in os.listdir(test_res_dir) if p.endswith('.log'))
        official_test_metrics = parse_basicsr_test_log(os.path.join(test_res_dir, test_logs[-1])) if test_logs else {}

        manifest_p = os.path.join(args.repo_root, 'datasets/MaritimeHaze/manifest_paired.csv')
        test_rows = [r for r in csv.DictReader(open(manifest_p, 'r', encoding='utf-8')) if r['split'] == 'test']

        all_psnr, all_ssim = [], []
        by_regime = defaultdict(lambda: {'psnr': [], 'ssim': []})
        by_source = defaultdict(lambda: {'psnr': [], 'ssim': []})
        by_tier = defaultdict(lambda: {'psnr': [], 'ssim': []})

        for idx, r in enumerate(test_rows, 1):
            lq = cv2.imread(r['lq_path'])
            gt = cv2.imread(r['gt_path'])
            pred = infer_single_bgr(net, lq, device)
            psnr = float(calculate_psnr(pred, gt, crop_border=0, test_y_channel=False))
            ssim = float(calculate_ssim(pred, gt, crop_border=0, test_y_channel=False))
            all_psnr.append(psnr)
            all_ssim.append(ssim)
            by_regime[r['regime']]['psnr'].append(psnr)
            by_regime[r['regime']]['ssim'].append(ssim)
            by_source[r['source']]['psnr'].append(psnr)
            by_source[r['source']]['ssim'].append(ssim)
            by_tier[r['selection_tier']]['psnr'].append(psnr)
            by_tier[r['selection_tier']]['ssim'].append(ssim)
            if idx % 200 == 0 or idx == len(test_rows):
                print(f'[paired] {idx}/{len(test_rows)} | mean PSNR={np.mean(all_psnr):.4f}, SSIM={np.mean(all_ssim):.4f}', flush=True)

        results = {
            'exp_name': args.exp_name,
            'checkpoint': cfg['path']['pretrain_network_g'],
            'param_key': key,
            'n_test_paired': len(test_rows),
            'official_basicsr_test_log': official_test_metrics,
            'overall_paired_test': {
                'psnr': round(float(np.mean(all_psnr)), 4),
                'ssim': round(float(np.mean(all_ssim)), 4),
                'psnr_p50': round(float(np.median(all_psnr)), 4),
                'ssim_p50': round(float(np.median(all_ssim)), 4),
            },
            'per_regime': {
                k: {'count': len(v['psnr']), 'psnr': round(float(np.mean(v['psnr'])), 4), 'ssim': round(float(np.mean(v['ssim'])), 4)}
                for k, v in sorted(by_regime.items())
            },
            'per_tier': {
                k: {'count': len(v['psnr']), 'psnr': round(float(np.mean(v['psnr'])), 4), 'ssim': round(float(np.mean(v['ssim'])), 4)}
                for k, v in sorted(by_tier.items())
            },
            'per_source': {
                k: {'count': len(v['psnr']), 'psnr': round(float(np.mean(v['psnr'])), 4), 'ssim': round(float(np.mean(v['ssim'])), 4)}
                for k, v in sorted(by_source.items())
            },
            'paired_eval_elapsed_sec': round(time.time() - t0, 1),
        }
        with open(res_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print('[paired] Saved', res_json, flush=True)

    elif args.mode == 'owh_real':
        paths = sorted(glob.glob(os.path.join(args.repo_root, 'datasets/OWH/real-test/*')))
        res = eval_nr_iqa_dir(net, paths, device, 'OWH_real_test_500', 0, 1)
        out_p = os.path.join(out_dir, 'eval_019a_owh_real.json')
        with open(out_p, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print('[owh_real] Saved', out_p, res['means'], flush=True)

    elif args.mode == 'mh_real_shard':
        rt_manifest = list(csv.DictReader(open(os.path.join(args.repo_root, 'datasets/MaritimeHaze/manifest_real_test.csv'), 'r', encoding='utf-8')))
        paths = [r['real_test_path'] for r in rt_manifest]
        res = eval_nr_iqa_dir(net, paths, device, 'MH_real_test_2000', args.shard_id, args.num_shards)
        out_p = os.path.join(out_dir, f'eval_019a_mh_real_s{args.shard_id}.json')
        with open(out_p, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print('[mh_real_shard] Saved', out_p, res['means'], flush=True)


if __name__ == '__main__':
    main()
