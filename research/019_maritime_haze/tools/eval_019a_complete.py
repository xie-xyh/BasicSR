#!/usr/bin/env python3
"""Post-training comprehensive evaluation for 019a_MaritimeSFNetV2_gt256_MaritimeHaze16k_100k_B8G2.

Runs:
  1) Official BasicSR test entry on MaritimeHaze/test (1,600 paired images) -> PSNR & SSIM
  2) Per-regime (near_clear_guard / light_mist / moderate_seafog / dense_seafog) and
     per-source PSNR & SSIM breakdown + visual qualitative grid on MaritimeHaze/test
  3) Official BasicSR NR-IQA evaluation on MaritimeHaze/real_test (2,000) & OWH/real-test (500)
     + visual qualitative grid on MaritimeHaze/real_test
  4) Saves structured `research/019_maritime_haze/eval_019a_results.json`
"""
import argparse
import csv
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
def infer_single_bgr(net, bgr_u8: np.ndarray, device, pad_mul: int = 8) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    ph = (pad_mul - h % pad_mul) % pad_mul
    pw = (pad_mul - w % pad_mul) % pad_mul
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    if ph or pw:
        t = torch.nn.functional.pad(t, (0, pw, 0, ph), mode='reflect')
    out = net(t)
    if isinstance(out, (list, tuple)):
        out = out[0]
    out = out[:, :, :h, :w].clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo-root', default='/home/xieyuhang/Learn/BasicSR')
    ap.add_argument('--exp-name', default='019a_MaritimeSFNetV2_gt256_MaritimeHaze16k_100k_B8G2')
    ap.add_argument('--test-yml', default='options/test/MaritimeSFNet/test_MaritimeSFNet_019a_maritimehaze_test.yml')
    ap.add_argument('--realtest-yml', default='options/test/MaritimeSFNet/test_MaritimeSFNet_019a_maritimehaze_realtest.yml')
    ap.add_argument('--skip-realtest', action='store_true')
    args = ap.parse_args()

    os.chdir(args.repo_root)
    py = sys.executable
    out_dir = os.path.join(args.repo_root, 'research/019_maritime_haze')
    os.makedirs(os.path.join(out_dir, 'visual_audits'), exist_ok=True)
    t0 = time.time()

    # 1. Run official BasicSR test.py on MaritimeHaze/test (1,600)
    print('[eval_019a] Running official BasicSR test on MaritimeHaze/test (1,600)...', flush=True)
    env = dict(os.environ)
    env.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    subprocess.run([py, 'basicsr/test.py', '-opt', args.test_yml], check=True, env=env)

    test_res_dir = os.path.join(args.repo_root, 'results', f'{args.exp_name}_test')
    test_logs = sorted(p for p in os.listdir(test_res_dir) if p.endswith('.log'))
    official_test_metrics = parse_basicsr_test_log(os.path.join(test_res_dir, test_logs[-1])) if test_logs else {}
    print('[eval_019a] Official BasicSR test metrics:', json.dumps(official_test_metrics, indent=2), flush=True)

    # 2. Per-regime & per-source PSNR/SSIM breakdown + visual audit grid
    cfg = yaml.safe_load(open(args.test_yml, 'r', encoding='utf-8'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = build_network(dict(cfg['network_g'])).to(device).eval()
    ckpt = torch.load(cfg['path']['pretrain_network_g'], map_location='cpu')
    key = cfg['path'].get('param_key_g', 'params_ema')
    net.load_state_dict(ckpt[key], strict=True)
    print(f'[eval_019a] Loaded {cfg["path"]["pretrain_network_g"]} [{key}] for stratified breakdown', flush=True)

    manifest_p = os.path.join(args.repo_root, 'datasets/MaritimeHaze/manifest_paired.csv')
    test_rows = [r for r in csv.DictReader(open(manifest_p, 'r', encoding='utf-8')) if r['split'] == 'test']

    all_psnr, all_ssim = [], []
    by_regime = defaultdict(lambda: {'psnr': [], 'ssim': []})
    by_source = defaultdict(lambda: {'psnr': [], 'ssim': []})
    by_tier = defaultdict(lambda: {'psnr': [], 'ssim': []})
    vis_picks = {}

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

        k_vis = (r['regime'], r['source'])
        if r['regime'] in ('light_mist', 'moderate_seafog', 'dense_seafog') and len(vis_picks) < 8 and r['source'] not in [v[0] for v in vis_picks.values()]:
            vis_picks[k_vis] = (r['source'], r['regime'], r['filename'], lq, pred, gt, psnr, ssim)

        if idx % 200 == 0 or idx == len(test_rows):
            print(f'[eval_019a] Breakdown {idx}/{len(test_rows)} | running mean PSNR={np.mean(all_psnr):.4f}, SSIM={np.mean(all_ssim):.4f}', flush=True)

    # Save 8-row x 3-col paired test visual audit (Input LQ | 019a Pred | Clear GT)
    picks = list(vis_picks.values())[:8]
    tw, th, pad = 360, 220, 6
    H = 38 + len(picks) * (th + 26 + pad) + pad
    W = 3 * tw + 4 * pad
    sheet = np.full((H, W, 3), 255, dtype=np.uint8)
    for ci, ttl in enumerate(['Hazy Input (MaritimeHaze/test)', '019a MaritimeSFNet-V2 Output', 'Clear GT']):
        cv2.putText(sheet, ttl, (pad + ci * (tw + pad) + 6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (20, 20, 20), 2, cv2.LINE_AA)
    for ri, (src, reg, fn, lq, pred, gt, psnr, ssim) in enumerate(picks):
        y0 = 38 + pad + ri * (th + 26 + pad)
        cv2.putText(sheet, f'{src} [{reg}] PSNR={psnr:.2f}dB SSIM={ssim:.4f} ({fn[:36]})', (pad + 4, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 60, 150), 1, cv2.LINE_AA)
        for ci, im in enumerate([lq, pred, gt]):
            x0 = pad + ci * (tw + pad)
            sheet[y0 + 18 : y0 + 18 + th, x0 : x0 + tw] = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out_dir, 'visual_audits/01_test_paired_visual_audit.jpg'), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Save 8-row x 2-col real_test qualitative visual audit
    rt_manifest = list(csv.DictReader(open(os.path.join(args.repo_root, 'datasets/MaritimeHaze/manifest_real_test.csv'), 'r', encoding='utf-8')))
    rt_picks = []
    seen_s = set()
    for r in rt_manifest:
        if r['source'] not in seen_s and float(r.get('fade_384', 0)) >= 2.2:
            seen_s.add(r['source'])
            rt_picks.append(r)
        if len(rt_picks) >= 8:
            break
    H2 = 38 + len(rt_picks) * (th + 26 + pad) + pad
    W2 = 2 * tw + 3 * pad
    sheet2 = np.full((H2, W2, 3), 255, dtype=np.uint8)
    for ci, ttl in enumerate(['Real Hazy Input (MaritimeHaze/real_test)', '019a MaritimeSFNet-V2 Zero-Shot Output']):
        cv2.putText(sheet2, ttl, (pad + ci * (tw + pad) + 6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (20, 20, 20), 2, cv2.LINE_AA)
    for ri, r in enumerate(rt_picks):
        y0 = 38 + pad + ri * (th + 26 + pad)
        im_in = cv2.imread(r['real_test_path'])
        im_out = infer_single_bgr(net, im_in, device)
        cv2.putText(sheet2, f"{r['source']} (in FADE={float(r['fade_384']):.2f}) {r['filename'][:42]}", (pad + 4, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20, 60, 150), 1, cv2.LINE_AA)
        for ci, im in enumerate([im_in, im_out]):
            x0 = pad + ci * (tw + pad)
            sheet2[y0 + 18 : y0 + 18 + th, x0 : x0 + tw] = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out_dir, 'visual_audits/02_real_test_zeroshot_audit.jpg'), sheet2, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    del net
    torch.cuda.empty_cache()

    # 3. Official BasicSR NR-IQA evaluation on MaritimeHaze/real_test (2,000) & OWH/real-test (500)
    official_realtest_metrics = {}
    if not args.skip_realtest:
        print('[eval_019a] Running official BasicSR NR-IQA on MaritimeHaze/real_test (2,000) & OWH/real-test (500)...', flush=True)
        subprocess.run([py, 'basicsr/test.py', '-opt', args.realtest_yml], check=True, env=env)
        rt_res_dir = os.path.join(args.repo_root, 'results', f'{args.exp_name}_realtest')
        rt_logs = sorted(p for p in os.listdir(rt_res_dir) if p.endswith('.log'))
        if rt_logs:
            official_realtest_metrics = parse_basicsr_test_log(os.path.join(rt_res_dir, rt_logs[-1]))
        print('[eval_019a] Official BasicSR realtest metrics:', json.dumps(official_realtest_metrics, indent=2), flush=True)

    results = {
        'exp_name': args.exp_name,
        'checkpoint': cfg['path']['pretrain_network_g'],
        'param_key': key,
        'n_test_paired': len(test_rows),
        'overall_paired_test': {
            'psnr': round(float(np.mean(all_psnr)), 4),
            'ssim': round(float(np.mean(all_ssim)), 4),
            'psnr_p50': round(float(np.median(all_psnr)), 4),
            'ssim_p50': round(float(np.median(all_ssim)), 4),
        },
        'official_basicsr_test_log': official_test_metrics,
        'per_regime': {
            k: {
                'count': len(v['psnr']),
                'psnr': round(float(np.mean(v['psnr'])), 4),
                'ssim': round(float(np.mean(v['ssim'])), 4),
            }
            for k, v in sorted(by_regime.items())
        },
        'per_tier': {
            k: {
                'count': len(v['psnr']),
                'psnr': round(float(np.mean(v['psnr'])), 4),
                'ssim': round(float(np.mean(v['ssim'])), 4),
            }
            for k, v in sorted(by_tier.items())
        },
        'per_source': {
            k: {
                'count': len(v['psnr']),
                'psnr': round(float(np.mean(v['psnr'])), 4),
                'ssim': round(float(np.mean(v['ssim'])), 4),
            }
            for k, v in sorted(by_source.items())
        },
        'official_basicsr_realtest_log': official_realtest_metrics,
        'eval_elapsed_sec': round(time.time() - t0, 1),
    }

    res_json = os.path.join(out_dir, 'eval_019a_results.json')
    with open(res_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'[eval_019a] Saved {res_json} in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
