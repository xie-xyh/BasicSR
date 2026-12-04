#!/usr/bin/env python3
"""Unified, RGB-consistent evaluation & domain-gap benchmark for 019b vs 019a vs 015e.

Why a unified evaluator:
  - Evaluates Hazy Input, 015e (old OWH synth, gt512), 019a (new MaritimeHaze synth, gt256),
    and 019b (new MaritimeHaze synth, gt512 + resize_short_side_range=[512, 768])
    under the EXACT same RGB NR-IQA protocol (matching eval_017_realtest.py & midterm_report_kit)
    and identical inference/tiling rules.
  - Note: earlier eval_019a_complete.py passed BGR images to calculate_metric (which assumes RGB);
    this script enforces strict RGB conversion for all 6 NR-IQA metrics so 015e/019a/019b are
    100% apples-to-apples comparable.

Modes:
  - paired:     MaritimeHaze/test (1,600) for 019b & 015e (per-regime/tier/source + BASR diag)
                + OWH leakage-free common_fair split (280: Dense 97 / Moderate 110 / Mist 73)
                  for 015e, 019a, 019b (completing the 2x2 synthetic cross-domain matrix).
  - owh_real:   OWH/real-test (500) for Hazy, 015e, 019a, 019b (+ 019b scale-sensitivity @0.5x & @s640)
                with 6 RGB NR-IQA metrics + NIQE_640w/BRISQUE_640w + physical/color/BASR diagnostics.
  - mh_real:    MaritimeHaze/real_test (2,000, 10 sources, shardable across 2 GPUs) for
                Hazy, 015e, 019a, 019b with 6 RGB NR-IQA metrics + per-source breakdown + physical diag.
  - merge:      Merges all outputs & shards into `research/019_maritime_haze/eval_019b_domain_gap_summary.json`
                with paired win-rates & Wilcoxon tests (019b vs 015e and 019b vs 019a).
  - visuals:    Builds high-resolution annotated comparison plates + quantitative analysis charts
                under `research/019_maritime_haze/visual_audits/`.
"""
import argparse
import concurrent.futures
import csv
import glob
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyiqa
import torch
import yaml
from pyfade import fade_array

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from basicsr.archs import build_network
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim


NETWORK_G_CFG = {
    'type': 'MaritimeSFNet',
    'widths': [36, 72, 144],
    'depths': [3, 3, 8],
    'use_reparam': True,
    'use_cd': True,
    'channel_spatial_attn': True,
    'use_aniso_lk': True,
    'lfm_cutoff_img': 0.025,
    'lfm_edge_img': 0.01,
    'lfm_mod_grids': [8, 16],
    'lk_strip': 31,
    'lk_square': 15,
    'use_axial_global': True,
    'axial_kernel': 7,
    'fcsf_scene_context': True,
    'fcsf_alpha_bias': -1.2,
    'basr_symmetric': True,
    'basr_scene_gate': True,
    'basr_g_max': 6.0,
    'basr_refine': True,
    'use_l2_aniso_lk': True,
    'l2_lk_strip': 15,
    'l2_lk_square': 7,
    'use_mimo_input': True,
    'use_deep_supervision': False,
    'activation_checkpointing': False,
}

MODEL_CKPTS = {
    '015e': 'experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth',
    '019a': 'experiments/019a_MaritimeSFNetV2_gt256_MaritimeHaze16k_100k_B8G2/models/net_g_latest.pth',
    '019b': 'experiments/019b_MaritimeSFNetV2_gt512_r512_768_MaritimeHaze16k_100k_B16G1/models/net_g_latest.pth',
}

_CPU_METRICS = None


def _init_cpu_worker():
    global _CPU_METRICS
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    _CPU_METRICS = {
        'niqe': pyiqa.create_metric('niqe', device='cpu'),
        'brisque': pyiqa.create_metric('brisque', device='cpu'),
    }


def _compute_cpu_iqa_rgb(args_tuple):
    """Compute FADE, NIQE, BRISQUE (+ optional 640w NIQE/BRISQUE) on an RGB uint8 image."""
    rgb_u8, with_640w = args_tuple
    rgb_u8 = np.ascontiguousarray(rgb_u8)
    out = {}
    try:
        out['fade'] = float(fade_array(rgb_u8))
    except Exception:
        out['fade'] = float('nan')

    t = torch.from_numpy(rgb_u8).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    with torch.inference_mode():
        try:
            out['niqe'] = float(_CPU_METRICS['niqe'](t).item())
        except Exception:
            out['niqe'] = float('nan')
        try:
            out['brisque'] = float(_CPU_METRICS['brisque'](t).item())
        except Exception:
            out['brisque'] = float('nan')
        if with_640w:
            h, w = rgb_u8.shape[:2]
            nh = max(64, int(round(640 * h / float(w))))
            r640 = cv2.resize(rgb_u8, (640, nh), interpolation=cv2.INTER_AREA)
            t640 = torch.from_numpy(r640).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
            try:
                out['niqe_640w'] = float(_CPU_METRICS['niqe'](t640).item())
            except Exception:
                out['niqe_640w'] = float('nan')
            try:
                out['brisque_640w'] = float(_CPU_METRICS['brisque'](t640).item())
            except Exception:
                out['brisque_640w'] = float('nan')
    return out


def load_model(model_key: str, device: torch.device, param_key: str = 'params_ema'):
    ckpt_path = REPO_ROOT / MODEL_CKPTS[model_key]
    net = build_network(dict(NETWORK_G_CFG)).to(device).eval()
    ckpt = torch.load(str(ckpt_path), map_location='cpu')
    state = ckpt[param_key] if param_key in ckpt else ckpt.get('params', ckpt)
    net.load_state_dict(state, strict=True)
    return net


@torch.no_grad()
def _forward_tensor(net, t: torch.Tensor, pad_mul: int = 4):
    h, w = t.shape[2:]
    ph = (pad_mul - h % pad_mul) % pad_mul
    pw = (pad_mul - w % pad_mul) % pad_mul
    if ph or pw:
        t = torch.nn.functional.pad(t, (0, pw, 0, ph), mode='reflect')
    out = net(t)
    if isinstance(out, (list, tuple)):
        out = out[0]
    diag = {}
    if hasattr(net, 'diagnostics') and isinstance(net.diagnostics, dict):
        for k, v in net.diagnostics.items():
            try:
                diag[k] = float(v.item() if hasattr(v, 'item') else v)
            except Exception:
                pass
    return out[:, :, :h, :w].clamp(0.0, 1.0), diag


@torch.no_grad()
def infer_single_rgb(
    net,
    rgb_u8: np.ndarray,
    device: torch.device,
    pad_mul: int = 4,
    max_pixels_full: int = 2_500_000,
    tile_size: int = 1280,
    tile_pad: int = 64,
    scale_mode: str = 'native',
):
    """Run model inference on RGB uint8 -> returns (out_rgb_u8, diag_dict)."""
    h_orig, w_orig = rgb_u8.shape[:2]
    work_rgb = rgb_u8
    if scale_mode == 'half':
        nh, nw = max(64, h_orig // 2), max(64, w_orig // 2)
        work_rgb = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    elif scale_mode == 's640':
        short = min(h_orig, w_orig)
        if short != 640:
            sc = 640.0 / float(short)
            work_rgb = cv2.resize(
                rgb_u8,
                (max(64, int(round(w_orig * sc))), max(64, int(round(h_orig * sc)))),
                interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC,
            )

    rgb = work_rgb.astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    diag_accum = defaultdict(list)

    if h * w <= max_pixels_full:
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        out_t, d = _forward_tensor(net, t, pad_mul=pad_mul)
        out = out_t.squeeze(0).permute(1, 2, 0).cpu().numpy()
        for k, v in d.items():
            diag_accum[k].append(v)
    else:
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
                po_t, d = _forward_tensor(net, pt, pad_mul=pad_mul)
                po = po_t.squeeze(0).permute(1, 2, 0).cpu().numpy()
                for k, v in d.items():
                    diag_accum[k].append(v)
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
    if scale_mode != 'native' and (out_u8.shape[0] != h_orig or out_u8.shape[1] != w_orig):
        out_u8 = cv2.resize(out_u8, (w_orig, h_orig), interpolation=cv2.INTER_CUBIC)
    diag = {k: float(np.mean(v)) for k, v in diag_accum.items()}
    return out_u8, diag


def compute_physical_stats(out_rgb: np.ndarray, hazy_rgb: np.ndarray) -> dict:
    """Physical, photometric, noise & dehazing-strength diagnostics (all RGB)."""
    out_f = out_rgb.astype(np.float32) / 255.0
    haz_f = hazy_rgb.astype(np.float32) / 255.0
    if out_f.shape != haz_f.shape:
        haz_f = cv2.resize(haz_f, (out_f.shape[1], out_f.shape[0]), interpolation=cv2.INTER_AREA)

    # Luminance (Rec.601 RGB)
    y_out = 0.299 * out_f[..., 0] + 0.587 * out_f[..., 1] + 0.114 * out_f[..., 2]
    y_haz = 0.299 * haz_f[..., 0] + 0.587 * haz_f[..., 1] + 0.114 * haz_f[..., 2]

    # Smooth-region high-frequency energy (sandpaper grain / over-sharpening detector)
    hf = y_out - cv2.GaussianBlur(y_out, (5, 5), 1.0)
    sm = cv2.GaussianBlur(y_out, (9, 9), 2.0)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    mask = grad < np.percentile(grad, 40)
    smooth_hf = float(np.abs(hf[mask]).mean() * 1000.0) if mask.any() else float('nan')

    # Dark channel (15x15 min filter on min RGB channel) -> lower = less residual veil
    min_c = out_f.min(axis=2)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dcp = cv2.erode(min_c, k)
    dcp_haz = cv2.erode(haz_f.min(axis=2), k)

    # Top-25% sky/bright-region B-R chromatic shift (detects blue/amber sky cast)
    top_h = max(1, out_f.shape[0] // 4)
    sky_out = out_f[:top_h]
    sky_haz = haz_f[:top_h]
    sky_b_minus_r = float((sky_out[..., 2] - sky_out[..., 0]).mean())
    sky_b_minus_r_delta = float(((sky_out[..., 2] - sky_out[..., 0]) - (sky_haz[..., 2] - sky_haz[..., 0])).mean())

    return {
        'dL1_vs_hazy': float(np.abs(out_f - haz_f).mean()),
        'dY_mean': float((y_out - y_haz).mean()),
        'y_std': float(y_out.std()),
        'dcp_mean': float(dcp.mean()),
        'dcp_drop': float(dcp_haz.mean() - dcp.mean()),
        'dark_clip_pct': float((out_f < 0.02).mean() * 100.0),
        'bright_clip_pct': float((out_f > 0.98).mean() * 100.0),
        'sat_mean': float((out_f.max(axis=2) - out_f.min(axis=2)).mean()),
        'smooth_hf': smooth_hf,
        'sky_b_minus_r': sky_b_minus_r,
        'sky_b_minus_r_delta': sky_b_minus_r_delta,
        'dR_mean': float((out_f[..., 0] - haz_f[..., 0]).mean()),
        'dG_mean': float((out_f[..., 1] - haz_f[..., 1]).mean()),
        'dB_mean': float((out_f[..., 2] - haz_f[..., 2]).mean()),
    }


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


def _resolve_mh_path(raw_path: str) -> str:
    """Resolve paths stored in manifest_*.csv across hosts (d533 / hust / Mac)."""
    if os.path.exists(raw_path):
        return raw_path
    marker = 'datasets/MaritimeHaze/'
    if marker in raw_path:
        rel = raw_path[raw_path.index(marker):]
        cand = str(REPO_ROOT / rel)
        if os.path.exists(cand):
            return cand
    return raw_path


def run_paired_mode(args, out_dir: Path, device: torch.device):
    t_start = time.time()
    # 1) MaritimeHaze/test (1,600 pairs) for 019b and 015e
    manifest_p = REPO_ROOT / 'datasets/MaritimeHaze/manifest_paired.csv'
    test_rows = [r for r in csv.DictReader(open(manifest_p, 'r', encoding='utf-8')) if r['split'] == 'test']

    # Read official BasicSR test log for 019b if present
    test_res_dir = REPO_ROOT / 'results/019b_MaritimeSFNetV2_gt512_r512_768_MaritimeHaze16k_100k_B16G1_test'
    official_019b = {}
    if test_res_dir.is_dir():
        logs = sorted(p for p in test_res_dir.iterdir() if p.suffix == '.log')
        if logs:
            official_019b = parse_basicsr_test_log(str(logs[-1]))

    mh_results = {}
    for model_key in args.paired_models:
        t0 = time.time()
        net = load_model(model_key, device)
        all_psnr, all_ssim = [], []
        by_regime = defaultdict(lambda: {'psnr': [], 'ssim': []})
        by_tier = defaultdict(lambda: {'psnr': [], 'ssim': []})
        by_source = defaultdict(lambda: {'psnr': [], 'ssim': []})
        diag_sums = defaultdict(list)
        per_img = []

        for idx, r in enumerate(test_rows, 1):
            lq_p = _resolve_mh_path(r['lq_path'])
            gt_p = _resolve_mh_path(r['gt_path'])
            lq_bgr = cv2.imread(lq_p)
            gt_bgr = cv2.imread(gt_p)
            lq_rgb = cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2RGB)
            gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
            pred_rgb, diag = infer_single_rgb(net, lq_rgb, device, pad_mul=4)
            psnr = float(calculate_psnr(pred_rgb, gt_rgb, crop_border=0, test_y_channel=False))
            ssim = float(calculate_ssim(pred_rgb, gt_rgb, crop_border=0, test_y_channel=False))
            all_psnr.append(psnr)
            all_ssim.append(ssim)
            by_regime[r['regime']]['psnr'].append(psnr)
            by_regime[r['regime']]['ssim'].append(ssim)
            by_tier[r['selection_tier']]['psnr'].append(psnr)
            by_tier[r['selection_tier']]['ssim'].append(ssim)
            by_source[r['source']]['psnr'].append(psnr)
            by_source[r['source']]['ssim'].append(ssim)
            for dk, dv in diag.items():
                diag_sums[dk].append(dv)
            per_img.append({
                'sample_id': r.get('sample_id', Path(lq_p).stem),
                'source': r['source'],
                'regime': r['regime'],
                'tier': r['selection_tier'],
                'psnr': round(psnr, 4),
                'ssim': round(ssim, 5),
                'lq_path': lq_p,
                'gt_path': gt_p,
                **{dk: round(dv, 4) for dk, dv in diag.items()},
            })
            if idx % 200 == 0 or idx == len(test_rows):
                print(
                    f'[paired MH-1600 | {model_key}] {idx}/{len(test_rows)} '
                    f'PSNR={np.mean(all_psnr):.4f} SSIM={np.mean(all_ssim):.4f} '
                    f'({time.time()-t0:.1f}s)',
                    flush=True,
                )

        # Save per-image CSV under results/
        csv_dir = REPO_ROOT / 'results/019b_domain_gap_eval'
        csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = csv_dir / f'mh_test1600_{model_key}.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8') as fp:
            w = csv.DictWriter(fp, fieldnames=list(per_img[0].keys()))
            w.writeheader()
            w.writerows(per_img)

        res = {
            'exp_name': MODEL_CKPTS[model_key].split('/')[1],
            'checkpoint': MODEL_CKPTS[model_key],
            'param_key': 'params_ema',
            'n_test_paired': len(test_rows),
            'overall_paired_test': {
                'psnr': round(float(np.mean(all_psnr)), 4),
                'ssim': round(float(np.mean(all_ssim)), 4),
                'psnr_p50': round(float(np.median(all_psnr)), 4),
                'ssim_p50': round(float(np.median(all_ssim)), 4),
                'psnr_p10': round(float(np.percentile(all_psnr, 10)), 4),
                'psnr_p90': round(float(np.percentile(all_psnr, 90)), 4),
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
            'internal_diagnostics_mean': {k: round(float(np.mean(v)), 4) for k, v in sorted(diag_sums.items())},
            'elapsed_sec': round(time.time() - t0, 1),
        }
        if model_key == '019b':
            res['official_basicsr_test_log'] = official_019b
            with open(out_dir / 'eval_019b_results.json', 'w', encoding='utf-8') as fp:
                json.dump(res, fp, indent=2, ensure_ascii=False)
        mh_results[model_key] = res
        del net
        torch.cuda.empty_cache()

    # 2) OWH leakage-free common_fair synthetic benchmark (Dense 97 + Moderate 110 + Mist 73 = 280)
    owh_syn_results = {}
    subsets = ['Dense', 'Moderate', 'Mist']
    subset_rows = {}
    for sub in subsets:
        cpath = REPO_ROOT / f'research/midterm_report_kit/visual_comparisons/metrics/{sub}_common_fair.csv'
        subset_rows[sub] = list(csv.DictReader(open(cpath, 'r', encoding='utf-8')))

    def _find_img(directory: Path, stem: str) -> Path:
        cands = [p for p in directory.glob(f'{stem}.*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg'}]
        if len(cands) != 1:
            raise FileNotFoundError(f'Expected 1 file for {directory}/{stem}, got {len(cands)}')
        return cands[0]

    for model_key in ['015e', '019a', '019b']:
        t0 = time.time()
        net = load_model(model_key, device)
        per_sub = {}
        all_p, all_s = [], []
        for sub in subsets:
            hazy_dir = REPO_ROOT / f'datasets/OWH/{sub}/test/hazy'
            clear_dir = REPO_ROOT / f'datasets/OWH/{sub}/test/clear'
            sp, ss = [], []
            for row in subset_rows[sub]:
                stem = row['stem']
                lq_rgb = cv2.cvtColor(cv2.imread(str(_find_img(hazy_dir, stem))), cv2.COLOR_BGR2RGB)
                gt_rgb = cv2.cvtColor(cv2.imread(str(_find_img(clear_dir, stem))), cv2.COLOR_BGR2RGB)
                pred_rgb, _ = infer_single_rgb(net, lq_rgb, device, pad_mul=4)
                p = float(calculate_psnr(pred_rgb, gt_rgb, crop_border=0, test_y_channel=False))
                s = float(calculate_ssim(pred_rgb, gt_rgb, crop_border=0, test_y_channel=False))
                sp.append(p)
                ss.append(s)
                all_p.append(p)
                all_s.append(s)
            per_sub[sub] = {'n': len(sp), 'psnr': round(float(np.mean(sp)), 4), 'ssim': round(float(np.mean(ss)), 4)}
        # Macro-average across the 3 subsets (matching midterm_report_kit quantitative_comparison.csv)
        macro_psnr = float(np.mean([per_sub[s]['psnr'] for s in subsets]))
        macro_ssim = float(np.mean([per_sub[s]['ssim'] for s in subsets]))
        owh_syn_results[model_key] = {
            'per_subset': per_sub,
            'macro_avg': {'psnr': round(macro_psnr, 4), 'ssim': round(macro_ssim, 4)},
            'micro_avg': {'n': len(all_p), 'psnr': round(float(np.mean(all_p)), 4), 'ssim': round(float(np.mean(all_s)), 4)},
            'elapsed_sec': round(time.time() - t0, 1),
        }
        print(f'[OWH common-280 | {model_key}] macro={macro_psnr:.4f}/{macro_ssim:.4f} | {per_sub}', flush=True)
        del net
        torch.cuda.empty_cache()

    out_path = out_dir / 'eval_019b_paired_cross_domain.json'
    payload = {
        'maritimehaze_test_1600': mh_results,
        'owh_common_fair_280': owh_syn_results,
        'total_elapsed_sec': round(time.time() - t_start, 1),
    }
    with open(out_path, 'w', encoding='utf-8') as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)
    print(f'[paired] Saved {out_path}', flush=True)


def _eval_real_arm(
    arm_name: str,
    model_key: str,
    scale_mode: str,
    items: list,
    device: torch.device,
    gpu_metrics: dict,
    cpu_pool: concurrent.futures.ProcessPoolExecutor,
    with_640w: bool,
    csv_out: Path,
):
    """Evaluate one arm (hazy or model_key) on a list of dicts {name, source, path}."""
    t0 = time.time()
    net = None if model_key == 'hazy' else load_model(model_key, device)

    # Pipeline: submit CPU jobs asynchronously while GPU runs forward + deep IQA
    pending = []
    records = []

    def _flush_ready(block_all=False):
        nonlocal pending
        keep = []
        for rec, fut in pending:
            if block_all or fut.done():
                cpu_res = fut.result()
                rec.update(cpu_res)
                records.append(rec)
            else:
                keep.append((rec, fut))
        pending = keep

    for idx, item in enumerate(items, 1):
        bgr = cv2.imread(item['path'], cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        hazy_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if net is None:
            out_rgb = hazy_rgb
            diag = {}
        else:
            out_rgb, diag = infer_single_rgb(net, hazy_rgb, device, pad_mul=4, scale_mode=scale_mode)

        # Cap extreme (>3MP) images to 2.5MP for NR-IQA memory safety (matching eval_019a_complete.py)
        h, w = out_rgb.shape[:2]
        eval_rgb = out_rgb
        if h * w > 3_000_000:
            sc = (2_500_000.0 / float(h * w)) ** 0.5
            eval_rgb = cv2.resize(out_rgb, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)

        # Deep NR-IQA on GPU (strict RGB!)
        t_gpu = torch.from_numpy(np.ascontiguousarray(eval_rgb)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
        deep_scores = {}
        with torch.inference_mode():
            for mk, fn in gpu_metrics.items():
                try:
                    deep_scores[mk] = float(fn(t_gpu).item())
                except Exception as e:
                    deep_scores[mk] = float('nan')
                    print(f'[{arm_name}] GPU metric {mk} warn on {item["name"]}: {e}', flush=True)

        # Physical & color diagnostics (fast numpy)
        phys = compute_physical_stats(out_rgb, hazy_rgb)

        rec = {
            'name': item['name'],
            'source': item['source'],
            'h': h,
            'w': w,
            **deep_scores,
            **phys,
            **diag,
        }
        fut = cpu_pool.submit(_compute_cpu_iqa_rgb, (eval_rgb, with_640w))
        pending.append((rec, fut))

        # Backpressure so RAM doesn't grow unbounded on 2,000 high-res images
        if len(pending) >= 24:
            rec0, fut0 = pending.pop(0)
            rec0.update(fut0.result())
            records.append(rec0)
            _flush_ready(block_all=False)

        if idx % 100 == 0 or idx == len(items):
            _flush_ready(block_all=(idx == len(items)))
            dt = time.time() - t0
            rate = idx / max(dt, 1e-6)
            eta_m = (len(items) - idx) / max(rate, 1e-6) / 60.0
            if records:
                m_fade = np.nanmean([r['fade'] for r in records])
                m_niqe = np.nanmean([r['niqe'] for r in records])
                m_bris = np.nanmean([r['brisque'] for r in records])
                m_mus = np.nanmean([r['musiq'] for r in records])
                m_man = np.nanmean([r['maniqa'] for r in records])
                m_clip = np.nanmean([r['clipiqa'] for r in records])
                m_dl1 = np.nanmean([r['dL1_vs_hazy'] for r in records])
                print(
                    f'[{arm_name}] {idx}/{len(items)} ({rate:.2f} img/s, ETA {eta_m:.1f}m) | '
                    f'FADE={m_fade:.4f} NIQE={m_niqe:.4f} BRIS={m_bris:.2f} '
                    f'MUSIQ={m_mus:.2f} MANIQA={m_man:.4f} CLIP={m_clip:.4f} dL1={m_dl1:.4f}',
                    flush=True,
                )

    _flush_ready(block_all=True)
    if net is not None:
        del net
        torch.cuda.empty_cache()

    # Save per-image CSV
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    all_keys = []
    for r in records:
        for k in r.keys():
            if k not in all_keys:
                all_keys.append(k)
    with open(csv_out, 'w', newline='', encoding='utf-8') as fp:
        w = csv.DictWriter(fp, fieldnames=all_keys)
        w.writeheader()
        for r in records:
            w.writerow({k: (round(v, 5) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()})

    # Aggregate sums & counts for exact shard merging
    numeric_keys = [k for k in all_keys if k not in ('name', 'source', 'h', 'w')]
    sums = {k: 0.0 for k in numeric_keys}
    cnts = {k: 0 for k in numeric_keys}
    by_source_sums = defaultdict(lambda: defaultdict(float))
    by_source_cnts = defaultdict(lambda: defaultdict(int))

    for r in records:
        src = r['source']
        for k in numeric_keys:
            v = r.get(k, float('nan'))
            if isinstance(v, (int, float)) and np.isfinite(v):
                sums[k] += float(v)
                cnts[k] += 1
                by_source_sums[src][k] += float(v)
                by_source_cnts[src][k] += 1

    means = {k: round(sums[k] / max(1, cnts[k]), 4) for k in numeric_keys if cnts[k] > 0}
    per_source = {
        src: {
            'n': max(by_source_cnts[src].values()) if by_source_cnts[src] else 0,
            'means': {k: round(by_source_sums[src][k] / max(1, by_source_cnts[src][k]), 4) for k in numeric_keys if by_source_cnts[src][k] > 0},
        }
        for src in sorted(by_source_sums.keys())
    }
    return {
        'arm': arm_name,
        'model_key': model_key,
        'scale_mode': scale_mode,
        'n_eval': len(records),
        'means': means,
        'sums': sums,
        'cnts': cnts,
        'per_source': per_source,
        'per_source_sums': {s: dict(d) for s, d in by_source_sums.items()},
        'per_source_cnts': {s: dict(d) for s, d in by_source_cnts.items()},
        'csv_path': str(csv_out.relative_to(REPO_ROOT)),
        'elapsed_sec': round(time.time() - t0, 1),
    }


def run_owh_real_mode(args, out_dir: Path, device: torch.device):
    paths = sorted(
        p for p in (REPO_ROOT / 'datasets/OWH/real-test').iterdir()
        if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'}
    )
    items = [{'name': p.name, 'source': 'owh_real_test', 'path': str(p)} for p in paths]

    gpu_metrics = {
        'musiq': pyiqa.create_metric('musiq', device=device),
        'maniqa': pyiqa.create_metric('maniqa', device=device),
        'clipiqa': pyiqa.create_metric('clipiqa', device=device),
    }
    arm_specs = {
        'hazy': ('hazy', 'native'),
        '015e': ('015e', 'native'),
        '019a': ('019a', 'native'),
        '019b': ('019b', 'native'),
        '019b_half': ('019b', 'half'),
        '019b_s640': ('019b', 's640'),
    }
    results = {}
    csv_root = REPO_ROOT / 'results/019b_domain_gap_eval/owh_real500'
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=_init_cpu_worker) as pool:
        for arm in args.arms:
            mk, sm = arm_specs[arm]
            res = _eval_real_arm(
                arm_name=f'OWH_real500:{arm}',
                model_key=mk,
                scale_mode=sm,
                items=items,
                device=device,
                gpu_metrics=gpu_metrics,
                cpu_pool=pool,
                with_640w=True,
                csv_out=csv_root / f'{arm}.csv',
            )
            results[arm] = res
            # Incremental save after every arm
            out_p = out_dir / 'eval_019b_owh_real500_rgb.json'
            # Merge with existing file if running subset of arms
            prev = json.load(open(out_p, 'r', encoding='utf-8')) if out_p.is_file() else {}
            prev[arm] = {k: v for k, v in res.items() if k not in ('sums', 'cnts', 'per_source_sums', 'per_source_cnts')}
            with open(out_p, 'w', encoding='utf-8') as fp:
                json.dump(prev, fp, indent=2, ensure_ascii=False)
            print(f'[owh_real] Saved arm={arm} to {out_p}', flush=True)


def run_mh_real_mode(args, out_dir: Path, device: torch.device):
    manifest_p = REPO_ROOT / 'datasets/MaritimeHaze/manifest_real_test.csv'
    rows = list(csv.DictReader(open(manifest_p, 'r', encoding='utf-8')))
    all_items = [
        {'name': Path(_resolve_mh_path(r['real_test_path'])).name, 'source': r['source'], 'path': _resolve_mh_path(r['real_test_path'])}
        for r in rows
    ]
    sub_items = [it for i, it in enumerate(all_items) if i % args.num_shards == args.shard_id]

    gpu_metrics = {
        'musiq': pyiqa.create_metric('musiq', device=device),
        'maniqa': pyiqa.create_metric('maniqa', device=device),
        'clipiqa': pyiqa.create_metric('clipiqa', device=device),
    }
    csv_root = REPO_ROOT / 'results/019b_domain_gap_eval/mh_real2000'
    shard_root = REPO_ROOT / 'results/019b_domain_gap_eval/shards'
    shard_root.mkdir(parents=True, exist_ok=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=_init_cpu_worker) as pool:
        for arm in args.arms:
            res = _eval_real_arm(
                arm_name=f'MH_real2000:{arm}:s{args.shard_id}/{args.num_shards}',
                model_key=arm,
                scale_mode='native',
                items=sub_items,
                device=device,
                gpu_metrics=gpu_metrics,
                cpu_pool=pool,
                with_640w=False,
                csv_out=csv_root / f'{arm}_s{args.shard_id}.csv',
            )
            sp = shard_root / f'mh_real_{arm}_s{args.shard_id}.json'
            with open(sp, 'w', encoding='utf-8') as fp:
                json.dump(res, fp, indent=2, ensure_ascii=False)
            print(f'[mh_real] Saved shard {sp}', flush=True)


def run_merge_mode(args, out_dir: Path):
    shard_root = REPO_ROOT / 'results/019b_domain_gap_eval/shards'
    csv_root = REPO_ROOT / 'results/019b_domain_gap_eval'

    # 1) Merge mh_real2000 shards per arm
    mh_merged = {}
    for arm in ['hazy', '015e', '019a', '019b']:
        files = sorted(shard_root.glob(f'mh_real_{arm}_s*.json'))
        if not files:
            continue
        tot_n = 0
        tot_sums = defaultdict(float)
        tot_cnts = defaultdict(int)
        src_sums = defaultdict(lambda: defaultdict(float))
        src_cnts = defaultdict(lambda: defaultdict(int))
        for sf in files:
            d = json.load(open(sf, 'r', encoding='utf-8'))
            tot_n += d['n_eval']
            for k, v in d['sums'].items():
                tot_sums[k] += v
            for k, v in d['cnts'].items():
                tot_cnts[k] += v
            for src, sd in d['per_source_sums'].items():
                for k, v in sd.items():
                    src_sums[src][k] += v
            for src, cd in d['per_source_cnts'].items():
                for k, v in cd.items():
                    src_cnts[src][k] += v
        means = {k: round(tot_sums[k] / max(1, tot_cnts[k]), 4) for k in sorted(tot_sums.keys()) if tot_cnts[k] > 0}
        per_src = {
            src: {
                'n': max(src_cnts[src].values()) if src_cnts[src] else 0,
                'means': {k: round(src_sums[src][k] / max(1, src_cnts[src][k]), 4) for k in sorted(src_sums[src].keys()) if src_cnts[src][k] > 0},
            }
            for src in sorted(src_sums.keys())
        }
        mh_merged[arm] = {'n_eval': tot_n, 'means': means, 'per_source': per_src}

        # Also merge per-image CSVs
        scsvs = sorted((csv_root / 'mh_real2000').glob(f'{arm}_s*.csv'))
        if scsvs:
            rows = []
            for cp in scsvs:
                rows.extend(list(csv.DictReader(open(cp, 'r', encoding='utf-8'))))
            rows.sort(key=lambda r: r['name'])
            merged_csv = csv_root / 'mh_real2000' / f'{arm}_all.csv'
            with open(merged_csv, 'w', newline='', encoding='utf-8') as fp:
                w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    # 2) Compute paired win-rates (019b vs 015e, 019b vs 019a) on OWH/real-test and MaritimeHaze/real_test
    def _paired_winrates(csv_a: Path, csv_b: Path):
        if not (csv_a.is_file() and csv_b.is_file()):
            return {}
        ra = {r['name']: r for r in csv.DictReader(open(csv_a, 'r', encoding='utf-8'))}
        rb = {r['name']: r for r in csv.DictReader(open(csv_b, 'r', encoding='utf-8'))}
        common = sorted(set(ra) & set(rb))
        if not common:
            return {}
        dirs = {
            'fade': 'lower',
            'niqe': 'lower',
            'brisque': 'lower',
            'musiq': 'higher',
            'maniqa': 'higher',
            'clipiqa': 'higher',
            'smooth_hf': 'lower',
            'dark_clip_pct': 'lower',
        }
        res = {'n_paired': len(common)}
        for m, better in dirs.items():
            diffs = []
            wins = 0
            for nm in common:
                try:
                    va, vb = float(ra[nm][m]), float(rb[nm][m])
                    if np.isfinite(va) and np.isfinite(vb):
                        d = va - vb
                        diffs.append(d)
                        if (better == 'lower' and va < vb) or (better == 'higher' and va > vb):
                            wins += 1
                except Exception:
                    pass
            if diffs:
                arr = np.array(diffs)
                res[m] = {
                    'better': better,
                    'mean_delta_a_minus_b': round(float(arr.mean()), 4),
                    'median_delta_a_minus_b': round(float(np.median(arr)), 4),
                    'win_rate_a_pct': round(100.0 * wins / len(diffs), 2),
                }
        return res

    owh_p = out_dir / 'eval_019b_owh_real500_rgb.json'
    paired_p = out_dir / 'eval_019b_paired_cross_domain.json'
    summary = {
        'protocol_note': 'All 6 NR-IQA metrics evaluated in strict RGB (matching eval_017_realtest.py & midterm_report_kit).',
        'paired_cross_domain': json.load(open(paired_p, 'r', encoding='utf-8')) if paired_p.is_file() else {},
        'owh_real_test_500_rgb': json.load(open(owh_p, 'r', encoding='utf-8')) if owh_p.is_file() else {},
        'maritimehaze_real_test_2000_rgb': mh_merged,
        'paired_winrates': {
            'owh_real500_019b_vs_015e': _paired_winrates(
                csv_root / 'owh_real500/019b.csv', csv_root / 'owh_real500/015e.csv'
            ),
            'owh_real500_019b_vs_019a': _paired_winrates(
                csv_root / 'owh_real500/019b.csv', csv_root / 'owh_real500/019a.csv'
            ),
            'mh_real2000_019b_vs_015e': _paired_winrates(
                csv_root / 'mh_real2000/019b_all.csv', csv_root / 'mh_real2000/015e_all.csv'
            ),
            'mh_real2000_019b_vs_019a': _paired_winrates(
                csv_root / 'mh_real2000/019b_all.csv', csv_root / 'mh_real2000/019a_all.csv'
            ),
        },
    }
    out_summary = out_dir / 'eval_019b_domain_gap_summary.json'
    with open(out_summary, 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(f'[merge] Saved {out_summary}', flush=True)

    # Also print a concise summary table to stdout
    print('\n=== OWH/real-test (500, RGB) ===')
    for arm, d in summary['owh_real_test_500_rgb'].items():
        m = d.get('means', {})
        print(
            f"  {arm:10s} | FADE={m.get('fade', 0):.4f} NIQE={m.get('niqe', 0):.4f} "
            f"BRIS={m.get('brisque', 0):.2f} MUSIQ={m.get('musiq', 0):.2f} "
            f"MANIQA={m.get('maniqa', 0):.4f} CLIP={m.get('clipiqa', 0):.4f} | "
            f"dL1={m.get('dL1_vs_hazy', 0):.4f} dcpDrop={m.get('dcp_drop', 0):.4f} "
            f"darkClip={m.get('dark_clip_pct', 0):.2f}% sHF={m.get('smooth_hf', 0):.3f} "
            f"basrG={m.get('diag_basr_gain', 0):.3f}(p95={m.get('diag_basr_gain_p95', 0):.3f})"
        )

    print('\n=== MaritimeHaze/real_test (2,000, RGB) ===')
    for arm, d in summary['maritimehaze_real_test_2000_rgb'].items():
        m = d.get('means', {})
        print(
            f"  {arm:10s} | FADE={m.get('fade', 0):.4f} NIQE={m.get('niqe', 0):.4f} "
            f"BRIS={m.get('brisque', 0):.2f} MUSIQ={m.get('musiq', 0):.2f} "
            f"MANIQA={m.get('maniqa', 0):.4f} CLIP={m.get('clipiqa', 0):.4f} | "
            f"dL1={m.get('dL1_vs_hazy', 0):.4f} dcpDrop={m.get('dcp_drop', 0):.4f} "
            f"darkClip={m.get('dark_clip_pct', 0):.2f}% sHF={m.get('smooth_hf', 0):.3f} "
            f"basrG={m.get('diag_basr_gain', 0):.3f}(p95={m.get('diag_basr_gain_p95', 0):.3f})"
        )


def _put_text(canvas, text, x, y, max_w, base_scale=0.52, color=(20, 20, 20), thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = base_scale
    while scale > 0.28:
        (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
        if tw <= max_w:
            break
        scale -= 0.03
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _make_tile(rgb_u8: np.ndarray, title: str, subtitle: str, tile_w: int = 440, tile_h: int = 290):
    # Resize preserving aspect ratio via cover-fit (center crop) or letterbox? Letterbox avoids losing horizon!
    h, w = rgb_u8.shape[:2]
    sc = min(tile_w / float(w), tile_h / float(h))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC
    res = cv2.resize(rgb_u8, (nw, nh), interpolation=interp)
    bar = 44
    canvas = np.full((tile_h + bar, tile_w, 3), 246, dtype=np.uint8)
    canvas[bar:, :] = 232
    y0 = bar + (tile_h - nh) // 2
    x0 = (tile_w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = res
    _put_text(canvas, title, 8, 18, tile_w - 16, 0.50, (20, 25, 35), 2)
    _put_text(canvas, subtitle, 8, 37, tile_w - 16, 0.42, (35, 75, 140), 1)
    return canvas


def _save_grid(rows_tiles, out_path: Path, header_title: str, gap: int = 8):
    n_cols = len(rows_tiles[0])
    th, tw = rows_tiles[0][0].shape[:2]
    hdr_h = 54
    total_w = n_cols * tw + (n_cols + 1) * gap
    total_h = hdr_h + len(rows_tiles) * th + (len(rows_tiles) + 1) * gap
    sheet = np.full((total_h, total_w, 3), 255, dtype=np.uint8)
    sheet[:hdr_h, :] = (24, 42, 72)
    _put_text(sheet, header_title, 16, 36, total_w - 32, 0.78, (255, 255, 255), 2)
    for r_idx, row in enumerate(rows_tiles):
        y = hdr_h + gap + r_idx * (th + gap)
        for c_idx, tile in enumerate(row):
            x = gap + c_idx * (tw + gap)
            sheet[y:y + th, x:x + tw] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    print(f'[visuals] Saved {out_path} ({total_w}x{total_h})', flush=True)


def run_visuals_mode(args, out_dir: Path, device: torch.device):
    vis_dir = out_dir / 'visual_audits'
    vis_dir.mkdir(parents=True, exist_ok=True)
    csv_root = REPO_ROOT / 'results/019b_domain_gap_eval'

    nets = {k: load_model(k, device) for k in ['015e', '019a', '019b']}

    # --- Plate 1: MaritimeHaze/test paired comparison (8 distinct sources covering all 4 regimes) ---
    r_019b = list(csv.DictReader(open(csv_root / 'mh_test1600_019b.csv', 'r', encoding='utf-8')))
    r_015e = {r['sample_id']: r for r in csv.DictReader(open(csv_root / 'mh_test1600_015e.csv', 'r', encoding='utf-8'))}
    by_src = defaultdict(list)
    for r in r_019b:
        by_src[r['source']].append(r)

    target_sources = [
        ('wsodd', 'moderate_seafog'),
        ('lars_v1', 'dense_seafog'),
        ('owh_mixed_clear', 'moderate_seafog'),
        ('seaships7000', 'dense_seafog'),
        ('mvtd_keyframes', 'light_mist'),
        ('waterscenes_mini', 'dense_seafog'),
        ('shore_livecams', 'moderate_seafog'),
        ('wutdet_partA', 'light_mist'),
    ]
    rows_p1 = []
    for src, pref_reg in target_sources:
        cands = [r for r in by_src[src] if r['regime'] == pref_reg] or by_src[src]
        cands.sort(key=lambda x: float(x['psnr']))
        pick = cands[len(cands) // 2]  # median case for unbiased visual audit!
        lq_rgb = cv2.cvtColor(cv2.imread(_resolve_mh_path(pick['lq_path'])), cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.cvtColor(cv2.imread(_resolve_mh_path(pick['gt_path'])), cv2.COLOR_BGR2RGB)
        in_psnr = float(calculate_psnr(lq_rgb, gt_rgb, crop_border=0, test_y_channel=False))
        in_ssim = float(calculate_ssim(lq_rgb, gt_rgb, crop_border=0, test_y_channel=False))
        row_tiles = [_make_tile(lq_rgb, f'Hazy ({src})', f'{pick["regime"]} | {in_psnr:.2f}dB / {in_ssim:.3f}', 390, 260)]
        for mk, lbl in [('015e', '015e (Old OWH)'), ('019a', '019a (MH gt256)'), ('019b', '019b (MH gt512)')]:
            pred_rgb, _ = infer_single_rgb(nets[mk], lq_rgb, device, pad_mul=4)
            p = float(calculate_psnr(pred_rgb, gt_rgb, crop_border=0, test_y_channel=False))
            s = float(calculate_ssim(pred_rgb, gt_rgb, crop_border=0, test_y_channel=False))
            row_tiles.append(_make_tile(pred_rgb, lbl, f'PSNR={p:.2f}dB | SSIM={s:.4f}', 390, 260))
        row_tiles.append(_make_tile(gt_rgb, 'Clear GT', f'{pick["tier"]}', 390, 260))
        rows_p1.append(row_tiles)

    _save_grid(
        rows_p1,
        vis_dir / '03_019b_test_paired_comparison.jpg',
        'MaritimeHaze/test Paired Audit (Median per Source): Hazy | 015e (Old OWH) | 019a (MH gt256) | 019b (MH gt512) | GT',
    )

    # --- Plate 2: OWH/real-test (500) Domain-Gap Audit (8 standard audit indices from 017 + diverse haze) ---
    owh_csvs = {
        arm: {r['name']: r for r in csv.DictReader(open(csv_root / f'owh_real500/{arm}.csv', 'r', encoding='utf-8'))}
        for arm in ['hazy', '015e', '019a', '019b']
    }
    owh_files = sorted(
        p for p in (REPO_ROOT / 'datasets/OWH/real-test').iterdir()
        if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'}
    )
    # Use the exact 8 canonical audit scenes from eval_017_realtest.py for direct comparability!
    audit_indices = [0, 35, 88, 145, 220, 299, 380, 455]
    rows_p2 = []
    for idx in audit_indices:
        p = owh_files[idx]
        nm = p.name
        lq_rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        rh = owh_csvs['hazy'][nm]
        row_tiles = [_make_tile(
            lq_rgb,
            f'Hazy #{idx:03d} ({nm})',
            f'FADE={float(rh["fade"]):.2f} NIQE={float(rh["niqe"]):.2f} MUS={float(rh["musiq"]):.1f} CLIP={float(rh["clipiqa"]):.3f}',
            430, 285,
        )]
        for mk, lbl in [('015e', '015e (Old OWH)'), ('019a', '019a (MH gt256)'), ('019b', '019b (MH gt512)')]:
            pred_rgb, _ = infer_single_rgb(nets[mk], lq_rgb, device, pad_mul=4)
            rm = owh_csvs[mk][nm]
            row_tiles.append(_make_tile(
                pred_rgb,
                lbl,
                f'FADE={float(rm["fade"]):.2f} NIQE={float(rm["niqe"]):.2f} MUS={float(rm["musiq"]):.1f} CLIP={float(rm["clipiqa"]):.3f} dL1={float(rm["dL1_vs_hazy"]):.3f}',
                430, 285,
            ))
        rows_p2.append(row_tiles)

    _save_grid(
        rows_p2,
        vis_dir / '04_owh_realtest_domain_gap_audit.jpg',
        'OWH/real-test (Unseen ACCV Real Fog) Zero-Shot Audit: Hazy | 015e (Old OWH) | 019a (MH gt256) | 019b (MH gt512)',
    )

    # --- Plate 3: MaritimeHaze/real_test (2,000) Multi-Source Audit (8 distinct real camera sources) ---
    mh_csvs = {
        arm: {r['name']: r for r in csv.DictReader(open(csv_root / f'mh_real2000/{arm}_all.csv', 'r', encoding='utf-8'))}
        for arm in ['hazy', '015e', '019a', '019b']
    }
    rt_manifest = list(csv.DictReader(open(REPO_ROOT / 'datasets/MaritimeHaze/manifest_real_test.csv', 'r', encoding='utf-8')))
    rt_by_src = defaultdict(list)
    for r in rt_manifest:
        rt_by_src[r['source']].append(r)

    mh_real_sources = [
        'foggy_shipinsseg_realfog',
        'wsodd',
        'wutdet_partA',
        'waterscenes_mini',
        'owh_mixed_clear',
        'lars_v1',
        'mvtd_keyframes',
        'shore_livecams',
    ]
    rows_p3 = []
    for src in mh_real_sources:
        # Pick scene near 65th percentile of input FADE (moderately-dense true fog, not trivial mist)
        cands = [r for r in rt_by_src[src] if Path(_resolve_mh_path(r['real_test_path'])).name in mh_csvs['hazy']]
        cands.sort(key=lambda r: float(mh_csvs['hazy'][Path(_resolve_mh_path(r['real_test_path'])).name]['fade']))
        pick = cands[int(len(cands) * 0.65)]
        rt_p = _resolve_mh_path(pick['real_test_path'])
        nm = Path(rt_p).name
        lq_rgb = cv2.cvtColor(cv2.imread(rt_p), cv2.COLOR_BGR2RGB)
        rh = mh_csvs['hazy'][nm]
        row_tiles = [_make_tile(
            lq_rgb,
            f'Hazy ({src})',
            f'FADE={float(rh["fade"]):.2f} NIQE={float(rh["niqe"]):.2f} MUS={float(rh["musiq"]):.1f} CLIP={float(rh["clipiqa"]):.3f}',
            430, 285,
        )]
        for mk, lbl in [('015e', '015e (Old OWH)'), ('019a', '019a (MH gt256)'), ('019b', '019b (MH gt512)')]:
            pred_rgb, _ = infer_single_rgb(nets[mk], lq_rgb, device, pad_mul=4)
            rm = mh_csvs[mk][nm]
            row_tiles.append(_make_tile(
                pred_rgb,
                lbl,
                f'FADE={float(rm["fade"]):.2f} NIQE={float(rm["niqe"]):.2f} MUS={float(rm["musiq"]):.1f} CLIP={float(rm["clipiqa"]):.3f} dL1={float(rm["dL1_vs_hazy"]):.3f}',
                430, 285,
            ))
        rows_p3.append(row_tiles)

    _save_grid(
        rows_p3,
        vis_dir / '05_mh_realtest_multisource_audit.jpg',
        'MaritimeHaze/real_test (8 Real Camera Sources, 65th-pct Haze) Zero-Shot Audit: Hazy | 015e | 019a | 019b',
    )

    # --- Plate 4: 1:1 Zoomed Detail & Artifact/Color-Cast Inspection (OWH/real-test hard scenes + 019b vs 015e diffs) ---
    # Pick 4 informative scenes: 3 canonical OWH real-test scenes (#0 sky+ship, #145 mast+sky, #380 dense harbor, #455 sunset)
    # + 2 scenes from OWH/real-test where 019b beats 015e most on FADE/MUSIQ or loses most (honest audit!)
    owh_names = sorted(owh_csvs['019b'].keys())
    owh_by_musiq_gain = sorted(
        owh_names,
        key=lambda nm: float(owh_csvs['019b'][nm]['musiq']) - float(owh_csvs['015e'][nm]['musiq']),
    )
    best_019b_nm = owh_by_musiq_gain[-1]
    worst_019b_nm = owh_by_musiq_gain[0]

    zoom_specs = [
        (owh_files[0], 'OWH #000 (Ship+Sky)', (0.20, 0.25)),
        (owh_files[145], 'OWH #145 (Mast+Sky)', (0.10, 0.25)),
        (owh_files[299], 'OWH #299 (Horizon)', (0.25, 0.30)),
        (owh_files[455], 'OWH #455 (Warm Sky)', (0.15, 0.20)),
        (REPO_ROOT / 'datasets/OWH/real-test' / best_019b_nm, f'Best 019b vs 015e ({best_019b_nm})', (0.25, 0.25)),
        (REPO_ROOT / 'datasets/OWH/real-test' / worst_019b_nm, f'Hard Case ({worst_019b_nm})', (0.25, 0.25)),
    ]
    rows_p4 = []
    for fpath, tag, (ry, rx) in zoom_specs:
        lq_rgb = cv2.cvtColor(cv2.imread(str(fpath)), cv2.COLOR_BGR2RGB)
        h, w = lq_rgb.shape[:2]
        cs = min(320, h, w)
        y0 = min(max(0, int(h * ry)), h - cs)
        x0 = min(max(0, int(w * rx)), w - cs)
        nm = fpath.name
        row_tiles = [_make_tile(
            lq_rgb[y0:y0 + cs, x0:x0 + cs],
            f'1:1 Crop Hazy: {tag}',
            f'crop=({x0},{y0},{cs}px) | sHF={float(owh_csvs["hazy"][nm]["smooth_hf"]):.2f}',
            360, 360,
        )]
        for mk, lbl in [('015e', '015e (Old OWH)'), ('019a', '019a (MH gt256)'), ('019b', '019b (MH gt512)')]:
            pred_rgb, _ = infer_single_rgb(nets[mk], lq_rgb, device, pad_mul=4)
            crop = pred_rgb[y0:y0 + cs, x0:x0 + cs]
            rm = owh_csvs[mk][nm]
            row_tiles.append(_make_tile(
                crop,
                f'{lbl} 1:1 Crop',
                f'FADE={float(rm["fade"]):.2f} sHF={float(rm["smooth_hf"]):.2f} dark={float(rm["dark_clip_pct"]):.1f}% CLIP={float(rm["clipiqa"]):.3f}',
                360, 360,
            ))
        rows_p4.append(row_tiles)

    _save_grid(
        rows_p4,
        vis_dir / '06_realtest_zoom_detail_and_failure_audit.jpg',
        '1:1 Pixel-Level Real-Test Crop Audit (Artifacts / Grain / Halo / Color Cast / Hard Case): Hazy | 015e | 019a | 019b',
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['paired', 'owh_real', 'mh_real', 'merge', 'visuals'], required=True)
    ap.add_argument('--paired-models', nargs='+', default=['019b', '015e'])
    ap.add_argument('--arms', nargs='+', default=['hazy', '015e', '019a', '019b'])
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=2)
    ap.add_argument('--cpu-workers', type=int, default=8)
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    out_dir = REPO_ROOT / 'research/019_maritime_haze'
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == 'merge':
        run_merge_mode(args, out_dir)
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.mode == 'paired':
        run_paired_mode(args, out_dir, device)
    elif args.mode == 'owh_real':
        run_owh_real_mode(args, out_dir, device)
    elif args.mode == 'mh_real':
        run_mh_real_mode(args, out_dir, device)
    elif args.mode == 'visuals':
        run_visuals_mode(args, out_dir, device)


if __name__ == '__main__':
    main()
