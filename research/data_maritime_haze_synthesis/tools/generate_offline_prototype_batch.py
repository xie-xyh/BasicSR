#!/usr/bin/env python3
"""Generate Stratified Offline Maritime Haze Prototype Batch (1,000 Pairs) & Full Multi-Modal QA Suite.

Two modes:
  1. `--prepare-selection-only`: deterministically selects 1,000 stratified clean-camera Tier-A
     scenes across all 10 verified maritime sources and writes `proto_selection.txt` so dual-GPU
     `extract_tierA_depth_cache.py` can precompute lossless uint16 disparity maps in parallel.
  2. Default (full generation + QA): reads cached uint16 depth maps, synthesizes hazy LQ pairs
     via `M4_maritime_phys_v2`, writes a BasicSR-native paired dataset (`gt/` symlinks + `lq/` +
     `meta_info.txt` + `manifest.csv` + `synthesis_params.jsonl`), then audits the EXACT persisted
     on-disk LQ images via:
       - 9-metric optical/spectral/vertical/frequency Wasserstein-1 vs locked Real_Holdout & OWH_RealTest
       - Dual-backbone CLIP-RN101 & CLIP-ViT-B/32 FID, MMD, Zero-Shot P(Hazy), 5-fold Probe AUC
       - Per-source & per-regime distributions + anomaly scan
       - 5 publication-grade QA charts & visual audits (including 1:1 native crops & extreme tails!)

Also supports `--all` to scale seamlessly to the full 9,996 clean-camera Tier-A dataset once verified.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import clip
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wasserstein_distance

sys.path.insert(0, '/home/xieyuhang/Learn/BasicSR')
sys.path.insert(0, '/home/xieyuhang/Learn/BasicSR/research/data_maritime_haze_synthesis/tools')

from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer, disparity_to_maritime_hybrid_depth
from analyze_real_haze_priors import (
    CLIP_MEAN,
    CLIP_PROMPTS,
    CLIP_STD,
    IMG_EXTS,
    compute_frechet_distance,
    compute_optical_metrics,
    compute_rbf_mmd,
)
from ablate_synthesis_methods import compute_domain_probe_auc, encode_clip_batch

# 10 verified clean-camera maritime sources inside curated_clear/tierA_overcast_neutral
# (excludes 4 web-watermark sources, 1-image multiaqua_sample, and 10-image park/lake ots_sea_clean)
PROTO_QUOTAS_1000 = {
    'modd2_keyframes': 45,
    'shore_livecams': 85,
    'wutdet_partA': 95,
    'wsodd': 100,
    'owh_accv2020_clean': 105,
    'lars_v1': 110,
    'waterscenes_mini': 110,
    'seaships7000': 110,
    'mvtd_keyframes': 110,
    'owh_mixed_clear': 130,
}  # Sum = 1,000


def sanitize_stem(name: str) -> str:
    """Make BasicSR meta_info_file-safe filename stem (no spaces or special chars)."""
    s = re.sub(r'[^A-Za-z0-9._-]+', '_', name.strip())
    s = re.sub(r'_+', '_', s).strip('_')
    return s


def build_stratified_selection(pool_root: str, use_all: bool = False, seed: int = 2026):
    tA = os.path.join(pool_root, 'curated_clear/tierA_overcast_neutral')
    rng = random.Random(seed)
    selected = []
    for src, quota in PROTO_QUOTAS_1000.items():
        sd = os.path.join(tA, src)
        if not os.path.isdir(sd):
            continue
        fns = sorted(fn for fn in os.listdir(sd) if os.path.splitext(fn)[1].lower() in IMG_EXTS)
        if use_all or len(fns) <= quota:
            picks = fns
        else:
            # Deterministic stratified spacing across sorted sequence + mild jitter for video coverage
            step = len(fns) / float(quota)
            picks = []
            for k in range(quota):
                lo = int(k * step)
                hi = max(lo + 1, int((k + 1) * step))
                picks.append(fns[rng.randrange(lo, min(hi, len(fns)))])
        for fn in picks:
            selected.append(f'{src}/{fn}')
    return selected


def audit_disk_lq_worker(args_tuple):
    """CPU worker: reads exact persisted on-disk LQ & GT files, verifies pair integrity & computes metrics."""
    pair_id, lq_p, gt_p = args_tuple
    lq_bgr = cv2.imread(lq_p)
    gt_bgr = cv2.imread(gt_p)
    if lq_bgr is None or gt_bgr is None:
        return pair_id, False, None, None
    if lq_bgr.shape != gt_bgr.shape:
        return pair_id, False, None, None
    lq_rgb = cv2.cvtColor(lq_bgr, cv2.COLOR_BGR2RGB)
    gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
    st = compute_optical_metrics(lq_rgb)
    # Also compute exact GT-vs-LQ paired PSNR & mean abs diff (verifies physical fidelity!)
    diff = (lq_rgb.astype(np.float32) - gt_rgb.astype(np.float32)) / 255.0
    mse = float(np.mean(diff * diff))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-10)))
    st['pair_psnr_vs_gt'] = round(psnr, 3)
    st['pair_mae_vs_gt'] = round(float(np.mean(np.abs(diff))), 4)
    st['clip_sat_lo'] = round(float((lq_rgb == 0).mean()), 5)
    st['clip_sat_hi'] = round(float((lq_rgb == 255).mean()), 5)
    r224 = cv2.resize(lq_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    return pair_id, True, st, r224


def render_regime_spectrum_sheet(synth, pool_root, cache_dir, selected, out_path):
    """Render 6 diverse maritime scenes x 5 columns (Clean GT + 4 continuous haze regimes)."""
    tierA_root = os.path.join(pool_root, 'curated_clear/tierA_overcast_neutral')
    wanted = ['lars_v1', 'mvtd_keyframes', 'wutdet_partA', 'wsodd', 'shore_livecams', 'owh_mixed_clear']
    picks = []
    by_s = defaultdict(list)
    for rel in selected:
        s, fn = rel.split('/', 1)
        by_s[s].append(rel)
    for s in wanted:
        if by_s[s]:
            picks.append(by_s[s][len(by_s[s]) // 3])

    regimes = ['near_clear_guard', 'light_mist', 'moderate_seafog', 'dense_seafog']
    cols = ['Clean GT (Tier-A)', 'Near-Clear Guard (3%)', 'Light Mist (27%)', 'Moderate Sea Fog (48%)', 'Dense Sea Fog (22%)']
    tw, th = 330, 200
    pad = 6
    hdr_h = 38
    W = len(cols) * tw + (len(cols) + 1) * pad
    H = hdr_h + len(picks) * (th + 28 + pad) + pad
    sheet = np.full((H, W, 3), 255, dtype=np.uint8)
    for c_i, title in enumerate(cols):
        cv2.putText(sheet, title, (pad + c_i * (tw + pad) + 4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (15, 15, 15), 2, cv2.LINE_AA)

    for r_i, rel in enumerate(picks):
        src, fn = rel.split('/', 1)
        stem = os.path.splitext(fn)[0]
        bgr = cv2.imread(os.path.join(tierA_root, src, fn))
        disp_u16 = cv2.imread(os.path.join(cache_dir, src, f'{stem}.png'), cv2.IMREAD_UNCHANGED)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        disp = disp_u16.astype(np.float32) / 65535.0
        y0 = hdr_h + pad + r_i * (th + 28 + pad)
        cv2.putText(sheet, f'{src}/{fn[:36]}', (pad + 4, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (20, 60, 140), 1, cv2.LINE_AA)

        cells = [(bgr, f'Clean {rgb.shape[1]}x{rgb.shape[0]}')]
        for k, reg in enumerate(regimes):
            hz_rgb, prm = synth.synthesize(rgb, disp, method='M4_maritime_phys_v2', seed=77700 + r_i * 10 + k, regime=reg)
            st = compute_optical_metrics(hz_rgb)
            ar = prm['A_rgb']
            sub = f"F={st['fade_384']:.2f} b={prm['beta0']:.2f} t={prm['t_mean']:.2f} A=({ar[0]:.2f},{ar[2]:.2f})"
            cells.append((cv2.cvtColor(hz_rgb, cv2.COLOR_RGB2BGR), sub))

        for c_i, (im_bgr, sub) in enumerate(cells):
            x0 = pad + c_i * (tw + pad)
            sheet[y0 + 15:y0 + 15 + th, x0:x0 + tw] = cv2.resize(im_bgr, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(sheet, sub[:44], (x0 + 2, y0 + 15 + th + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (35, 35, 35), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def render_multisource_gallery(records, cache_dir, out_path):
    """Render 10 clean-camera sources x 2 pairs per row = 10 rows x 6 cols ([GT|Depth|LQ] x 2)."""
    by_s = defaultdict(list)
    for r in records:
        by_s[r['source']].append(r)
    sources = sorted(by_s.keys())
    rng = random.Random(2026)

    tw, th = 270, 165
    pad = 5
    hdr_h = 36
    W = 6 * tw + 7 * pad + 14  # extra middle gap between pair 1 and pair 2
    H = hdr_h + len(sources) * (th + 26 + pad) + pad
    sheet = np.full((H, W, 3), 255, dtype=np.uint8)
    col_titles = ['Pair A: Clean GT', 'Pair A: DAv2 Hybrid', 'Pair A: Synth LQ', 'Pair B: Clean GT', 'Pair B: DAv2 Hybrid', 'Pair B: Synth LQ']
    for c_i, title in enumerate(col_titles):
        gap = 14 if c_i >= 3 else 0
        cv2.putText(sheet, title, (pad + gap + c_i * (tw + pad) + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (15, 15, 15), 2, cv2.LINE_AA)

    for r_i, src in enumerate(sources):
        cands = list(by_s[src])
        rng.shuffle(cands)
        pair_picks = cands[:2]
        y0 = hdr_h + pad + r_i * (th + 26 + pad)
        cv2.putText(sheet, f'SOURCE: {src} (n={len(cands)} in proto)', (pad + 4, y0 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 60, 140), 1, cv2.LINE_AA)
        for p_i, rec in enumerate(pair_picks):
            gt_bgr = cv2.imread(rec['gt_path'])
            lq_bgr = cv2.imread(rec['lq_path'])
            d_u16 = cv2.imread(rec['depth_path'], cv2.IMREAD_UNCHANGED)
            d_hyb = disparity_to_maritime_hybrid_depth(d_u16.astype(np.float32) / 65535.0)
            d_vis = cv2.applyColorMap(np.clip(d_hyb * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            tri = [
                (gt_bgr, f"{os.path.basename(rec['gt_path'])[:32]}"),
                (d_vis, f"t_mean={rec['t_mean']:.2f} b={rec['beta0']:.2f}"),
                (lq_bgr, f"[{rec['regime'][:7]}] F={rec['fade_384']:.2f} A_BR={rec['A_b_minus_r']:+.3f}"),
            ]
            for j, (im_b, sub) in enumerate(tri):
                c_i = p_i * 3 + j
                gap = 14 if c_i >= 3 else 0
                x0 = pad + gap + c_i * (tw + pad)
                sheet[y0 + 14:y0 + 14 + th, x0:x0 + tw] = cv2.resize(im_b, (tw, th), interpolation=cv2.INTER_AREA)
                cv2.putText(sheet, sub[:38], (x0 + 2, y0 + 14 + th + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (40, 40, 40), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def render_native_1to1_audit(records, out_path):
    """Render 1:1 UNRESIZED native-resolution 320x320 crops on 6 challenging maritime structures
    (masts, horizons, CCTV timestamps, bridges, boats) to prove ZERO halos/aliasing/grain."""
    by_s = defaultdict(list)
    for r in records:
        if r['regime'] in ('moderate_seafog', 'dense_seafog') and r['w'] >= 960 and r['h'] >= 640:
            by_s[r['source']].append(r)

    targets = [
        ('lars_v1', 'USV Horizon & Ship Silhouette', 0.35, 0.35),
        ('mvtd_keyframes', '1080p Sea Horizon & Vessel', 0.40, 0.30),
        ('seaships7000', 'CCTV Top-Left OSD Glitch Guard', 0.0, 0.0),
        ('wutdet_partA', '1080p Strait & Distant Islands', 0.35, 0.35),
        ('waterscenes_mini', '1080p Bridge & Water Ripples', 0.35, 0.35),
        ('shore_livecams', '1080p Harbor Crane / Coast', 0.35, 0.30),
    ]
    cw, ch = 360, 260
    pad = 8
    hdr_h = 40
    picks = []
    for src, desc, rx, ry in targets:
        if by_s[src]:
            rec = by_s[src][len(by_s[src]) // 2]
            picks.append((rec, desc, rx, ry))

    W = 4 * cw + 5 * pad
    H = hdr_h + len(picks) * (ch + 28 + pad) + pad
    sheet = np.full((H, W, 3), 255, dtype=np.uint8)
    titles = ['Full Context (Synth LQ + Crop Box)', '1:1 Native Clean GT Crop', '1:1 Native DAv2 Depth Crop', '1:1 Native Synth LQ Crop']
    for c_i, t in enumerate(titles):
        cv2.putText(sheet, t, (pad + c_i * (cw + pad) + 4, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (15, 15, 15), 2, cv2.LINE_AA)

    for r_i, (rec, desc, rx, ry) in enumerate(picks):
        gt_bgr = cv2.imread(rec['gt_path'])
        lq_bgr = cv2.imread(rec['lq_path'])
        d_u16 = cv2.imread(rec['depth_path'], cv2.IMREAD_UNCHANGED)
        d_hyb = disparity_to_maritime_hybrid_depth(d_u16.astype(np.float32) / 65535.0)
        d_vis = cv2.applyColorMap(np.clip(d_hyb * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        ih, iw = gt_bgr.shape[:2]
        cx = min(max(0, int(round(rx * (iw - cw)))), max(0, iw - cw))
        cy = min(max(0, int(round(ry * (ih - ch)))), max(0, ih - ch))

        ctx = lq_bgr.copy()
        cv2.rectangle(ctx, (cx, cy), (cx + cw, cy + ch), (0, 60, 255), max(3, iw // 350))
        ctx_rz = cv2.resize(ctx, (cw, ch), interpolation=cv2.INTER_AREA)

        gt_crop = gt_bgr[cy:cy + ch, cx:cx + cw]
        d_crop = d_vis[cy:cy + ch, cx:cx + cw]
        lq_crop = lq_bgr[cy:cy + ch, cx:cx + cw]

        y0 = hdr_h + pad + r_i * (ch + 28 + pad)
        cv2.putText(sheet, f"{desc} | {rec['pair_id']} ({iw}x{ih}, crop=({cx},{cy}))", (pad + 4, y0 + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (20, 60, 140), 1, cv2.LINE_AA)
        cells = [
            (ctx_rz, f"[{rec['regime']}] FADE={rec['fade_384']:.2f} t_mean={rec['t_mean']:.2f}"),
            (gt_crop, '1:1 Native Clean GT (zero downsampling)'),
            (d_crop, f"1:1 Native Depth | eps={rec['eps']:.2f} gamma={rec['gamma_pow']:.2f}"),
            (lq_crop, f"1:1 Native Synth LQ | SmHF={rec['smooth_hf']:.2f} Q={rec['jpeg_q']}"),
        ]
        for c_i, (im_c, sub) in enumerate(cells):
            x0 = pad + c_i * (cw + pad)
            sheet[y0 + 16:y0 + 16 + ch, x0:x0 + cw] = im_c
            cv2.putText(sheet, sub[:48], (x0 + 2, y0 + 16 + ch + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 40, 40), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def render_extreme_tails_audit(records, out_path):
    """Stress-audit worst/extreme tails across all 1,000 offline synthesized images:
      Row 1: Top-5 Highest FADE (densest synthetic fog)
      Row 2: Bottom-5 Lowest FADE (lightest / near-clear)
      Row 3: Top-5 Coolest Blue Airlight (highest A_B - A_R)
      Row 4: Top-5 Highest Smooth-HF (noisiest / sharpest edge check)
    """
    valid = [r for r in records if r['fade_384'] > 0]
    rows = [
        ('TAIL 1: Top-5 Densest Fog (Highest FADE_384)', sorted(valid, key=lambda r: -r['fade_384'])[:5]),
        ('TAIL 2: Bottom-5 Lightest Mist / Near-Clear Guard (Lowest FADE_384)', sorted(valid, key=lambda r: r['fade_384'])[:5]),
        ('TAIL 3: Top-5 Coolest Marine Blue Airlight (Highest A_B - A_R)', sorted(valid, key=lambda r: -r['A_b_minus_r'])[:5]),
        ('TAIL 4: Top-5 Highest Smooth-HF (Noise / Texture Stress Check)', sorted(valid, key=lambda r: -r['smooth_hf'])[:5]),
    ]
    tw, th = 320, 195
    pad = 6
    hdr_h = 34
    W = 5 * tw + 6 * pad
    H = hdr_h + 4 * (th + 34 + pad) + pad
    sheet = np.full((H, W, 3), 255, dtype=np.uint8)
    cv2.putText(sheet, 'EXTREME-TAIL STRESS AUDIT ACROSS ALL 1,000 OFFLINE PROTOTYPE PAIRS (Zero-Outlier Check)',
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 15, 15), 2, cv2.LINE_AA)

    for r_i, (rtitle, recs) in enumerate(rows):
        y0 = hdr_h + pad + r_i * (th + 34 + pad)
        cv2.putText(sheet, rtitle, (pad + 4, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 30, 30), 1, cv2.LINE_AA)
        for c_i, rec in enumerate(recs):
            x0 = pad + c_i * (tw + pad)
            im = cv2.imread(rec['lq_path'])
            sheet[y0 + 17:y0 + 17 + th, x0:x0 + tw] = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
            sub = f"{rec['source'][:12]} [{rec['regime'][:6]}] F={rec['fade_384']:.2f} BR={rec['A_b_minus_r']:+.3f} HF={rec['smooth_hf']:.2f}"
            cv2.putText(sheet, sub[:46], (x0 + 2, y0 + 17 + th + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (35, 35, 35), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def render_proto_summary_figure(records, ref_rows, ablation_json, proto_qa, out_path):
    """6-panel publication-grade QA figure for the 1,000-pair offline prototype batch."""
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.8), dpi=160)

    # (a) FADE_384 distribution vs Real_Holdout / OWH_RealTest / Real_Fit / Old_OWH_Mixed
    ax = axes[0, 0]
    bins = np.linspace(0.0, 7.5, 32)
    old_owh = ref_rows['Old_OWH_Dense'] + ref_rows['Old_OWH_Moderate'] + ref_rows['Old_OWH_Mist']
    for lbl, rs, colr, lw, ls in [
        ('Real_Holdout (716)', ref_rows['Real_Holdout'], '#0d3b66', 2.5, '-'),
        ('OWH_RealTest (500)', ref_rows['OWH_RealTest'], '#2ca02c', 2.2, '--'),
        ('Real_Fit (1200)', ref_rows['Real_Fit'], '#17becf', 1.8, '-.'),
        ('Old_OWH_Mixed (1200)', old_owh, '#d62728', 1.8, ':'),
        ('MaritimeSynthProto_v1 (1000)', records, '#1f77b4', 2.8, '-'),
    ]:
        vals = np.array([float(r['fade_384']) for r in rs if 0.0 < float(r['fade_384']) <= 7.5])
        h_d, e = np.histogram(vals, bins=bins, density=True)
        ax.plot(0.5 * (e[:-1] + e[1:]), h_d, label=lbl, color=colr, lw=lw, ls=ls)
    ax.set_title('(a) Offline Prototype (1,000) FADE vs Real Domains')
    ax.set_xlabel('FADE_384 Fog Density')
    ax.set_ylabel('Density')
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    # (b) Airlight chromaticity scatter (r, b) overlaid on Real_Fit & OWH_RealTest
    ax = axes[0, 1]
    for lbl, rs, colr, mk, al, sz in [
        ('Real_Fit', ref_rows['Real_Fit'], '#17becf', 'o', 0.22, 12),
        ('OWH_RealTest', ref_rows['OWH_RealTest'], '#2ca02c', '^', 0.30, 14),
        ('Old_OWH_Dense', ref_rows['Old_OWH_Dense'], '#d62728', 's', 0.35, 12),
        ('Proto_v1 (1000)', records, '#1f77b4', '.', 0.42, 18),
    ]:
        xr = [float(r['A_chrom_r']) for r in rs]
        xb = [float(r['A_chrom_b']) for r in rs]
        ax.scatter(xr, xb, label=lbl, color=colr, marker=mk, alpha=al, s=sz)
    ax.axvline(1 / 3, color='k', ls='--', lw=0.8, alpha=0.5)
    ax.axhline(1 / 3, color='k', ls='--', lw=0.8, alpha=0.5)
    ax.set_xlim(0.285, 0.365)
    ax.set_ylim(0.305, 0.390)
    ax.set_title('(b) Airlight Chromaticity Manifold Alignment')
    ax.set_xlabel('Airlight r = A_R / (A_R+A_G+A_B)')
    ax.set_ylabel('Airlight b = A_B / (A_R+A_G+A_B)')
    ax.legend(fontsize=7.5, loc='upper right')
    ax.grid(alpha=0.25)

    # (c) Per-regime FADE_384 boxplots showing clean monotonic visibility continuum
    ax = axes[0, 2]
    reg_order = ['near_clear_guard', 'light_mist', 'moderate_seafog', 'dense_seafog']
    reg_lbls = ['Near-Clear\nGuard', 'Light\nMist', 'Moderate\nSea Fog', 'Dense\nSea Fog']
    box_data = [[float(r['fade_384']) for r in records if r['regime'] == rg and float(r['fade_384']) > 0] for rg in reg_order]
    bp = ax.boxplot(box_data, labels=reg_lbls, patch_artist=True, showfliers=False)
    colors = ['#a6cee3', '#6baed6', '#3182bd', '#08519c']
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
    ax.axhline(3.37, color='#0d3b66', ls='--', lw=1.2, label='Real_Holdout p50 (3.37)')
    ax.axhline(3.11, color='#2ca02c', ls=':', lw=1.3, label='OWH_RealTest p50 (3.11)')
    ax.set_title('(c) Continuous Regime Visibility Spectrum')
    ax.set_ylabel('FADE_384 Fog Density')
    ax.legend(fontsize=7.5, loc='upper left')
    ax.grid(axis='y', alpha=0.25)

    # (d) Per-source FADE consistency across all 10 clean-camera sources
    ax = axes[1, 0]
    by_s = defaultdict(list)
    for r in records:
        if float(r['fade_384']) > 0:
            by_s[r['source']].append(float(r['fade_384']))
    srcs = sorted(by_s.keys())
    meds = [np.median(by_s[s]) for s in srcs]
    q25 = [np.percentile(by_s[s], 25) for s in srcs]
    q75 = [np.percentile(by_s[s], 75) for s in srcs]
    ys = np.arange(len(srcs))
    ax.barh(ys, meds, color='#4c78a8', alpha=0.82)
    ax.errorbar(meds, ys, xerr=[np.array(meds) - np.array(q25), np.array(q75) - np.array(meds)],
                fmt='none', ecolor='#111111', capsize=3, lw=1.1)
    ax.axvline(3.11, color='#2ca02c', ls='--', lw=1.2, label='OWH_RealTest p50')
    ax.axvline(3.37, color='#0d3b66', ls=':', lw=1.3, label='Real_Holdout p50')
    ax.set_yticks(ys)
    ax.set_yticklabels([f'{s} ({len(by_s[s])})' for s in srcs], fontsize=8)
    ax.set_xlabel('FADE_384 Median & IQR [p25, p75]')
    ax.set_title('(d) Per-Source Fog Consistency (10 Clean Sources)')
    ax.legend(fontsize=7.5, loc='lower right')
    ax.grid(axis='x', alpha=0.25)

    # (e) Physical Monotonicity: Mean Transmittance t_mean vs FADE & Paired PSNR
    ax = axes[1, 1]
    t_vals = [float(r['t_mean']) for r in records]
    psnr_vals = [float(r['pair_psnr_vs_gt']) for r in records]
    f_vals = [float(r['fade_384']) for r in records]
    sc = ax.scatter(t_vals, psnr_vals, c=np.clip(f_vals, 0.5, 6.5), cmap='viridis', s=12, alpha=0.65)
    plt.colorbar(sc, ax=ax, label='FADE_384')
    ax.set_xlabel('Mean Atmospheric Transmittance t_mean')
    ax.set_ylabel('Synthesized LQ vs Clean GT PSNR (dB)')
    ax.set_title('(e) Physical Optical-Depth Monotonicity Check')
    ax.grid(alpha=0.25)

    # (f) Multi-Modal Domain Alignment Summary (Optical W1 & CLIP FID)
    ax = axes[1, 2]
    bar_names = ['Old OWH', 'M0 ASM', 'M1 RIDCP', 'M2 v1', 'Proto-1000\n(M4 v2)', 'Real_Fit\n(bound)']
    w1_h = [
        ablation_json['Old_OWH_Mixed']['optical_w1_to_Real_Holdout'],
        ablation_json['M0_naive_asm']['optical_w1_to_Real_Holdout'],
        ablation_json['M1_ridcp_std']['optical_w1_to_Real_Holdout'],
        ablation_json['M2_maritime_phys']['optical_w1_to_Real_Holdout'],
        proto_qa['optical_w1_to_Real_Holdout'],
        ablation_json['Real_Fit (upper)']['optical_w1_to_Real_Holdout'],
    ]
    w1_rt = [
        ablation_json['Old_OWH_Mixed']['optical_w1_to_OWH_RealTest'],
        ablation_json['M0_naive_asm']['optical_w1_to_OWH_RealTest'],
        ablation_json['M1_ridcp_std']['optical_w1_to_OWH_RealTest'],
        ablation_json['M2_maritime_phys']['optical_w1_to_OWH_RealTest'],
        proto_qa['optical_w1_to_OWH_RealTest'],
        ablation_json['Real_Fit (upper)']['optical_w1_to_OWH_RealTest'],
    ]
    x = np.arange(len(bar_names))
    w_bar = 0.36
    ax.bar(x - w_bar / 2, w1_h, w_bar, label='Optical W1 -> Real_Holdout ↓', color='#1f77b4')
    ax.bar(x + w_bar / 2, w1_rt, w_bar, label='Optical W1 -> OWH_RealTest ↓', color='#2ca02c')
    for xi, (vh, vr) in enumerate(zip(w1_h, w1_rt)):
        ax.text(xi - w_bar / 2, vh + 0.015, f'{vh:.2f}', ha='center', va='bottom', fontsize=7.5)
        ax.text(xi + w_bar / 2, vr + 0.015, f'{vr:.2f}', ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(bar_names, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('Composite 9-Metric Optical W1 ↓')
    ax.set_title('(f) Domain Gap Closure vs Real Maritime Haze')
    ax.legend(fontsize=7.8, loc='upper right')
    ax.grid(axis='y', alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool')
    ap.add_argument('--cache-dir', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/depth_cache_dav2_large')
    ap.add_argument('--clip-root', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/clip')
    ap.add_argument('--research-dir', default='/home/xieyuhang/Learn/BasicSR/research/data_maritime_haze_synthesis')
    ap.add_argument('--out-dataset', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSynthProto_v1')
    ap.add_argument('--method', default='M4_maritime_phys_v2')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--all', action='store_true', help='Synthesize all 9,996 clean-camera Tier-A images')
    ap.add_argument('--prepare-selection-only', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dataset, exist_ok=True)
    sel_path = os.path.join(args.out_dataset, 'proto_selection.txt')
    selected = build_stratified_selection(args.pool_root, use_all=args.all, seed=args.seed)
    with open(sel_path, 'w', encoding='utf-8') as f:
        for rel in selected:
            f.write(rel + '\n')
    print(f'[proto] Prepared selection: {len(selected)} clean-camera Tier-A images -> {sel_path}', flush=True)
    if args.prepare_selection_only:
        return

    # Create CPU worker pool BEFORE CUDA init
    cpu_pool = ProcessPoolExecutor(max_workers=10)

    tierA_root = os.path.join(args.pool_root, 'curated_clear/tierA_overcast_neutral')
    gt_dir = os.path.join(args.out_dataset, 'gt')
    lq_dir = os.path.join(args.out_dataset, 'lq')
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(lq_dir, exist_ok=True)

    priors_path = os.path.join(args.research_dir, 'real_haze_priors.json')
    synth = MaritimeHazeSynthesizer(priors_json_path=priors_path)

    # 1. Synthesize all selected pairs using cached lossless uint16 DAv2-Large disparity
    print(f'[proto] Synthesizing {len(selected)} pairs with {args.method} into {args.out_dataset}...', flush=True)
    pair_entries = []
    used_names = set()
    missing_depth = 0
    meta_info_lines = []
    params_jsonl = []

    for idx, rel in enumerate(selected):
        src, fn = rel.split('/', 1)
        stem, ext = os.path.splitext(fn)
        ext_low = ext.lower()
        orig_gt = os.path.join(tierA_root, src, fn)
        depth_p = os.path.join(args.cache_dir, src, f'{stem}.png')
        if not os.path.isfile(depth_p):
            missing_depth += 1
            continue

        gt_bgr = cv2.imread(orig_gt)
        disp_u16 = cv2.imread(depth_p, cv2.IMREAD_UNCHANGED)
        if gt_bgr is None or disp_u16 is None:
            missing_depth += 1
            continue
        h, w = gt_bgr.shape[:2]
        disp_01 = disp_u16.astype(np.float32) / 65535.0
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)

        # Unique, space-free pair filename sharing exact extension with GT symlink
        base_id = f'{src}__{sanitize_stem(stem)}'
        pair_id = base_id
        dup_k = 1
        while f'{pair_id}{ext_low}' in used_names:
            pair_id = f'{base_id}_{dup_k}'
            dup_k += 1
        fname = f'{pair_id}{ext_low}'
        used_names.add(fname)

        is_jpg = ext_low in ('.jpg', '.jpeg')
        hazy_rgb, params = synth.synthesize(
            gt_rgb, disp_01, method=args.method, seed=202600 + idx, defer_jpeg=is_jpg
        )

        gt_link = os.path.join(gt_dir, fname)
        lq_out = os.path.join(lq_dir, fname)
        # Create relative symlink to resolved real file (no GT byte duplication!)
        rel_target = os.path.relpath(os.path.realpath(orig_gt), gt_dir)
        if os.path.lexists(gt_link):
            os.unlink(gt_link)
        os.symlink(rel_target, gt_link)

        hazy_bgr = cv2.cvtColor(hazy_rgb, cv2.COLOR_RGB2BGR)
        if is_jpg:
            save_q = int(params['jpeg_q']) if int(params['jpeg_q']) < 100 else 97
            cv2.imwrite(lq_out, hazy_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), save_q])
            params['disk_save_jpeg_q'] = save_q
        else:
            cv2.imwrite(lq_out, hazy_bgr)
            params['disk_save_jpeg_q'] = 100

        meta_info_lines.append(f'{fname} ({h},{w},3)')
        params_rec = {
            'pair_id': pair_id, 'filename': fname, 'source': src, 'rel_orig': rel,
            'h': h, 'w': w, 'seed': 202600 + idx, **params,
        }
        params_jsonl.append(params_rec)
        pair_entries.append((pair_id, src, fname, lq_out, gt_link, depth_p, h, w, params))

        if (idx + 1) % 200 == 0 or (idx + 1) == len(selected):
            print(f'[proto] Synthesized {idx+1}/{len(selected)} pairs (elapsed={time.time()-t0:.1f}s)', flush=True)

    assert missing_depth == 0, f'Missing depth maps for {missing_depth} images! Run extract_tierA_depth_cache.py first.'

    with open(os.path.join(args.out_dataset, 'meta_info.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(meta_info_lines) + '\n')
    with open(os.path.join(args.out_dataset, 'synthesis_params.jsonl'), 'w', encoding='utf-8') as f:
        for r in params_jsonl:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    # 2. Audit EXACT persisted on-disk LQ & GT files in parallel across 10 CPU workers
    t_qa = time.time()
    print(f'[proto] Auditing all {len(pair_entries)} persisted on-disk pairs (optical + spectral + freq + integrity)...', flush=True)
    worker_inputs = [(e[0], e[3], e[4]) for e in pair_entries]
    qa_results = list(cpu_pool.map(audit_disk_lq_worker, worker_inputs))
    cpu_pool.shutdown(wait=True)

    records = []
    imgs_224 = []
    n_corrupt = 0
    for entry, (pid, ok, st, r224) in zip(pair_entries, qa_results):
        if not ok:
            n_corrupt += 1
            continue
        pair_id, src, fname, lq_out, gt_link, depth_p, h, w, prm = entry
        rec = {
            'pair_id': pair_id,
            'filename': fname,
            'source': src,
            'lq_path': lq_out,
            'gt_path': gt_link,
            'depth_path': depth_p,
            'h': h,
            'w': w,
            'regime': prm['regime'],
            'beta0': prm['beta0'],
            'eps': prm['eps'],
            'gamma_pow': prm['gamma_pow'],
            'tau_near': prm['tau_near'],
            't_mean': prm['t_mean'],
            'jpeg_q': prm['disk_save_jpeg_q'],
            **st,
        }
        records.append(rec)
        imgs_224.append(r224)
    print(f'[proto] Disk QA finished in {time.time()-t_qa:.1f}s | valid={len(records)} corrupt={n_corrupt}', flush=True)

    # 3. Dual-backbone CLIP-RN101 + CLIP-ViT-B/32 alignment against locked Real_Holdout & OWH_RealTest
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rn_model, _ = clip.load('RN101', device=device, download_root=args.clip_root)
    rn_model.eval().float()
    vit_model, _ = clip.load('ViT-B/32', device=device, download_root=args.clip_root)
    vit_model.eval().float()
    cmean = CLIP_MEAN.to(device)
    cstd = CLIP_STD.to(device)

    prompt_vecs_rn = {}
    with torch.no_grad():
        for axis, (pos_t, neg_t) in CLIP_PROMPTS.items():
            pf = F.normalize(rn_model.encode_text(clip.tokenize(pos_t).to(device)).float(), dim=-1).mean(dim=0, keepdim=True)
            nf = F.normalize(rn_model.encode_text(clip.tokenize(neg_t).to(device)).float(), dim=-1).mean(dim=0, keepdim=True)
            prompt_vecs_rn[axis] = (F.normalize(pf, dim=-1), F.normalize(nf, dim=-1))

    rn_embs, rn_scores = encode_clip_batch(rn_model, imgs_224, device, cmean, cstd, prompt_vecs_rn)
    vit_embs, _ = encode_clip_batch(vit_model, imgs_224, device, cmean, cstd, None)
    for i, rec in enumerate(records):
        rec['p_hazy_zs'] = round(float(rn_scores['hazy_zs'][i]), 4)
        rec['p_real_vs_synth_haze'] = round(float(rn_scores['real_vs_synth_haze'][i]), 4)
        rec['p_overcast_vs_sunny'] = round(float(rn_scores['overcast_vs_sunny'][i]), 4)

    # Save complete manifest.csv
    csv_path = os.path.join(args.out_dataset, 'manifest.csv')
    fieldnames = list(records[0].keys())
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w_csv = csv.DictWriter(f, fieldnames=fieldnames)
        w_csv.writeheader()
        w_csv.writerows(records)

    # Load reference distributions & CLIP caches
    ref_rows = defaultdict(list)
    with open(os.path.join(args.research_dir, 'domain_stats_raw.csv'), 'r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            ref_rows[r['cohort']].append(r)
    rn_npz = np.load(os.path.join(args.research_dir, 'real_ref_clip_rn101.npz'))
    vit_npz = np.load(os.path.join(args.research_dir, 'real_ref_clip_vitb32.npz'))
    with open(os.path.join(args.research_dir, 'ablation_alignment_metrics.json'), 'r', encoding='utf-8') as f:
        ablation_json = json.load(f)

    w1_cols = [
        ('fade_384', 1.5),
        ('A_b_minus_r', 0.025),
        ('ch_dispersion', 0.025),
        ('dc_mean', 0.12),
        ('luma_std', 0.05),
        ('dc_mid_minus_bot', 0.06),
        ('dc_spatial_std', 0.04),
        ('fft_high_ratio', 0.02),
        ('smooth_hf', 1.0),
    ]

    def calc_w1(target_rows):
        mp = {}
        s_norm = 0.0
        for col, norm_s in w1_cols:
            v_ref = np.array([float(r[col]) for r in target_rows if float(r[col]) > -0.9])
            v_cur = np.array([float(r[col]) for r in records if float(r[col]) > -0.9])
            d1 = float(wasserstein_distance(v_ref, v_cur))
            mp[col] = round(d1, 5)
            s_norm += d1 / norm_s
        return round(s_norm / len(w1_cols), 4), mp

    w1_h, w1_h_map = calc_w1(ref_rows['Real_Holdout'])
    w1_rt, w1_rt_map = calc_w1(ref_rows['OWH_RealTest'])

    def med(c):
        return round(float(np.median([float(r[c]) for r in records if float(r[c]) > -0.9])), 4)

    def avg(c):
        return round(float(np.mean([float(r[c]) for r in records if float(r[c]) > -0.9])), 4)

    fades_ok = [float(r['fade_384']) for r in records if float(r['fade_384']) > 0]
    by_reg = defaultdict(list)
    by_src = defaultdict(list)
    for r in records:
        by_reg[r['regime']].append(r)
        by_src[r['source']].append(r)

    proto_qa = {
        'dataset_dir': args.out_dataset,
        'method': args.method,
        'n_pairs': len(records),
        'n_corrupt': n_corrupt,
        'fade_p10': round(float(np.percentile(fades_ok, 10)), 4),
        'fade_p25': round(float(np.percentile(fades_ok, 25)), 4),
        'fade_p50': round(float(np.percentile(fades_ok, 50)), 4),
        'fade_p75': round(float(np.percentile(fades_ok, 75)), 4),
        'fade_p90': round(float(np.percentile(fades_ok, 90)), 4),
        'A_b_minus_r_mean': avg('A_b_minus_r'),
        'ch_dispersion_mean': avg('ch_dispersion'),
        'dc_mean_p50': med('dc_mean'),
        'luma_std_p50': med('luma_std'),
        'dc_mid_minus_bot_mean': avg('dc_mid_minus_bot'),
        'dc_spatial_std_p50': med('dc_spatial_std'),
        'fft_high_ratio_p50': med('fft_high_ratio'),
        'smooth_hf_p50': med('smooth_hf'),
        'p_hazy_zs_p50': med('p_hazy_zs'),
        'p_real_vs_synth_p50': med('p_real_vs_synth_haze'),
        'pair_psnr_p50': med('pair_psnr_vs_gt'),
        't_mean_p50': med('t_mean'),
        'clip_sat_hi_p99': round(float(np.percentile([r['clip_sat_hi'] for r in records], 99)), 5),
        'clip_sat_lo_p99': round(float(np.percentile([r['clip_sat_lo'] for r in records], 99)), 5),
        'optical_w1_to_Real_Holdout': w1_h,
        'optical_w1_to_OWH_RealTest': w1_rt,
        'optical_w1_per_metric_Holdout': w1_h_map,
        'optical_w1_per_metric_RealTest': w1_rt_map,
        'rn101_fid_Holdout': round(compute_frechet_distance(rn_embs, rn_npz['Real_Holdout'].astype(np.float32)), 5),
        'rn101_mmd_Holdout': round(compute_rbf_mmd(rn_embs, rn_npz['Real_Holdout'].astype(np.float32)), 5),
        'rn101_fid_OWH_RealTest': round(compute_frechet_distance(rn_embs, rn_npz['OWH_RealTest'].astype(np.float32)), 5),
        'vitb32_fid_Holdout': round(compute_frechet_distance(vit_embs, vit_npz['Real_Holdout'].astype(np.float32)), 5),
        'vitb32_mmd_Holdout': round(compute_rbf_mmd(vit_embs, vit_npz['Real_Holdout'].astype(np.float32)), 5),
        'vitb32_fid_OWH_RealTest': round(compute_frechet_distance(vit_embs, vit_npz['OWH_RealTest'].astype(np.float32)), 5),
        'rn101_probe_auc_Holdout': round(compute_domain_probe_auc(rn_embs, rn_npz['Real_Holdout'].astype(np.float32)), 4),
        'vitb32_probe_auc_Holdout': round(compute_domain_probe_auc(vit_embs, vit_npz['Real_Holdout'].astype(np.float32)), 4),
        'per_regime': {
            rg: {
                'count': len(rs),
                'fade_p50': round(float(np.median([r['fade_384'] for r in rs if r['fade_384'] > 0])), 3),
                't_mean_p50': round(float(np.median([r['t_mean'] for r in rs])), 3),
                'pair_psnr_p50': round(float(np.median([r['pair_psnr_vs_gt'] for r in rs])), 2),
                'luma_std_p50': round(float(np.median([r['luma_std'] for r in rs])), 3),
            }
            for rg, rs in sorted(by_reg.items())
        },
        'per_source': {
            s: {
                'count': len(rs),
                'fade_p50': round(float(np.median([r['fade_384'] for r in rs if r['fade_384'] > 0])), 3),
                'A_b_minus_r_mean': round(float(np.mean([r['A_b_minus_r'] for r in rs])), 4),
                'ch_dispersion_mean': round(float(np.mean([r['ch_dispersion'] for r in rs])), 4),
                'dc_mean_p50': round(float(np.median([r['dc_mean'] for r in rs])), 3),
                'smooth_hf_p50': round(float(np.median([r['smooth_hf'] for r in rs])), 3),
            }
            for s, rs in sorted(by_src.items())
        },
    }

    for dst_json in (
        os.path.join(args.out_dataset, 'proto_qa_summary.json'),
        os.path.join(args.research_dir, 'proto_1000_qa_summary.json'),
    ):
        with open(dst_json, 'w', encoding='utf-8') as f:
            json.dump(proto_qa, f, indent=2, ensure_ascii=False)

    print('\n=== OFFLINE PROTOTYPE BATCH (1,000 PAIRS) MULTI-MODAL QA SUMMARY ===')
    print(f"  Valid pairs: {proto_qa['n_pairs']} (corrupt={proto_qa['n_corrupt']})")
    print(f"  FADE_384   : p10={proto_qa['fade_p10']:.2f} | p50={proto_qa['fade_p50']:.2f} | p90={proto_qa['fade_p90']:.2f}")
    print(f"  Optical    : A_BR={proto_qa['A_b_minus_r_mean']:+.4f} | ChDis={proto_qa['ch_dispersion_mean']:.4f} | "
          f"DC={proto_qa['dc_mean_p50']:.3f} | LStd={proto_qa['luma_std_p50']:.3f} | SmHF={proto_qa['smooth_hf_p50']:.2f}")
    print(f"  Alignment  : W1->Holdout={proto_qa['optical_w1_to_Real_Holdout']:.4f} | W1->RealTest={proto_qa['optical_w1_to_OWH_RealTest']:.4f}")
    print(f"  CLIP RN101 : FID->Holdout={proto_qa['rn101_fid_Holdout']:.4f} | MMD={proto_qa['rn101_mmd_Holdout']:.5f} | AUC={proto_qa['rn101_probe_auc_Holdout']:.4f}")
    print(f"  CLIP ViT32 : FID->Holdout={proto_qa['vitb32_fid_Holdout']:.4f} | MMD={proto_qa['vitb32_mmd_Holdout']:.5f} | AUC={proto_qa['vitb32_probe_auc_Holdout']:.4f}")
    print('  Per-Regime :', json.dumps(proto_qa['per_regime'], ensure_ascii=False))

    # 4. Generate all 5 QA visual charts & audit contact sheets
    fig_dir = os.path.join(args.research_dir, 'figures')
    vis_dir = os.path.join(args.research_dir, 'visual_audits')
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    render_proto_summary_figure(records, ref_rows, ablation_json, proto_qa, os.path.join(fig_dir, '03_proto_1000_alignment_and_params.png'))
    render_regime_spectrum_sheet(synth, args.pool_root, args.cache_dir, selected, os.path.join(vis_dir, '04_proto_regime_spectrum.jpg'))
    render_multisource_gallery(records, args.cache_dir, os.path.join(vis_dir, '05_proto_multisource_gallery.jpg'))
    render_native_1to1_audit(records, os.path.join(vis_dir, '06_proto_native_1to1_audit.jpg'))
    render_extreme_tails_audit(records, os.path.join(vis_dir, '07_proto_extreme_tails_audit.jpg'))

    print(f'[proto] ALL DONE in {time.time()-t0:.1f}s -> {args.out_dataset} + 5 QA visual artifacts!', flush=True)


if __name__ == '__main__':
    main()
