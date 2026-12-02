#!/usr/bin/env python3
"""Controlled 1,000-Scene Same-GT Same-DAv2-Depth Benchmark:
Overwater-Haze Paper Stratified ASM (`M0b_owh_paper_asm`) vs Ours (`M4_maritime_phys_v2`).

Strictly follows the Overwater-Haze (MDPI Remote Sensing 2025) synthesis protocol:
  - Haze-level stratification: evenly partitioned 1:1:1 across
      Mist     : beta ~ Uniform[0.02, 0.04]
      Moderate : beta ~ Uniform[0.05, 0.07]
      Dense    : beta ~ Uniform[0.08, 0.10]
  - Atmospheric light A uniformly sampled from discrete neutral-gray {0.6, 0.7, 0.8, 0.9, 1.0}
  - Pure Atmospheric Scattering Model I = J * exp(-beta * d) + A * (1 - exp(-beta * d))
    using the EXACT SAME 1,000 curated Tier-A images and EXACT SAME Depth-Anything-V2-Large
    depth cache as `datasets/MaritimeSynthProto_v1/` (`M4_maritime_phys_v2`).

Outputs:
  - research/data_maritime_haze_synthesis/owh_paper_vs_m4_metrics.json
  - research/data_maritime_haze_synthesis/figures/04_owh_paper_asm_vs_m4_comparison.png
  - research/data_maritime_haze_synthesis/visual_audits/08_owh_paper_asm_vs_m4_phys_v2.jpg
"""
import argparse
import csv
import json
import os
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

from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer, clean_depth_osd_glitches
from analyze_real_haze_priors import (
    CLIP_MEAN,
    CLIP_PROMPTS,
    CLIP_STD,
    compute_frechet_distance,
    compute_optical_metrics,
    compute_rbf_mmd,
)
from ablate_synthesis_methods import compute_domain_probe_auc, encode_clip_batch


def _eval_owh_worker(task):
    idx, src, gt_path, disp_path, tier, seed = task
    bgr = cv2.imread(gt_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    d16 = cv2.imread(disp_path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
    synth = MaritimeHazeSynthesizer()
    hazy_rgb, params = synth.synthesize(rgb, d16, method='M0b_owh_paper_asm', seed=seed, regime=tier)
    st = compute_optical_metrics(hazy_rgb)
    st['source'] = src
    st['regime'] = tier
    st['beta'] = params['beta']
    st['A'] = params['A_rgb'][0]
    st['t_mean'] = params['t_mean']
    im224 = cv2.resize(hazy_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    return idx, st, im224


def _eval_existing_lq_worker(task):
    idx, src, lq_path, regime = task
    bgr = cv2.imread(lq_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    st = compute_optical_metrics(rgb)
    st['source'] = src
    st['regime'] = regime
    im224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    return idx, st, im224


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool')
    ap.add_argument('--proto-dir', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSynthProto_v1')
    ap.add_argument('--clip-root', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/clip')
    ap.add_argument('--out-dir', default='/home/xieyuhang/Learn/BasicSR/research/data_maritime_haze_synthesis')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    # Create CPU worker pool BEFORE CUDA init to avoid fork-after-CUDA deadlock
    cpu_pool = ProcessPoolExecutor(max_workers=args.workers)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Read exact 1,000 prototype entries from MaritimeSynthProto_v1/manifest.csv
    manifest_p = os.path.join(args.proto_dir, 'manifest.csv')
    with open(manifest_p, 'r', encoding='utf-8') as f:
        proto_rows = list(csv.DictReader(f))
    n_total = len(proto_rows)
    print(f'[compare_owh] Loaded {n_total} exact matched scenes from {manifest_p}', flush=True)

    # Strictly balanced 1:1:1 stratification across mist / moderate / dense (shuffled deterministically)
    rng_tier = np.random.default_rng(2026)
    tiers = (['mist'] * (n_total // 3)
             + ['moderate'] * (n_total // 3)
             + ['dense'] * (n_total - 2 * (n_total // 3)))
    rng_tier.shuffle(tiers)

    owh_tasks = []
    m4_tasks = []
    for i, r in enumerate(proto_rows):
        src = r['source']
        gt_p = r['gt_path']
        lq_p = r['lq_path']
        disp_p = r['depth_path']
        owh_tasks.append((i, src, gt_p, disp_p, tiers[i], 30000 + i))
        m4_tasks.append((i, src, lq_p, r.get('regime', '')))

    print('[compare_owh] Synthesizing & scoring 1,000 OWH-paper ASM images on DAv2-Large depth...', flush=True)
    owh_res = list(cpu_pool.map(_eval_owh_worker, owh_tasks))
    owh_res.sort(key=lambda x: x[0])
    owh_stats = [x[1] for x in owh_res]
    owh_224 = [x[2] for x in owh_res]

    print('[compare_owh] Scoring 1,000 disk-written M4_maritime_phys_v2 images (MaritimeSynthProto_v1)...', flush=True)
    m4_res = list(cpu_pool.map(_eval_existing_lq_worker, m4_tasks))
    m4_res.sort(key=lambda x: x[0])
    m4_stats = [x[1] for x in m4_res]
    m4_224 = [x[2] for x in m4_res]
    cpu_pool.shutdown(wait=True)
    print(f'[compare_owh] Optical metrics completed in {time.time()-t0:.1f}s', flush=True)

    # 2. Load cached Stage-1 real references & dual-backbone CLIP embeddings
    ref_rows = defaultdict(list)
    with open(os.path.join(args.out_dir, 'domain_stats_raw.csv'), 'r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            ref_rows[r['cohort']].append(r)
    old_owh_rows = ref_rows['Old_OWH_Dense'] + ref_rows['Old_OWH_Moderate'] + ref_rows['Old_OWH_Mist']

    rn_npz = np.load(os.path.join(args.out_dir, 'real_ref_clip_rn101.npz'))
    rn_refs = {
        'Real_Fit': rn_npz['Real_Fit'].astype(np.float32),
        'Real_Holdout': rn_npz['Real_Holdout'].astype(np.float32),
        'OWH_RealTest': rn_npz['OWH_RealTest'].astype(np.float32),
        'Old_OWH_Mixed': np.concatenate([
            rn_npz['Old_OWH_Dense'].astype(np.float32),
            rn_npz['Old_OWH_Moderate'].astype(np.float32),
            rn_npz['Old_OWH_Mist'].astype(np.float32),
        ], axis=0),
    }
    vit_npz = np.load(os.path.join(args.out_dir, 'real_ref_clip_vitb32.npz'))
    vit_refs = {k: vit_npz[k].astype(np.float32) for k in vit_npz.files}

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

    owh_rn, owh_scores = encode_clip_batch(rn_model, owh_224, device, cmean, cstd, prompt_vecs_rn)
    owh_vit, _ = encode_clip_batch(vit_model, owh_224, device, cmean, cstd, None)
    m4_rn, m4_scores = encode_clip_batch(rn_model, m4_224, device, cmean, cstd, prompt_vecs_rn)
    m4_vit, _ = encode_clip_batch(vit_model, m4_224, device, cmean, cstd, None)

    for loc, st in enumerate(owh_stats):
        st['p_hazy_zs'] = round(float(owh_scores['hazy_zs'][loc]), 4)
        st['p_real_vs_synth_haze'] = round(float(owh_scores['real_vs_synth_haze'][loc]), 4)
    for loc, st in enumerate(m4_stats):
        st['p_hazy_zs'] = round(float(m4_scores['hazy_zs'][loc]), 4)
        st['p_real_vs_synth_haze'] = round(float(m4_scores['real_vs_synth_haze'][loc]), 4)

    # 3. Compute exact 9-dim Optical W1 + Dual-Backbone CLIP FID/MMD/AUC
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
    hold_rows = ref_rows['Real_Holdout']
    rt_rows = ref_rows['OWH_RealTest']

    eval_entries = [
        ('Real_Fit (upper)', ref_rows['Real_Fit'], rn_refs['Real_Fit'], vit_refs['Real_Fit']),
        ('OWH_RealTest (ref)', ref_rows['OWH_RealTest'], rn_refs['OWH_RealTest'], vit_refs['OWH_RealTest']),
        ('Old_OWH_Mixed (1200)', old_owh_rows, rn_refs['Old_OWH_Mixed'], vit_refs['Old_OWH_Mixed']),
        ('M0b_owh_paper_asm (1000)', owh_stats, owh_rn, owh_vit),
        ('M4_maritime_phys_v2 (1000)', m4_stats, m4_rn, m4_vit),
    ]

    summary = {'n_matched_scenes': n_total, 'methods': {}, 'owh_paper_per_tier': {}}

    print('\n=== 1,000-SCENE SAME-GT SAME-DAv2-DEPTH CONTROLLED BENCHMARK ===')
    hdr = (
        f"{'Method':28s} | {'FADE':>5s} | {'A_BR':>6s} | {'ChDis':>5s} | {'DC':>5s} | {'LStd':>5s} | "
        f"{'SpStd':>5s} | {'FFTH':>6s} | {'SmHF':>5s} | {'pReal':>5s} | {'W1_H↓':>6s} | {'W1_RT↓':>6s} | "
        f"{'RN_FID↓':>7s} | {'ViT_FID↓':>8s} | {'ViT_MMD↓':>8s}"
    )
    print(hdr)
    print('-' * len(hdr))

    for name, rs, rn_e, vit_e in eval_entries:
        def calc_w1(target_rows):
            mp = {}
            s_norm = 0.0
            for col, norm_s in w1_cols:
                v_ref = np.array([float(r[col]) for r in target_rows if float(r[col]) > -0.9])
                v_cur = np.array([float(r[col]) for r in rs if float(r[col]) > -0.9])
                d1 = float(wasserstein_distance(v_ref, v_cur))
                mp[col] = round(d1, 5)
                s_norm += d1 / norm_s
            return s_norm / len(w1_cols), mp

        w1_h, w1_h_map = calc_w1(hold_rows)
        w1_rt, w1_rt_map = calc_w1(rt_rows)
        rn_fid_h = compute_frechet_distance(rn_e, rn_refs['Real_Holdout'])
        rn_mmd_h = compute_rbf_mmd(rn_e, rn_refs['Real_Holdout'])
        rn_fid_rt = compute_frechet_distance(rn_e, rn_refs['OWH_RealTest'])
        vit_fid_h = compute_frechet_distance(vit_e, vit_refs['Real_Holdout'])
        vit_mmd_h = compute_rbf_mmd(vit_e, vit_refs['Real_Holdout'])
        vit_fid_rt = compute_frechet_distance(vit_e, vit_refs['OWH_RealTest'])
        auc_rn_h = compute_domain_probe_auc(rn_e, rn_refs['Real_Holdout'], seed=42)
        auc_vit_h = compute_domain_probe_auc(vit_e, vit_refs['Real_Holdout'], seed=42)

        def med(c):
            return float(np.median([float(r[c]) for r in rs if float(r[c]) > -0.9]))

        def avg(c):
            return float(np.mean([float(r[c]) for r in rs if float(r[c]) > -0.9]))

        fades_pos = [float(r['fade_384']) for r in rs if float(r['fade_384']) > 0]
        summary['methods'][name] = {
            'n': len(rs),
            'fade_p10': round(float(np.percentile(fades_pos, 10)), 4),
            'fade_p50': round(float(np.median(fades_pos)), 4),
            'fade_p90': round(float(np.percentile(fades_pos, 90)), 4),
            'A_b_minus_r_mean': round(avg('A_b_minus_r'), 4),
            'ch_dispersion_mean': round(avg('ch_dispersion'), 4),
            'dc_mean_p50': round(med('dc_mean'), 4),
            'luma_std_p50': round(med('luma_std'), 4),
            'dc_mid_minus_bot_mean': round(avg('dc_mid_minus_bot'), 4),
            'dc_spatial_std_p50': round(med('dc_spatial_std'), 4),
            'fft_high_ratio_p50': round(med('fft_high_ratio'), 5),
            'smooth_hf_p50': round(med('smooth_hf'), 4),
            'p_hazy_zs_p50': round(med('p_hazy_zs'), 4),
            'p_real_vs_synth_p50': round(med('p_real_vs_synth_haze'), 4),
            'optical_w1_to_Real_Holdout': round(w1_h, 4),
            'optical_w1_to_OWH_RealTest': round(w1_rt, 4),
            'optical_w1_per_metric_Holdout': w1_h_map,
            'optical_w1_per_metric_RealTest': w1_rt_map,
            'rn101_fid_Holdout': round(rn_fid_h, 5),
            'rn101_mmd_Holdout': round(rn_mmd_h, 5),
            'rn101_fid_OWH_RealTest': round(rn_fid_rt, 5),
            'vitb32_fid_Holdout': round(vit_fid_h, 5),
            'vitb32_mmd_Holdout': round(vit_mmd_h, 5),
            'vitb32_fid_OWH_RealTest': round(vit_fid_rt, 5),
            'rn101_probe_auc_Holdout': round(auc_rn_h, 4),
            'vitb32_probe_auc_Holdout': round(auc_vit_h, 4),
        }
        print(
            f"{name:28s} | {med('fade_384'):5.2f} | {avg('A_b_minus_r'):+6.4f} | {avg('ch_dispersion'):5.4f} | "
            f"{med('dc_mean'):5.3f} | {med('luma_std'):5.3f} | {med('dc_spatial_std'):5.3f} | "
            f"{med('fft_high_ratio'):6.4f} | {med('smooth_hf'):5.2f} | {med('p_real_vs_synth_haze'):5.3f} | "
            f"{w1_h:6.4f} | {w1_rt:6.4f} | {rn_fid_h:7.4f} | {vit_fid_h:8.4f} | {vit_mmd_h:8.5f}"
        )

    for tier in ['mist', 'moderate', 'dense']:
        sub = [s for s in owh_stats if s['regime'] == tier]
        summary['owh_paper_per_tier'][tier] = {
            'count': len(sub),
            'fade_p50': round(float(np.median([s['fade_384'] for s in sub if s['fade_384'] > 0])), 3),
            't_mean_p50': round(float(np.median([s['t_mean'] for s in sub])), 3),
            'dc_mean_p50': round(float(np.median([s['dc_mean'] for s in sub])), 3),
            'luma_std_p50': round(float(np.median([s['luma_std'] for s in sub])), 3),
            'ch_dispersion_mean': round(float(np.mean([s['ch_dispersion'] for s in sub])), 4),
            'smooth_hf_p50': round(float(np.median([s['smooth_hf'] for s in sub])), 3),
        }
    print('\nOWH Paper Per-Tier Breakdown:', json.dumps(summary['owh_paper_per_tier'], indent=2))

    out_json = os.path.join(args.out_dir, 'owh_paper_vs_m4_metrics.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 4. Generate 9-panel distribution comparison chart
    fig, axes = plt.subplots(3, 3, figsize=(16.8, 12.6), dpi=160)
    styles = [
        ('Real_Holdout (716)', hold_rows, '#0d3b66', 2.8, '-'),
        ('OWH_RealTest (500)', rt_rows, '#2ca02c', 2.2, '--'),
        ('Old_OWH_Mixed (1200)', old_owh_rows, '#d62728', 1.7, ':'),
        ('OWH_Paper_ASM on DAv2-L (1000)', owh_stats, '#ff7f0e', 2.4, '-.'),
        ('Ours M4_phys_v2 on DAv2-L (1000)', m4_stats, '#1f77b4', 2.8, '-'),
    ]

    def plot_d(ax, col, xlabel, xlim):
        bins = np.linspace(xlim[0], xlim[1], 32)
        for lbl, rs, colr, lw, ls in styles:
            vals = np.array([float(r[col]) for r in rs if xlim[0] <= float(r[col]) <= xlim[1]])
            if len(vals) > 5:
                h_d, edges = np.histogram(vals, bins=bins, density=True)
                ax.plot(0.5 * (edges[:-1] + edges[1:]), h_d, label=lbl, color=colr, lw=lw, ls=ls)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel('Density', fontsize=8.5)
        ax.grid(alpha=0.25)

    plot_d(axes[0, 0], 'fade_384', 'FADE_384 Fog Density', (0.0, 8.5))
    axes[0, 0].set_title('(a) Perceptual Fog Density (FADE_384)')
    plot_d(axes[0, 1], 'A_b_minus_r', 'Airlight Blue-Red Shift (A_B - A_R)', (-0.05, 0.12))
    axes[0, 1].set_title('(b) Airlight Spectral Shift (A_B - A_R)')
    plot_d(axes[0, 2], 'ch_dispersion', 'Inter-Channel Dispersion mean(max-min RGB)', (0.0, 0.15))
    axes[0, 2].set_title('(c) Spectral Channel Dispersion')
    plot_d(axes[1, 0], 'dc_mean', 'Dark Channel Mean', (0.10, 0.92))
    axes[1, 0].set_title('(d) Dark Channel Distribution')
    plot_d(axes[1, 1], 'luma_std', 'Luminance Contrast Std', (0.0, 0.30))
    axes[1, 1].set_title('(e) Global Contrast Attenuation')
    plot_d(axes[1, 2], 'dc_spatial_std', 'Spatial Haze Non-Uniformity (8x6 DC Std)', (0.0, 0.25))
    axes[1, 2].set_title('(f) Spatial Haze Non-Uniformity')
    plot_d(axes[2, 0], 'fft_high_ratio', 'Radial FFT High-Freq Energy Ratio', (0.0, 0.10))
    axes[2, 0].set_title('(g) Forward-Scattering High-Freq Attenuation')
    plot_d(axes[2, 1], 'smooth_hf', 'Smooth-Region HF Energy (Camera ISP Floor)', (0.0, 4.5))
    axes[2, 1].set_title('(h) Smooth-Region HF / Noise Calibration')
    plot_d(axes[2, 2], 'p_real_vs_synth_haze', 'CLIP-RN101 Zero-Shot P(Real Fog vs Synthetic)', (0.30, 0.72))
    axes[2, 2].set_title('(i) CLIP Zero-Shot Naturalness Score')

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, 0.996))
    plt.tight_layout(rect=[0, 0, 1, 0.958])
    out_fig = os.path.join(args.out_dir, 'figures/04_owh_paper_asm_vs_m4_comparison.png')
    fig.savefig(out_fig)
    plt.close(fig)

    # 5. Generate 8-scene x 6-column side-by-side visual audit sheet
    # Columns: Clean GT | DAv2-Large Linear Depth | OWH Paper Mist | OWH Paper Moderate | OWH Paper Dense | Ours M4_phys_v2
    wanted_sources = [
        'lars_v1', 'mvtd_keyframes', 'owh_mixed_clear', 'seaships7000',
        'wutdet_partA', 'wsodd', 'shore_livecams', 'waterscenes_mini',
    ]
    picked_indices = []
    for ws in wanted_sources:
        # Prefer moderate/dense M4 samples so haze comparison is visually informative
        cands = [i for i, r in enumerate(proto_rows) if r['source'] == ws and r.get('regime') in ('moderate_seafog', 'dense_seafog')]
        if not cands:
            cands = [i for i, r in enumerate(proto_rows) if r['source'] == ws]
        if cands:
            picked_indices.append(cands[len(cands) // 3])

    synth = MaritimeHazeSynthesizer(priors_json_path=os.path.join(args.out_dir, 'real_haze_priors.json'))
    tw, th = 310, 190
    pad = 6
    hdr_h = 40
    cols = [
        'Clean GT (Tier-A)',
        'DAv2-Large Depth (1-u)',
        'OWH Paper ASM: Mist',
        'OWH Paper ASM: Moderate',
        'OWH Paper ASM: Dense',
        'Ours: M4_maritime_phys_v2',
    ]
    W = len(cols) * tw + (len(cols) + 1) * pad
    H = hdr_h + len(picked_indices) * (th + 30 + pad) + pad
    sheet = np.full((H, W, 3), 255, dtype=np.uint8)
    for c_i, title in enumerate(cols):
        color = (20, 90, 180) if c_i == 5 else (20, 20, 20)
        cv2.putText(sheet, title, (pad + c_i * (tw + pad) + 4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)

    for r_i, idx in enumerate(picked_indices):
        r = proto_rows[idx]
        src = r['source']
        gt_p = r['gt_path']
        lq_p = r['lq_path']
        disp_p = r['depth_path']

        rgb = cv2.cvtColor(cv2.imread(gt_p), cv2.COLOR_BGR2RGB)
        d16 = cv2.imread(disp_p, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
        d_lin = np.clip(1.0 - clean_depth_osd_glitches(d16), 0.0, 1.0)
        depth_vis = cv2.applyColorMap(np.clip(d_lin * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

        # Render exact OWH Mist / Moderate / Dense on this same scene
        owh_mist, pm = synth.synthesize(rgb, d16, method='M0b_owh_paper_asm', seed=50000 + idx, regime='mist')
        owh_mod, pmd = synth.synthesize(rgb, d16, method='M0b_owh_paper_asm', seed=51000 + idx, regime='moderate')
        owh_den, pdn = synth.synthesize(rgb, d16, method='M0b_owh_paper_asm', seed=52000 + idx, regime='dense')
        st_m = compute_optical_metrics(owh_mist)
        st_md = compute_optical_metrics(owh_mod)
        st_dn = compute_optical_metrics(owh_den)

        m4_bgr = cv2.imread(lq_p)
        st_m4 = m4_stats[idx]

        y0 = hdr_h + pad + r_i * (th + 30 + pad)
        cv2.putText(sheet, f"{src}/{os.path.basename(gt_p)[:42]}", (pad + 4, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (25, 65, 145), 1, cv2.LINE_AA)
        cells = [
            (cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 'Clean Maritime Input'),
            (depth_vis, 'DAv2-Large Normalized Depth'),
            (cv2.cvtColor(owh_mist, cv2.COLOR_RGB2BGR), f"F={st_m['fade_384']:.2f} b={pm['beta']:.3f} A={pm['A_rgb'][0]:.1f} SmHF={st_m['smooth_hf']:.2f}"),
            (cv2.cvtColor(owh_mod, cv2.COLOR_RGB2BGR), f"F={st_md['fade_384']:.2f} b={pmd['beta']:.3f} A={pmd['A_rgb'][0]:.1f} SmHF={st_md['smooth_hf']:.2f}"),
            (cv2.cvtColor(owh_den, cv2.COLOR_RGB2BGR), f"F={st_dn['fade_384']:.2f} b={pdn['beta']:.3f} A={pdn['A_rgb'][0]:.1f} SmHF={st_dn['smooth_hf']:.2f}"),
            (m4_bgr, f"F={st_m4['fade_384']:.2f} BR={st_m4['A_b_minus_r']:+.3f} SmHF={st_m4['smooth_hf']:.2f} [{r.get('regime','')[:6]}]"),
        ]
        for c_i, (bgr_c, sub_txt) in enumerate(cells):
            x0 = pad + c_i * (tw + pad)
            rz = cv2.resize(bgr_c, (tw, th), interpolation=cv2.INTER_AREA)
            sheet[y0 + 16:y0 + 16 + th, x0:x0 + tw] = rz
            txt_col = (15, 75, 165) if c_i == 5 else (40, 40, 40)
            cv2.putText(sheet, sub_txt[:46], (x0 + 2, y0 + 16 + th + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, txt_col, 1, cv2.LINE_AA)

    out_vis = os.path.join(args.out_dir, 'visual_audits/08_owh_paper_asm_vs_m4_phys_v2.jpg')
    cv2.imwrite(out_vis, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f'[compare_owh] ALL DONE in {time.time()-t0:.1f}s -> {out_json}, {out_fig}, {out_vis}', flush=True)


if __name__ == '__main__':
    main()
