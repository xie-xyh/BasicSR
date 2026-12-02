#!/usr/bin/env python3
"""Controlled 6-Method Maritime Haze Synthesis Ablation & Dual-Backbone Multi-Modal Realism Benchmark.

Evaluates on the EXACT same 200 stratified clean-camera Tier-A maritime images:
  - M0_naive_asm           : Uniform gray ASM baseline (old OWH paradigm)
  - M1_ridcp_std           : Standard RIDCP (CVPR 2023) phenomenological synthesis
  - M2_maritime_phys       : Stage-2 v1 prototype (small-eps perspective depth + white noise)
  - M3_maritime_phys_ridcp : Stage-2 v1 + gentle tone coupling
  - M4_maritime_phys_v2    : Upgraded v2 pure-physics maritime synthesizer (hybrid depth +
                             marine boundary-layer advection + Real_Fit airlight manifold +
                             spectral dispersion + 2-scale forward-scattering MTF + calibrated ISP)
  - M5_maritime_phys_v2_ridcp : M4 + gentle regime-coupled overcast diffuse tone

Evaluates alignment against locked Real_Holdout (716) & read-only OWH_RealTest (500) via:
  1. 1D Wasserstein-1 distances across 9 optical/spectral/vertical/frequency metrics
  2. Dual-backbone CLIP-RN101 & CLIP-ViT-B/32 Fréchet Distance (FID) & Multi-Scale RBF-MMD
  3. 5-fold Cross-Validated Linear-Probe Domain Separability AUC in CLIP space (lower = more realistic)
  4. CLIP Zero-Shot P(Hazy) and P(Real Natural Fog vs Synthetic)
  5. Side-by-side visual ablation sheets & Real-vs-Synth Turing grid
"""
import argparse
import csv
import json
import os
import random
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
from PIL import Image
from scipy.stats import wasserstein_distance
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

sys.path.insert(0, '/home/xieyuhang/Learn/BasicSR')
sys.path.insert(0, '/home/xieyuhang/Learn/BasicSR/research/data_maritime_haze_synthesis/tools')

from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer, disparity_to_maritime_hybrid_depth
from analyze_real_haze_priors import (
    CLIP_MEAN,
    CLIP_PROMPTS,
    CLIP_STD,
    IMG_EXTS,
    WEB_WATERMARK_SOURCES,
    compute_frechet_distance,
    compute_rbf_mmd,
    compute_optical_metrics,
)


def sample_stratified_clean_tierA(pool_root: str, n_total: int = 200, seed: int = 123):
    tA = os.path.join(pool_root, 'curated_clear/tierA_overcast_neutral')
    by_s = {}
    for src in sorted(os.listdir(tA)):
        if src in WEB_WATERMARK_SOURCES or src == 'multiaqua_sample':
            continue
        sd = os.path.join(tA, src)
        if os.path.isdir(sd):
            ps = [os.path.join(sd, fn) for fn in sorted(os.listdir(sd)) if os.path.splitext(fn)[1].lower() in IMG_EXTS]
            if ps:
                by_s[src] = ps
    rng = random.Random(seed)
    for s in by_s:
        rng.shuffle(by_s[s])
    chosen = []
    keys = sorted(by_s.keys())
    idx = 0
    while len(chosen) < n_total and any(by_s.values()):
        s = keys[idx % len(keys)]
        if by_s[s]:
            chosen.append((s, by_s[s].pop()))
        idx += 1
    return chosen


@torch.no_grad()
def predict_disparity_01(model, processor, rgb_u8: np.ndarray, device) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    pil = Image.fromarray(rgb_u8)
    inputs = processor(images=pil, return_tensors='pt').to(device)
    pred = model(**inputs).predicted_depth
    pred = F.interpolate(pred.unsqueeze(1), size=(h, w), mode='bicubic', align_corners=False).squeeze().float()
    arr = pred.cpu().numpy()
    p1, p99 = np.percentile(arr, [1.0, 99.0])
    return np.clip((arr - p1) / (p99 - p1 + 1e-6), 0.0, 1.0).astype(np.float32)


def compute_domain_probe_auc(embs_synth: np.ndarray, embs_real: np.ndarray, seed: int = 42, n_folds: int = 5) -> float:
    """Balanced 5-fold cross-validated ridge linear-probe ROC-AUC distinguishing Synth vs Real.

    Lower AUC (closer to 0.50, or close to Real_Fit-vs-Real_Holdout lower bound) indicates
    higher perceptual/semantic indistinguishability in CLIP feature space.
    Uses closed-form regularized ridge classifier so it is fast, deterministic, and dependency-light.
    """
    rng = np.random.default_rng(seed)
    n = min(len(embs_synth), len(embs_real), 400)
    idx_s = rng.choice(len(embs_synth), size=n, replace=False)
    idx_r = rng.choice(len(embs_real), size=n, replace=False)
    xs = embs_synth[idx_s].astype(np.float64)
    xr = embs_real[idx_r].astype(np.float64)
    X = np.concatenate([xs, xr], axis=0)
    y = np.concatenate([np.zeros(n), np.ones(n)], axis=0)

    perm = rng.permutation(2 * n)
    X = X[perm]
    y = y[perm]
    scores = np.zeros(2 * n, dtype=np.float64)
    fold_sizes = np.full(n_folds, (2 * n) // n_folds, dtype=int)
    fold_sizes[: (2 * n) % n_folds] += 1
    cur = 0
    reg = 2.0  # L2 ridge regularization matching CLIP unit-norm geometry
    for fs in fold_sizes:
        val_idx = np.arange(cur, cur + fs)
        tr_mask = np.ones(2 * n, dtype=bool)
        tr_mask[val_idx] = False
        X_tr, y_tr = X[tr_mask], y[tr_mask] * 2.0 - 1.0
        X_va = X[val_idx]
        mu = X_tr.mean(axis=0, keepdims=True)
        Xc = X_tr - mu
        # Dual or primal ridge solve
        d = Xc.shape[1]
        A = Xc.T @ Xc + reg * np.eye(d)
        w = np.linalg.solve(A, Xc.T @ y_tr)
        b = y_tr.mean()
        scores[val_idx] = (X_va - mu) @ w + b
        cur += fs

    # Exact ROC-AUC via Mann-Whitney U / rank sum
    pos = scores[y == 1]
    neg = scores[y == 0]
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    u = ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg) + 1e-12))


@torch.no_grad()
def encode_clip_batch(clip_model, imgs_224: list, device, cmean, cstd, prompt_vecs=None):
    embs_list = []
    axis_scores = defaultdict(list)
    for b0 in range(0, len(imgs_224), 64):
        arr = np.stack(imgs_224[b0:b0 + 64], axis=0)
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
        t = (t - cmean) / cstd
        feat = F.normalize(clip_model.encode_image(t).float(), dim=-1)
        if prompt_vecs is not None:
            for axis, (pf, nf) in prompt_vecs.items():
                sp = (feat @ pf.t()).squeeze(1) * 15.0
                sn = (feat @ nf.t()).squeeze(1) * 15.0
                axis_scores[axis].append(torch.softmax(torch.stack([sp, sn], dim=1), dim=1)[:, 0].cpu().numpy())
        embs_list.append(feat.cpu().numpy().astype(np.float32))
    embs = np.concatenate(embs_list, axis=0)
    if prompt_vecs is not None:
        axis_scores = {k: np.concatenate(v, axis=0) for k, v in axis_scores.items()}
    return embs, axis_scores


def load_or_build_vitb32_refs(out_dir: str, ref_rows: dict, clip_root: str, device):
    cache_p = os.path.join(out_dir, 'real_ref_clip_vitb32.npz')
    if os.path.isfile(cache_p):
        z = np.load(cache_p)
        return {k: z[k].astype(np.float32) for k in z.files}

    print('[ablate] Building cached CLIP-ViT-B/32 reference embeddings (one-time)...', flush=True)
    vit_model, _ = clip.load('ViT-B/32', device=device, download_root=clip_root)
    vit_model.eval().float()
    cmean = CLIP_MEAN.to(device)
    cstd = CLIP_STD.to(device)
    refs = {}
    targets = {
        'Real_Fit': ref_rows['Real_Fit'],
        'Real_Holdout': ref_rows['Real_Holdout'],
        'OWH_RealTest': ref_rows['OWH_RealTest'],
        'Old_OWH_Mixed': ref_rows['Old_OWH_Dense'] + ref_rows['Old_OWH_Moderate'] + ref_rows['Old_OWH_Mist'],
    }
    for cname, rows in targets.items():
        imgs = []
        for r in rows:
            bgr = cv2.imread(r['path'])
            if bgr is not None:
                imgs.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA))
        embs, _ = encode_clip_batch(vit_model, imgs, device, cmean, cstd, None)
        refs[cname] = embs
    np.savez_compressed(cache_p, **{k: v.astype(np.float16) for k, v in refs.items()})
    del vit_model
    torch.cuda.empty_cache()
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool')
    ap.add_argument('--depth-model', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/depth_anything_v2/Depth-Anything-V2-Large-hf')
    ap.add_argument('--clip-root', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/clip')
    ap.add_argument('--out-dir', default='/home/xieyuhang/Learn/BasicSR/research/data_maritime_haze_synthesis')
    ap.add_argument('--n-imgs', type=int, default=200)
    args = ap.parse_args()

    t0 = time.time()
    # Create CPU worker pool BEFORE initializing CUDA context to avoid fork-after-CUDA deadlock
    cpu_pool = ProcessPoolExecutor(max_workers=8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    priors_path = os.path.join(args.out_dir, 'real_haze_priors.json')
    synth = MaritimeHazeSynthesizer(priors_json_path=priors_path)

    # Load Stage-1 reference metrics & RN101 embeddings
    ref_npz = np.load(os.path.join(args.out_dir, 'real_ref_clip_rn101.npz'))
    rn_refs = {
        'Real_Fit': ref_npz['Real_Fit'].astype(np.float32),
        'Real_Holdout': ref_npz['Real_Holdout'].astype(np.float32),
        'OWH_RealTest': ref_npz['OWH_RealTest'].astype(np.float32),
        'Old_OWH_Mixed': np.concatenate([
            ref_npz['Old_OWH_Dense'].astype(np.float32),
            ref_npz['Old_OWH_Moderate'].astype(np.float32),
            ref_npz['Old_OWH_Mist'].astype(np.float32),
        ], axis=0),
    }

    ref_rows = defaultdict(list)
    with open(os.path.join(args.out_dir, 'domain_stats_raw.csv'), 'r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            ref_rows[r['cohort']].append(r)

    vit_refs = load_or_build_vitb32_refs(args.out_dir, ref_rows, args.clip_root, device)

    # 1. Run Depth-Anything-V2-Large on the 200 stratified clean Tier-A scenes
    chosen = sample_stratified_clean_tierA(args.pool_root, n_total=args.n_imgs, seed=123)
    print(f'[ablate] Running Depth-Anything-V2-Large on {len(chosen)} stratified Tier-A scenes...', flush=True)
    proc = AutoImageProcessor.from_pretrained(args.depth_model)
    dmodel = AutoModelForDepthEstimation.from_pretrained(args.depth_model).to(device).eval()

    scenes = []
    for src, p in chosen:
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        disp = predict_disparity_01(dmodel, proc, rgb, device)
        scenes.append((src, p, rgb, disp))
    del dmodel, proc
    torch.cuda.empty_cache()
    print(f'[ablate] Computed {len(scenes)} depth maps in {time.time()-t0:.1f}s', flush=True)

    # 2. Load BOTH CLIP-RN101 and CLIP-ViT-B/32 for dual-backbone evaluation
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

    methods = [
        'M0_naive_asm',
        'M1_ridcp_std',
        'M2_maritime_phys',
        'M3_maritime_phys_ridcp',
        'M4_maritime_phys_v2',
        'M5_maritime_phys_v2_ridcp',
    ]
    method_stats = {m: [] for m in methods}
    method_rn_embs = {}
    method_vit_embs = {}
    vis_samples = defaultdict(dict)
    turing_synth_pool = []

    wanted_srcs = ['lars_v1', 'mvtd_keyframes', 'wutdet_partA', 'wsodd', 'waterscenes_mini', 'seaships7000', 'shore_livecams', 'owh_mixed_clear']
    vis_indices = []
    seen_s = set()
    for i, (src, p, rgb, disp) in enumerate(scenes):
        if src in wanted_srcs and src not in seen_s:
            vis_indices.append(i)
            seen_s.add(src)

    for m in methods:
        t_m = time.time()
        batch_imgs = []
        synth_rgbs = []
        meta_list = []
        for i, (src, p, rgb, disp) in enumerate(scenes):
            hazy_rgb, params = synth.synthesize(rgb, disp, method=m, seed=10000 + i)
            synth_rgbs.append(hazy_rgb)
            meta_list.append((i, src, p, params))
            batch_imgs.append(cv2.resize(hazy_rgb, (224, 224), interpolation=cv2.INTER_AREA))

        batch_sts = list(cpu_pool.map(compute_optical_metrics, synth_rgbs))

        for (i, src, p, params), hazy_rgb, st in zip(meta_list, synth_rgbs, batch_sts):
            st['source'] = src
            st['path'] = p
            st['method'] = m
            st['regime'] = params.get('regime', '')
            if i in vis_indices:
                vis_samples[i][m] = (hazy_rgb, params, st['fade_384'])
            if m == 'M4_maritime_phys_v2' and src != 'ots_sea_clean' and params.get('regime') in ('moderate_seafog', 'dense_seafog', 'light_mist') and len(turing_synth_pool) < 50:
                turing_synth_pool.append((f"{src}/{os.path.basename(p)[:22]}", hazy_rgb, st['fade_384'], params['regime']))

        rn_embs, rn_scores = encode_clip_batch(rn_model, batch_imgs, device, cmean, cstd, prompt_vecs_rn)
        vit_embs, _ = encode_clip_batch(vit_model, batch_imgs, device, cmean, cstd, None)
        for loc, st in enumerate(batch_sts):
            st['p_hazy_zs'] = round(float(rn_scores['hazy_zs'][loc]), 4)
            st['p_real_vs_synth_haze'] = round(float(rn_scores['real_vs_synth_haze'][loc]), 4)
            st['p_overcast_vs_sunny'] = round(float(rn_scores['overcast_vs_sunny'][loc]), 4)
            method_stats[m].append(st)
        method_rn_embs[m] = rn_embs
        method_vit_embs[m] = vit_embs
        print(f'[ablate] Evaluated {m:26s} ({len(scenes)} imgs) in {time.time()-t_m:.1f}s', flush=True)

    cpu_pool.shutdown(wait=True)
    # 3. Quantitative Multi-Modal Alignment Table (9 Optical W1 + Dual-Backbone CLIP FID/MMD/AUC)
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

    old_owh_rows = ref_rows['Old_OWH_Dense'] + ref_rows['Old_OWH_Moderate'] + ref_rows['Old_OWH_Mist']
    eval_entries = [
        ('Real_Fit (upper)', ref_rows['Real_Fit'], rn_refs['Real_Fit'], vit_refs['Real_Fit']),
        ('OWH_RealTest (ref)', ref_rows['OWH_RealTest'], rn_refs['OWH_RealTest'], vit_refs['OWH_RealTest']),
        ('Old_OWH_Mixed', old_owh_rows, rn_refs['Old_OWH_Mixed'], vit_refs['Old_OWH_Mixed']),
    ] + [(m, method_stats[m], method_rn_embs[m], method_vit_embs[m]) for m in methods]

    hold_rows = ref_rows['Real_Holdout']
    rt_rows = ref_rows['OWH_RealTest']
    ablation_summary = {}

    print('\n=== DUAL-BACKBONE MULTI-MODAL REALISM ALIGNMENT BENCHMARK (Target = Locked Real_Holdout 716 & OWH_RealTest 500) ===')
    hdr = (
        f"{'Method':26s} | {'FADE':>5s} | {'A_BR':>6s} | {'ChDis':>5s} | {'DC':>5s} | {'LStd':>5s} | "
        f"{'SpStd':>5s} | {'FFTH':>6s} | {'SmHF':>5s} | {'pHz':>5s} | {'W1_H↓':>6s} | {'W1_RT↓':>6s} | "
        f"{'RN_FID↓':>7s} | {'RN_MMD↓':>7s} | {'ViT_FID↓':>8s} | {'AUC_H↓':>6s}"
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

        ablation_summary[name] = {
            'n': len(rs),
            'fade_p50': round(med('fade_384'), 4),
            'fade_p10': round(float(np.percentile([float(r['fade_384']) for r in rs if float(r['fade_384']) > 0], 10)), 4),
            'fade_p90': round(float(np.percentile([float(r['fade_384']) for r in rs if float(r['fade_384']) > 0], 90)), 4),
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
        print(f"{name:26s} | {med('fade_384'):5.2f} | {avg('A_b_minus_r'):+6.4f} | {avg('ch_dispersion'):5.4f} | "
              f"{med('dc_mean'):5.3f} | {med('luma_std'):5.3f} | {med('dc_spatial_std'):5.3f} | "
              f"{med('fft_high_ratio'):6.4f} | {med('smooth_hf'):5.2f} | {med('p_hazy_zs'):5.3f} | "
              f"{w1_h:6.4f} | {w1_rt:6.4f} | {rn_fid_h:7.4f} | {rn_mmd_h:7.5f} | {vit_fid_h:8.4f} | {auc_rn_h:6.4f}")

    with open(os.path.join(args.out_dir, 'ablation_alignment_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(ablation_summary, f, indent=2, ensure_ascii=False)

    # 4. Generate 9-panel comprehensive distribution alignment figure
    fig, axes = plt.subplots(3, 3, figsize=(17.0, 12.8), dpi=160)
    styles = [
        ('Real_Holdout', hold_rows, '#0d3b66', 2.7, '-'),
        ('OWH_RealTest', rt_rows, '#2ca02c', 2.2, '--'),
        ('Old_OWH_Mixed', old_owh_rows, '#d62728', 1.7, ':'),
        ('M0_naive_asm', method_stats['M0_naive_asm'], '#7f7f7f', 1.6, '-.'),
        ('M1_ridcp_std', method_stats['M1_ridcp_std'], '#ff7f0e', 1.8, '--'),
        ('M2_maritime_v1', method_stats['M2_maritime_phys'], '#8c564b', 1.7, ':'),
        ('M4_maritime_v2 (Ours)', method_stats['M4_maritime_phys_v2'], '#1f77b4', 2.8, '-'),
        ('M5_v2+RIDCP', method_stats['M5_maritime_phys_v2_ridcp'], '#9467bd', 2.1, '-.'),
    ]

    def plot_d(ax, col, xlabel, xlim):
        bins = np.linspace(xlim[0], xlim[1], 30)
        for lbl, rs, colr, lw, ls in styles:
            vals = np.array([float(r[col]) for r in rs if xlim[0] <= float(r[col]) <= xlim[1]])
            if len(vals) > 5:
                h_d, edges = np.histogram(vals, bins=bins, density=True)
                ax.plot(0.5 * (edges[:-1] + edges[1:]), h_d, label=lbl, color=colr, lw=lw, ls=ls)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel('Density', fontsize=8.5)
        ax.grid(alpha=0.25)

    plot_d(axes[0, 0], 'fade_384', 'FADE_384 Fog Density', (0.0, 7.5))
    axes[0, 0].set_title('(a) Perceptual Fog Density (FADE_384)')
    plot_d(axes[0, 1], 'A_b_minus_r', 'Airlight Blue-Red Shift (A_B - A_R)', (-0.05, 0.12))
    axes[0, 1].set_title('(b) Airlight Spectral Shift (A_B - A_R)')
    plot_d(axes[0, 2], 'ch_dispersion', 'Inter-Channel Dispersion mean(max-min RGB)', (0.0, 0.15))
    axes[0, 2].set_title('(c) Spectral Channel Dispersion')
    plot_d(axes[1, 0], 'dc_mean', 'Dark Channel Mean', (0.1, 0.88))
    axes[1, 0].set_title('(d) Dark Channel Distribution')
    plot_d(axes[1, 1], 'luma_std', 'Luminance Contrast Std', (0.0, 0.30))
    axes[1, 1].set_title('(e) Global Contrast Attenuation')
    plot_d(axes[1, 2], 'dc_spatial_std', 'Spatial Haze Non-Uniformity (8x6 DC Std)', (0.0, 0.25))
    axes[1, 2].set_title('(f) Spatial Haze Non-Uniformity')
    plot_d(axes[2, 0], 'fft_high_ratio', 'Radial FFT High-Freq Energy Ratio', (0.0, 0.10))
    axes[2, 0].set_title('(g) Forward-Scattering High-Freq Attenuation')
    plot_d(axes[2, 1], 'smooth_hf', 'Smooth-Region HF Energy (Camera ISP Floor)', (0.0, 4.5))
    axes[2, 1].set_title('(h) Smooth-Region HF / Noise Calibration')
    plot_d(axes[2, 2], 'p_hazy_zs', 'CLIP-RN101 Zero-Shot P(Maritime Hazy)', (0.25, 0.85))
    axes[2, 2].set_title('(i) CLIP Zero-Shot Maritime Haze Score')

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=8, fontsize=8.0, frameon=True, bbox_to_anchor=(0.5, 0.996))
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_fig = os.path.join(args.out_dir, 'figures/02_synthesis_ablation_distributions.png')
    fig.savefig(out_fig)
    plt.close(fig)

    # 5. Side-by-side ablation visual sheet (8 scenes x 7 columns)
    tw, th = 290, 178
    pad = 5
    hdr_h = 36
    show_methods = ['M0_naive_asm', 'M1_ridcp_std', 'M2_maritime_phys', 'M4_maritime_phys_v2', 'M5_maritime_phys_v2_ridcp']
    cols = ['Clean Tier-A', 'DAv2 Hybrid Depth', 'M0: Naive ASM', 'M1: RIDCP Std', 'M2: Maritime v1', 'M4: Maritime v2 (Ours)', 'M5: v2 + RIDCP']
    W = len(cols) * tw + (len(cols) + 1) * pad
    H = hdr_h + len(vis_indices) * (th + 28 + pad) + pad
    sheet = np.full((H, W, 3), 255, dtype=np.uint8)
    for c_i, title in enumerate(cols):
        cv2.putText(sheet, title, (pad + c_i * (tw + pad) + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (15, 15, 15), 2, cv2.LINE_AA)

    for r_i, s_idx in enumerate(vis_indices):
        src, p, rgb, disp = scenes[s_idx]
        y0 = hdr_h + pad + r_i * (th + 28 + pad)
        cv2.putText(sheet, f'{src}/{os.path.basename(p)[:34]}', (pad + 4, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20, 60, 140), 1, cv2.LINE_AA)
        d_hyb = disparity_to_maritime_hybrid_depth(disp)
        depth_vis = cv2.applyColorMap(np.clip(d_hyb * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cells = [
            (cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 'Clean Input'),
            (depth_vis, 'DAv2 Hybrid Depth'),
        ]
        for m in show_methods:
            hz_rgb, prm, fd = vis_samples[s_idx][m]
            ar = prm['A_rgb']
            sub = f"F={fd:.2f} b={prm.get('beta0', prm.get('beta', 0)):.2f} A=({ar[0]:.2f},{ar[2]:.2f}) [{prm.get('regime','')[:7]}]"
            cells.append((cv2.cvtColor(hz_rgb, cv2.COLOR_RGB2BGR), sub))
        for c_i, (bgr_c, sub_txt) in enumerate(cells):
            x0 = pad + c_i * (tw + pad)
            rz = cv2.resize(bgr_c, (tw, th), interpolation=cv2.INTER_AREA)
            sheet[y0 + 15:y0 + 15 + th, x0:x0 + tw] = rz
            cv2.putText(sheet, sub_txt[:42], (x0 + 2, y0 + 15 + th + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (40, 40, 40), 1, cv2.LINE_AA)

    out_ab = os.path.join(args.out_dir, 'visual_audits/02_ablation_side_by_side.jpg')
    cv2.imwrite(out_ab, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # 6. Real vs v2 Synth Turing Grid (Top 2 rows = 10 Real_Holdout, Bottom 2 rows = 10 M4_maritime_phys_v2)
    rng_t = random.Random(77)
    real_cands = list(hold_rows)
    rng_t.shuffle(real_cands)
    real_picks = []
    for r in real_cands:
        im = cv2.imread(r['path'])
        if im is not None:
            real_picks.append((f"REAL: {os.path.basename(os.path.dirname(r['path']))[:16]}/{os.path.basename(r['path'])[:14]}", im, float(r['fade_384'])))
        if len(real_picks) >= 10:
            break
    rng_t.shuffle(turing_synth_pool)
    synth_picks = [(f"V2[{reg[:6]}]: {lbl[:20]}", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), fd) for lbl, im, fd, reg in turing_synth_pool[:10]]

    tw2, th2 = 340, 210
    pad2 = 6
    W2 = 5 * tw2 + 6 * pad2
    H2 = 46 + 4 * (th2 + 22 + pad2) + 34 + pad2
    tgrid = np.full((H2, W2, 3), 255, dtype=np.uint8)
    cv2.putText(tgrid, 'TOP 2 ROWS: Genuine Real Maritime Haze (Locked Real_Holdout)  |  BOTTOM 2 ROWS: Our M4_maritime_phys_v2 Synthesized',
                (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (15, 15, 15), 2, cv2.LINE_AA)
    all_t = real_picks + synth_picks
    for idx_t, (lbl, bgr_i, fd) in enumerate(all_t):
        r_i, c_i = divmod(idx_t, 5)
        extra_gap = 26 if r_i >= 2 else 0
        if r_i == 2 and c_i == 0:
            y_bar = 46 + 2 * (th2 + 22 + pad2) + 16
            cv2.line(tgrid, (pad2, y_bar - 10), (W2 - pad2, y_bar - 10), (30, 100, 200), 2)
            cv2.putText(tgrid, '--- OUR SYNTHESIZED MARITIME HAZE (M4_maritime_phys_v2 on Tier-A Clear) ---',
                        (14, y_bar + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 80, 180), 2, cv2.LINE_AA)
        y0 = 46 + extra_gap + r_i * (th2 + 22 + pad2)
        x0 = pad2 + c_i * (tw2 + pad2)
        tgrid[y0:y0 + th2, x0:x0 + tw2] = cv2.resize(bgr_i, (tw2, th2), interpolation=cv2.INTER_AREA)
        cv2.putText(tgrid, f"{lbl} (F={fd:.2f})", (x0 + 3, y0 + th2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (30, 30, 30), 1, cv2.LINE_AA)

    out_tur = os.path.join(args.out_dir, 'visual_audits/03_turing_real_vs_synth_grid.jpg')
    cv2.imwrite(out_tur, tgrid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f'[ablate] ALL DONE in {time.time()-t0:.1f}s -> {out_fig}, {out_ab}, {out_tur}', flush=True)


if __name__ == '__main__':
    main()
