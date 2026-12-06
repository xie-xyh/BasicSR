#!/usr/bin/env python3
"""Comprehensive Maritime Depth & M6 Haze Realism Benchmark (MaritimeHazeV2).

Evaluates current baseline (DAv2-Large) against latest outdoor SOTA depth models across:
  Axis A: LaRS GT Semantic-Mask Geometric Benchmark (80 uncropped MaritimeHazeV2/clear/lars_v1 scenes)
          - Sky uniformity (sky_median, sky_p10, sky_std)
          - Sky-water separation (sky_minus_water_med, sky_above_water_p90_frac)
          - Water monotonicity & smoothness (water_vertical_spearman, water_row_std)
          - Ship/obstacle edge sharpness & separation (obstacle_edge_grad, obs_bg_minus_fg)
          - Thin obstacle sky bleed (fraction of obstacle border near sky swallowed to d>0.92)
          - Evaluates BOTH drop-in disparity (linear & M6 hybrid) AND native metric transforms
            (log-metric & Beer-Lambert exp(-z/s)) for metric-capable models.

  Axis B: Multi-Source Frozen M6 Haze Realism Benchmark (200 scenes in val_fast200, 14 sources)
          - Exact frozen seeds/regimes from manifests/synthetic_val_params.jsonl so the ONLY
            variable changed is the input depth map!
          - Also tests native metric optical depth injection (d_exp / d_log) with identical
            M6 airlight/advection/MTF/ISP parameters.
          - Targets:
              1. MHv2_RealHazy (450 ultra-pure verified real sea-fog images in MaritimeHazeV2/real_hazy)
              2. Real_Holdout  (716 locked Stage-1 real maritime haze images)
              3. OWH_RealTest  (500 read-only OWH real-test images)
          - Metrics: 9-metric optical Wasserstein-1, Dual-Backbone CLIP-RN101 & CLIP-ViT-B/32
            FID, Multi-Scale RBF-MMD, 5-fold CV Ridge Linear-Probe AUC (lower = more realistic),
            CLIP Zero-Shot P(Real Natural Fog vs Synth) & P(Hazy), edge-halo alignment.

  Axis C: High-Resolution Side-by-Side Visual Audit Sheets (for direct visual inspection)
          - V01_lars_depth_masks.jpg         : 6 diverse LaRS scenes (Clear + GT mask + depth maps)
          - V02_m6_haze_comparison.jpg       : 6 diverse val_fast200 scenes across fog regimes
          - V03_zoom_masts_edges_halos.jpg   : 3x zoomed crops on masts/cranes/ships/horizons
          - V04_metric_native_vs_disp.jpg    : Drop-in disparity vs true metric exp/log mapping
          - V05_largest_disagreements.jpg    : Top-6 scenes where SOTA differs most from DAv2-Large
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, wasserstein_distance

ROOT = '/home/xieyuhang/Learn/BasicSR'
SYNTH_DIR = f'{ROOT}/research/data_maritime_haze_synthesis'
EVAL_ROOT = f'{ROOT}/research/020_maritime_haze_v2/depth_sota_eval'

sys.path.insert(0, ROOT)
sys.path.insert(0, f'{SYNTH_DIR}/tools')

import clip
from basicsr.data.maritime_haze_synth import (
    MaritimeHazeSynthesizer,
    clean_depth_osd_glitches,
    disparity_to_maritime_hybrid_depth,
)
from analyze_real_haze_priors import (
    CLIP_MEAN,
    CLIP_PROMPTS,
    CLIP_STD,
    compute_frechet_distance,
    compute_optical_metrics,
    compute_rbf_mmd,
)

Z_CAP = 10000.0
LOG_Z_CAP = math.log1p(Z_CAP)


def decode_logz_u16(u16: np.ndarray) -> np.ndarray:
    sky = (u16 >= 65535)
    u = u16.astype(np.float32) / 65534.0
    z = np.expm1(u * LOG_Z_CAP).astype(np.float32)
    z[sky] = np.inf
    return z


def metric_z_to_d_log(z: np.ndarray, sky_mask: np.ndarray = None, s_mode: str = 'median') -> np.ndarray:
    """Convert metric depth z (in meters, inf=sky) to normalized optical depth d in [0, 1]
    using scene-adaptive logarithmic compression log(1 + z/s) / log(1 + z_far/s)."""
    is_sky = (~np.isfinite(z)) | (z >= 3000.0)
    if sky_mask is not None:
        is_sky = is_sky | sky_mask
    valid = z[~is_sky & (z > 0.01)]
    if valid.size < 32:
        return np.ones(z.shape, dtype=np.float32)
    z_p10 = float(np.percentile(valid, 10.0))
    z_p50 = float(np.percentile(valid, 50.0))
    z_p98 = float(np.percentile(valid, 98.0))
    s = max(z_p50 * 0.45, 2.0) if s_mode == 'median' else 25.0
    zc = np.clip(np.nan_to_num(z, nan=z_p98, posinf=z_p98, neginf=0.0), 0.0, max(z_p98 * 1.15, z_p10 + 1.0))
    lo = math.log1p(max(0.0, z_p10 * 0.5) / s)
    hi = math.log1p(max(z_p98 * 1.15, z_p10 + 1.0) / s)
    d = np.clip((np.log1p(zc / s) - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)
    d[is_sky] = 1.0
    return d


def metric_z_to_d_exp(z: np.ndarray, sky_mask: np.ndarray = None, scale_mode: str = 'p75') -> np.ndarray:
    """Convert metric depth z (meters, inf=sky) directly to physical Beer-Lambert saturation
    curve d = 1 - exp(-z / s), clipped to [0, 1], sky = 1.0."""
    is_sky = (~np.isfinite(z)) | (z >= 3000.0)
    if sky_mask is not None:
        is_sky = is_sky | sky_mask
    valid = z[~is_sky & (z > 0.01)]
    if valid.size < 32:
        return np.ones(z.shape, dtype=np.float32)
    if scale_mode == 'fixed120':
        s = 120.0
    elif scale_mode == 'p75':
        s = max(float(np.percentile(valid, 75.0)), 5.0)
    else:
        s = max(float(np.percentile(valid, 50.0)) * 1.4, 5.0)
    zc = np.clip(np.nan_to_num(z, nan=1e6, posinf=1e6, neginf=0.0), 0.0, 1e6)
    d = (1.0 - np.exp(-zc / s)).astype(np.float32)
    d[is_sky] = 1.0
    return np.clip(d, 0.0, 1.0)


def compute_domain_probe_auc(emb_synth: np.ndarray, emb_real: np.ndarray, n_folds: int = 5, reg: float = 1.0, seed: int = 42) -> float:
    """5-fold CV ridge classifier ROC-AUC separating synth (0) vs real (1). Lower = more realistic."""
    rng = np.random.default_rng(seed)
    n = min(len(emb_synth), len(emb_real))
    is_idx = rng.choice(len(emb_synth), size=n, replace=False)
    ir_idx = rng.choice(len(emb_real), size=n, replace=False)
    X = np.concatenate([emb_synth[is_idx], emb_real[ir_idx]], axis=0).astype(np.float64)
    y = np.concatenate([np.zeros(n), np.ones(n)], axis=0)
    perm = rng.permutation(2 * n)
    X, y = X[perm], y[perm]
    scores = np.zeros(2 * n, dtype=np.float64)
    fold_sizes = np.full(n_folds, (2 * n) // n_folds)
    fold_sizes[: (2 * n) % n_folds] += 1
    cur = 0
    for fs in fold_sizes:
        vi = np.arange(cur, cur + fs)
        tm = np.ones(2 * n, dtype=bool)
        tm[vi] = False
        X_tr, y_tr = X[tm], y[tm] * 2.0 - 1.0
        mu = X_tr.mean(axis=0, keepdims=True)
        Xc = X_tr - mu
        A = Xc.T @ Xc + reg * np.eye(Xc.shape[1])
        w = np.linalg.solve(A, Xc.T @ y_tr)
        scores[vi] = (X[vi] - mu) @ w + y_tr.mean()
        cur += fs
    pos = scores[y == 1]
    neg = scores[y == 0]
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    u = ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg) + 1e-12))


@torch.no_grad()
def encode_clip_batch(clip_model, imgs_224, device, cmean, cstd, prompt_vecs=None):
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


def detect_lars_class_ids(entries):
    row_sums = defaultdict(list)
    for e in entries[:25]:
        m = cv2.imread(e['mask_path'], cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        h = m.shape[0]
        ys = np.linspace(0, 1, h)[:, None]
        for cid in (0, 1, 2):
            bw = (m == cid)
            if bw.sum() > 100:
                row_sums[cid].append(float((ys * bw).sum() / bw.sum()))
    means = {k: float(np.mean(v)) for k, v in row_sums.items() if v}
    ordered = sorted(means.items(), key=lambda kv: kv[1])
    sky_id = ordered[0][0]
    water_id = ordered[-1][0]
    obs_id = [k for k in (0, 1, 2) if k not in (sky_id, water_id)][0]
    return {'sky': sky_id, 'water': water_id, 'obstacle': obs_id, 'mean_y': means}


def eval_lars_geometry(d_norm: np.ndarray, mask: np.ndarray, cids: dict, rgb_gray: np.ndarray = None) -> dict:
    sky = (mask == cids['sky'])
    wat = (mask == cids['water'])
    obs = (mask == cids['obstacle'])
    res = {}

    if sky.sum() > 200 and wat.sum() > 200:
        sv = d_norm[sky]
        wv = d_norm[wat]
        res['sky_median'] = float(np.median(sv))
        res['sky_p10'] = float(np.percentile(sv, 10.0))
        res['sky_std'] = float(sv.std())
        res['water_median'] = float(np.median(wv))
        res['sky_minus_water_med'] = float(np.median(sv) - np.median(wv))
        wp90 = float(np.percentile(wv, 90.0))
        res['sky_above_water_p90_frac'] = float((sv > wp90).mean())

    if wat.sum() > 500:
        ys, xs = np.where(wat)
        step = max(1, len(ys) // 4000)
        rho, _ = spearmanr(-ys[::step], d_norm[ys[::step], xs[::step]])
        if np.isfinite(rho):
            res['water_vertical_spearman'] = float(rho)
        # Horizontal water smoothness (lower = fewer glare/reflection/wave depth artifacts)
        h, w = d_norm.shape
        r_stds = []
        for y in range(0, h, max(1, h // 40)):
            wm = wat[y]
            if wm.sum() > w * 0.25:
                r_stds.append(float(d_norm[y, wm].std()))
        if r_stds:
            res['water_row_std'] = float(np.mean(r_stds))

    if obs.sum() > 200 and (wat.sum() > 200 or sky.sum() > 200):
        obs_u8 = obs.astype(np.uint8)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        outer_rim = (cv2.dilate(obs_u8, kern) - obs_u8) > 0
        inner_rim = (obs_u8 - cv2.erode(obs_u8, kern)) > 0
        outer_rim &= (mask != 255)
        if outer_rim.sum() > 50 and inner_rim.sum() > 50:
            gx = cv2.Sobel(d_norm.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(d_norm.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.sqrt(gx * gx + gy * gy)
            rim = outer_rim | inner_rim
            res['obstacle_edge_grad'] = float(gmag[rim].mean())
            res['obs_bg_minus_fg'] = float(np.median(d_norm[outer_rim]) - np.median(d_norm[inner_rim]))
            # Sharpness ratio: edge gradient on tight 3px rim vs spilled halo gradient 4-10px away
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            tight_rim = ((cv2.dilate(obs_u8, k3) - cv2.erode(obs_u8, k3)) > 0) & (mask != 255)
            halo_band = ((cv2.dilate(obs_u8, k15) - cv2.dilate(obs_u8, kern)) > 0) & sky
            if tight_rim.sum() > 30 and halo_band.sum() > 50:
                # Sky halo leakage: fraction of sky 4-8px outside obstacle pulled closer than 0.90
                res['sky_halo_leak'] = float((d_norm[halo_band] < 0.90).mean())
                res['tight_edge_grad'] = float(gmag[tight_rim].mean())

        # Obstacle-sky contact pixels: measure mast/superstructure swallowed by sky (d > 0.95)
        sky_dil = cv2.dilate(sky.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        obs_near_sky = obs & sky_dil
        if obs_near_sky.sum() > 40:
            res['obs_sky_swallow'] = float((d_norm[obs_near_sky] > 0.95).mean())

        # Boundary RGB-Depth edge alignment (precision: do depth jumps align with obstacle mask boundary?)
        if rgb_gray is not None:
            k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask_edge = (cv2.dilate(obs_u8, k5) - cv2.erode(obs_u8, k5)) > 0
            # Edge F1 between top-5% depth gradient and obstacle+horizon boundary
            sky_u8 = sky.astype(np.uint8)
            sky_edge = (cv2.dilate(sky_u8, k5) - cv2.erode(sky_u8, k5)) > 0
            gt_edge = mask_edge | sky_edge
            gx = cv2.Sobel(d_norm.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(d_norm.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.sqrt(gx * gx + gy * gy)
            thr = float(np.percentile(gmag, 95.0))
            if thr > 1e-5:
                pred_edge = gmag >= thr
                tp = float((pred_edge & gt_edge).sum())
                prec = tp / (float(pred_edge.sum()) + 1e-6)
                rec = tp / (float(gt_edge.sum()) + 1e-6)
                res['boundary_f1_p95'] = 2 * prec * rec / (prec + rec + 1e-6)

    return res


def load_model_maps(model_name: str, rel: str, h: int, w: int):
    stem_rel = os.path.splitext(rel)[0]
    if model_name == 'dav2_large':
        dp = f'{ROOT}/datasets/MaritimeHazeV2/depth/{stem_rel}.png'
        u16 = cv2.imread(dp, cv2.IMREAD_UNCHANGED)
        disp = u16.astype(np.float32) / 65535.0
        if disp.shape[:2] != (h, w):
            disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_LINEAR)
        return disp, None, None

    base = f'{EVAL_ROOT}/depth_maps/{model_name}'
    dp = f'{base}/disp_u16/{stem_rel}.png'
    zp = f'{base}/logz_u16/{stem_rel}.png'
    sp = f'{base}/sky_u8/{stem_rel}.png'
    u16 = cv2.imread(dp, cv2.IMREAD_UNCHANGED)
    if u16 is None:
        return None, None, None
    disp = u16.astype(np.float32) / 65535.0
    if disp.shape[:2] != (h, w):
        disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_LINEAR)
    z = None
    if os.path.isfile(zp):
        zu16 = cv2.imread(zp, cv2.IMREAD_UNCHANGED)
        if zu16 is not None:
            z = decode_logz_u16(zu16)
            if z.shape[:2] != (h, w):
                z = cv2.resize(z, (w, h), interpolation=cv2.INTER_NEAREST)
    sky = None
    if os.path.isfile(sp):
        su8 = cv2.imread(sp, cv2.IMREAD_UNCHANGED)
        if su8 is not None:
            sky = su8 >= 128
            if sky.shape[:2] != (h, w):
                sky = cv2.resize(su8, (w, h), interpolation=cv2.INTER_NEAREST) >= 128
    return disp, z, sky


def colorize_d(d_norm: np.ndarray) -> np.ndarray:
    u8 = np.clip(np.round(d_norm * 255.0), 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def colorize_mask(mask: np.ndarray, cids: dict) -> np.ndarray:
    vis = np.zeros((*mask.shape[:2], 3), dtype=np.uint8)
    vis[mask == cids['sky']] = (120, 190, 240)
    vis[mask == cids['water']] = (30, 80, 150)
    vis[mask == cids['obstacle']] = (70, 220, 90)
    vis[mask == 255] = (120, 120, 120)
    return vis


def fit_tile(rgb: np.ndarray, tw: int, th: int, label: str = '', sublabel: str = '') -> np.ndarray:
    out = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA if rgb.shape[1] > tw else cv2.INTER_CUBIC)
    if label:
        cv2.rectangle(out, (0, 0), (tw, 28 if not sublabel else 44), (18, 20, 26), -1)
        cv2.putText(out, label, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        if sublabel:
            cv2.putText(out, sublabel, (7, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 220, 255), 1, cv2.LINE_AA)
    return out


def build_or_load_mhv2_real_ref(cache_p: str, rn_model, vit_model, device, cmean, cstd, cpu_pool):
    if os.path.isfile(cache_p):
        z = np.load(cache_p, allow_pickle=True)
        return json.loads(str(z['stats_json'])), z['rn_emb'].astype(np.float32), z['vit_emb'].astype(np.float32)

    paths = sorted(glob.glob(f'{ROOT}/datasets/MaritimeHazeV2/real_hazy/*/*/*.*'))
    print(f'[eval] Computing reference optical + CLIP stats for {len(paths)} MaritimeHazeV2/real_hazy images...', flush=True)
    rgbs, imgs224 = [], []
    for p in paths:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgbs.append(rgb)
        imgs224.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA))
    sts = list(cpu_pool.map(compute_optical_metrics, rgbs))
    rn_e, _ = encode_clip_batch(rn_model, imgs224, device, cmean, cstd, None)
    vit_e, _ = encode_clip_batch(vit_model, imgs224, device, cmean, cstd, None)
    np.savez_compressed(cache_p, stats_json=json.dumps(sts), rn_emb=rn_e.astype(np.float16), vit_emb=vit_e.astype(np.float16))
    return sts, rn_e, vit_e


def synth_m6_with_custom_dmap(synth: MaritimeHazeSynthesizer, rgb_u8: np.ndarray, d_map_custom: np.ndarray, disp_for_sky: np.ndarray, seed: int, regime: str):
    """Run M6_maritime_wide_online using an exact custom optical depth map d_map in [0, 1]
    by mapping d_map -> pseudo_disp = 1 - d_map with pure linear power=1.0, while keeping
    identical RNG draws by patching only d_map via a small monkey-patch helper."""
    import basicsr.data.maritime_haze_synth as mhs
    orig_hybrid = mhs.disparity_to_maritime_hybrid_depth
    def _patched_hybrid(disp_clean, eps=0.50, gamma_pow=1.35, persp_weight=0.60):
        return np.clip(d_map_custom, 0.0, 1.0).astype(np.float32)
    mhs.disparity_to_maritime_hybrid_depth = _patched_hybrid
    try:
        # Feed 1 - d_map_custom so even the 25% power-law branch uses the metric d_map geometry
        pseudo_disp = np.clip(1.0 - d_map_custom, 0.0, 1.0).astype(np.float32)
        hazy_rgb, params = synth.synthesize(rgb_u8, pseudo_disp, method='M6_maritime_wide_online', seed=seed, regime=regime, defer_jpeg=False)
    finally:
        mhs.disparity_to_maritime_hybrid_depth = orig_hybrid
    return hazy_rgb, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True, help='Models to evaluate (dav2_large is auto-prepended if absent)')
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--cpu-only-clip', action='store_true', help='Run CLIP on CPU to use 0 GPU VRAM')
    args = ap.parse_args()

    models = list(args.models)
    if 'dav2_large' not in models:
        models = ['dav2_large'] + models

    # Verify which models actually have complete depth maps
    mf = json.load(open(f'{EVAL_ROOT}/eval_manifest.json'))
    lars_80 = mf['lars_80']
    val_200 = mf['val_fast200']

    valid_models = []
    latencies = {'dav2_large': 181.4}
    vram_peaks = {'dav2_large': 0.0}
    for m in models:
        if m == 'dav2_large':
            valid_models.append(m)
            continue
        sp = f'{EVAL_ROOT}/depth_maps/{m}/stats.json'
        n_ok = sum(os.path.isfile(f'{EVAL_ROOT}/depth_maps/{m}/disp_u16/{os.path.splitext(r)[0]}.png') for r, _ in mf['union_images'])
        if n_ok >= len(mf['union_images']):
            valid_models.append(m)
            if os.path.isfile(sp):
                st = json.load(open(sp))
                latencies[m] = st.get('latency_mean_ms', -1)
                vram_peaks[m] = st.get('peak_vram_mib', -1)
        else:
            print(f'[WARN] Skipping incomplete model {m}: {n_ok}/{len(mf["union_images"])}', flush=True)

    print(f'[eval] Evaluating models: {valid_models}', flush=True)
    vis_dir = f'{EVAL_ROOT}/visuals'
    os.makedirs(vis_dir, exist_ok=True)

    # =========================================================================
    # AXIS A: LaRS 80 GT Semantic-Mask Geometric Benchmark
    # =========================================================================
    cids = detect_lars_class_ids(lars_80)
    print(f'[Axis A] LaRS class IDs: {cids} | n={len(lars_80)}', flush=True)

    axis_a_agg = defaultdict(lambda: defaultdict(list))
    lars_vis_cache = {}
    vis_lars_idx = set(np.linspace(0, len(lars_80) - 1, 6, dtype=int).tolist())

    metric_capable = [m for m in valid_models if m in ('da3_mono', 'da3_mono_hr840', 'da3_metric', 'depthpro2_l', 'depthpro2_h', 'moge2_vitl', 'moge3_vitl')]
    sky_iou_agg = defaultdict(list)

    for i, e in enumerate(lars_80):
        bgr = cv2.imread(e['clear_path'], cv2.IMREAD_COLOR)
        mask = cv2.imread(e['mask_path'], cv2.IMREAD_UNCHANGED)
        if bgr is None or mask is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = rgb.shape[:2]
        gt_sky = (mask == cids['sky'])
        valid_px = (mask != 255)
        if i in vis_lars_idx:
            lars_vis_cache[i] = {'rel': e['clear_rel_path'], 'rgb': rgb, 'mask': mask, 'd_lin': {}, 'd_hyb': {}, 'd_met': {}, 'sky': {}}

        for m in valid_models:
            disp, z, sky = load_model_maps(m, e['clear_rel_path'], h, w)
            if disp is None:
                continue
            disp_c = clean_depth_osd_glitches(disp)
            # Native sky mask IoU vs LaRS GT sky (for dav2 use disp < 0.02 threshold)
            pred_sky = sky if sky is not None else (disp_c < 0.02)
            if gt_sky.sum() > 200:
                inter = float((pred_sky & gt_sky & valid_px).sum())
                union_s = float(((pred_sky | gt_sky) & valid_px).sum())
                sky_iou_agg[m].append(inter / (union_s + 1e-6))
            if i in vis_lars_idx:
                lars_vis_cache[i]['sky'][m] = pred_sky
            # 1) Linear optical distance from relative disparity
            d_lin = np.clip(1.0 - disp_c, 0.0, 1.0)
            for k, v in eval_lars_geometry(d_lin, mask, cids, gray).items():
                axis_a_agg[f'{m}__lin'][k].append(v)
            # 2) M6 default hybrid perspective-power distance
            d_hyb = disparity_to_maritime_hybrid_depth(disp_c, eps=0.50, gamma_pow=1.35, persp_weight=0.60)
            for k, v in eval_lars_geometry(d_hyb, mask, cids, gray).items():
                axis_a_agg[f'{m}__m6hyb'][k].append(v)

            if i in vis_lars_idx:
                lars_vis_cache[i]['d_lin'][m] = d_lin
                lars_vis_cache[i]['d_hyb'][m] = d_hyb

            # 3) Native metric transforms (log1p and Beer-Lambert exp)
            if m in metric_capable and z is not None:
                d_log = metric_z_to_d_log(z, sky_mask=sky, s_mode='median')
                d_exp = metric_z_to_d_exp(z, sky_mask=sky, scale_mode='p75')
                for k, v in eval_lars_geometry(d_log, mask, cids, gray).items():
                    axis_a_agg[f'{m}__zlog'][k].append(v)
                for k, v in eval_lars_geometry(d_exp, mask, cids, gray).items():
                    axis_a_agg[f'{m}__zexp'][k].append(v)
                if i in vis_lars_idx:
                    lars_vis_cache[i]['d_met'][f'{m}__zlog'] = d_log
                    lars_vis_cache[i]['d_met'][f'{m}__zexp'] = d_exp

    axis_a_summary = {}
    print('\n=== AXIS A: LaRS-80 MARITIME SEMANTIC-MASK GEOMETRY BENCHMARK ===')
    cols = ['sky_median', 'sky_p10', 'sky_std', 'water_median', 'sky_above_water_p90_frac',
            'water_vertical_spearman', 'water_row_std', 'obstacle_edge_grad', 'obs_bg_minus_fg',
            'sky_halo_leak', 'obs_sky_swallow', 'boundary_f1_p95']
    hdr = f"{'Model / Mapping':28s} | {'SkyMd':>5s} {'SkP10':>5s} {'SkStd':>5s} | {'WtSp↑':>6s} {'WtRSt↓':>6s} | {'EdgG↑':>5s} {'Bg-Fg':>6s} {'Halo↓':>5s} {'Swal↓':>5s} {'BF1↑':>5s} | {'ms':>6s}"
    print(hdr)
    print('-' * len(hdr))
    for variant in sorted(axis_a_agg.keys()):
        st = {k: round(float(np.mean(axis_a_agg[variant][k])), 4) for k in cols if axis_a_agg[variant][k]}
        mbase = variant.split('__')[0]
        st['latency_ms'] = latencies.get(mbase, -1)
        st['peak_vram_mib'] = vram_peaks.get(mbase, -1)
        st['sky_iou'] = round(float(np.mean(sky_iou_agg[mbase])), 4) if sky_iou_agg[mbase] else -1.0
        axis_a_summary[variant] = st
        print(
            f"{variant:28s} | {st.get('sky_median',0):5.3f} {st.get('sky_p10',0):5.3f} {st.get('sky_std',0):5.3f} | "
            f"{st.get('water_vertical_spearman',0):6.4f} {st.get('water_row_std',0):6.4f} | "
            f"{st.get('obstacle_edge_grad',0):5.3f} {st.get('obs_bg_minus_fg',0):+6.3f} "
            f"{st.get('sky_halo_leak',0):5.3f} {st.get('obs_sky_swallow',0):5.3f} {st.get('boundary_f1_p95',0):5.3f} | "
            f"{st['latency_ms']:6.1f}"
        )

    # Sheet V01: LaRS Depth Maps side-by-side
    tw, th = 360, 215
    rows_v1 = []
    for idx in sorted(lars_vis_cache.keys()):
        item = lars_vis_cache[idx]
        short = os.path.basename(item['rel'])[:24]
        tiles = [
            fit_tile(item['rgb'], tw, th, f'Clear ({short})'),
            fit_tile(colorize_mask(item['mask'], cids), tw, th, 'LaRS GT Mask', 'blue=sky navy=sea green=obs'),
        ]
        for m in valid_models:
            d = item['d_hyb'][m]
            g = eval_lars_geometry(d, item['mask'], cids)
            sub = f"sp={g.get('water_vertical_spearman',0):.3f} eg={g.get('obstacle_edge_grad',0):.3f} sw={g.get('obs_sky_swallow',0):.2f}"
            tiles.append(fit_tile(colorize_d(d), tw, th, f'{m} (M6hyb)', sub))
        rows_v1.append(np.concatenate(tiles, axis=1))
    if rows_v1:
        cv2.imwrite(f'{vis_dir}/V01_lars_depth_masks.jpg', cv2.cvtColor(np.concatenate(rows_v1, axis=0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # =========================================================================
    # AXIS B: Frozen val_fast200 M6 Haze Realism Benchmark
    # =========================================================================
    cpu_pool = ProcessPoolExecutor(max_workers=6)
    device = torch.device('cpu' if args.cpu_only_clip or not torch.cuda.is_available() else f'cuda:{args.gpu}')
    print(f'\n[Axis B] Running CLIP on {device} across {len(val_200)} frozen val_fast200 scenes...', flush=True)

    clip_root = f'{ROOT}/experiments/pretrained_models/clip'
    rn_model, _ = clip.load('RN101', device=device, download_root=clip_root)
    rn_model.eval().float()
    vit_model, _ = clip.load('ViT-B/32', device=device, download_root=clip_root)
    vit_model.eval().float()
    cmean = CLIP_MEAN.to(device)
    cstd = CLIP_STD.to(device)

    prompt_vecs_rn = {}
    with torch.no_grad():
        for axis, (pos_t, neg_t) in CLIP_PROMPTS.items():
            pf = F.normalize(rn_model.encode_text(clip.tokenize(pos_t).to(device)).float(), dim=-1).mean(dim=0, keepdim=True)
            nf = F.normalize(rn_model.encode_text(clip.tokenize(neg_t).to(device)).float(), dim=-1).mean(dim=0, keepdim=True)
            prompt_vecs_rn[axis] = (F.normalize(pf, dim=-1), F.normalize(nf, dim=-1))

    # Load all 3 real reference sets
    mhv2_real_sts, mhv2_real_rn, mhv2_real_vit = build_or_load_mhv2_real_ref(
        f'{EVAL_ROOT}/mhv2_real_hazy_ref_cache.npz', rn_model, vit_model, device, cmean, cstd, cpu_pool
    )
    ref_npz = np.load(f'{SYNTH_DIR}/real_ref_clip_rn101.npz')
    vit_npz = np.load(f'{SYNTH_DIR}/real_ref_clip_vitb32.npz')
    ref_rows = defaultdict(list)
    with open(f'{SYNTH_DIR}/domain_stats_raw.csv', 'r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            ref_rows[r['cohort']].append(r)

    synth = MaritimeHazeSynthesizer(priors_json_path=f'{SYNTH_DIR}/real_haze_priors.json')

    # Build candidate list: all valid models (drop-in disp -> M6) + native zlog for metric/depth models
    eval_variants = [(m, 'dropin') for m in valid_models]
    for m in metric_capable:
        if m in ('da3_mono', 'da3_metric', 'depthpro2_l', 'depthpro2_h', 'moge2_vitl', 'moge3_vitl'):
            eval_variants.append((m, 'zlog'))

    # Preload RGB images once (val_fast200 is 200 images)
    val_rgbs = []
    for rec in val_200:
        bgr = cv2.imread(rec['clear_path'], cv2.IMREAD_COLOR)
        val_rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    # Preload baseline dav2 depth maps for disagreement tracking
    dav2_dhybs = []
    for rec, rgb in zip(val_200, val_rgbs):
        h, w = rgb.shape[:2]
        d0, _, _ = load_model_maps('dav2_large', rec['clear_rel_path'], h, w)
        dav2_dhybs.append(disparity_to_maritime_hybrid_depth(clean_depth_osd_glitches(d0)))

    # Select 6 diverse scenes across regimes and sources for Sheet V02
    target_picks = [
        ('lars_v1', 'moderate_seafog'),
        ('shore_livecams', 'moderate_seafog'),
        ('owh_mixed_clear', 'dense_seafog'),
        ('waterscenes_mini', 'light_mist'),
        ('wsodd', 'dense_seafog'),
        ('marishipinsseg', 'heavy_whiteout'),
    ]
    v2_indices = []
    for src, reg in target_picks:
        found = [i for i, r in enumerate(val_200) if r['source'] == src and r['regime'] == reg and i not in v2_indices]
        if not found:
            found = [i for i, r in enumerate(val_200) if r['source'] == src and r['regime'] != 'near_clear_guard' and i not in v2_indices]
        if found:
            v2_indices.append(found[0])
    while len(v2_indices) < 6:
        for i, r in enumerate(val_200):
            if r['regime'] in ('moderate_seafog', 'dense_seafog') and i not in v2_indices:
                v2_indices.append(i)
                break
    v2_set = set(v2_indices)

    v2_cache = {i: {} for i in v2_indices}
    v4_cache = {i: {} for i in v2_indices[:4]}
    disagree_scores = defaultdict(list)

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

    axis_b_summary = {}
    hdr_b = (
        f"{'Variant':24s} | {'FADE':>5s} {'DC':>5s} {'dMdB':>6s} {'SpSt':>5s} | "
        f"{'W1_MH↓':>6s} {'W1_H↓':>6s} {'W1_RT↓':>6s} | "
        f"{'RN_MH↓':>6s} {'ViT_MH↓':>7s} {'AUC_MH↓':>7s} | {'RN_H↓':>6s} {'ViT_H↓':>6s} | {'pReal↑':>6s} | {'Inv':>3s}"
    )
    print('\n=== AXIS B: VAL_FAST200 FROZEN M6 HAZE REALISM BENCHMARK ===')
    print(hdr_b)
    print('-' * len(hdr_b))

    for m, mode in eval_variants:
        vname = f'{m}' if mode == 'dropin' else f'{m}__zlog'
        t_m = time.time()
        synth_rgbs = []
        imgs224 = []
        n_inv = 0
        bot_tops = []
        rgb_d_corr = []

        for i, (rec, rgb) in enumerate(zip(val_200, val_rgbs)):
            h, w = rgb.shape[:2]
            disp, z, sky = load_model_maps(m, rec['clear_rel_path'], h, w)
            seed = int(rec['seed'])
            reg = rec['regime']
            if mode == 'dropin':
                disp_c = clean_depth_osd_glitches(disp)
                hazy, params = synth.synthesize(rgb, disp_c, method='M6_maritime_wide_online', seed=seed, regime=reg, defer_jpeg=False)
                d_vis = disparity_to_maritime_hybrid_depth(disp_c)
            else:
                d_log = metric_z_to_d_log(z, sky_mask=sky, s_mode='median')
                hazy, params = synth_m6_with_custom_dmap(synth, rgb, d_log, disp, seed=seed, regime=reg)
                d_vis = d_log

            top20 = float(d_vis[:max(1, h // 5), :].mean())
            bot20 = float(d_vis[h - max(1, h // 5):, :].mean())
            bt = top20 - bot20  # positive = top (sky) farther than bottom (water)
            bot_tops.append(bt)
            if bt < 0:
                n_inv += 1

            # Edge alignment proxy between clear luminance Sobel & depth Sobel (at 480px)
            ds_w = 480
            ds_h = max(64, int(round(h * ds_w / float(w))))
            gs = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (ds_w, ds_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            ds = cv2.resize(d_vis, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
            ge = np.hypot(cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3))
            de = np.hypot(cv2.Sobel(ds, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ds, cv2.CV_32F, 0, 1, ksize=3))
            # Fraction of strong depth gradient (top 5%) co-located with dilated RGB edge (top 15%)
            de_top = de >= np.percentile(de, 95.0)
            ge_top = cv2.dilate((ge >= np.percentile(ge, 85.0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            rgb_d_corr.append(float((de_top & ge_top).sum() / (de_top.sum() + 1e-6)))

            if mode == 'dropin' and m != 'dav2_large':
                mae = float(np.abs(d_vis - dav2_dhybs[i]).mean())
                disagree_scores[i].append(mae)

            if i in v2_set and mode == 'dropin':
                v2_cache[i][m] = (hazy, d_vis, params)
            if i in v4_cache:
                v4_cache[i][vname] = (hazy, d_vis, params)

            synth_rgbs.append(hazy)
            imgs224.append(cv2.resize(hazy, (224, 224), interpolation=cv2.INTER_AREA))

        sts = list(cpu_pool.map(compute_optical_metrics, synth_rgbs))
        rn_e, rn_scores = encode_clip_batch(rn_model, imgs224, device, cmean, cstd, prompt_vecs_rn)
        vit_e, _ = encode_clip_batch(vit_model, imgs224, device, cmean, cstd, None)

        def calc_w1(target_rows):
            mp = {}
            acc = 0.0
            for col, sc in w1_cols:
                vr = np.array([float(r[col]) for r in target_rows if float(r[col]) > -0.9])
                vc = np.array([float(r[col]) for r in sts if float(r[col]) > -0.9])
                d1 = float(wasserstein_distance(vr, vc))
                mp[col] = round(d1, 5)
                acc += d1 / sc
            return acc / len(w1_cols), mp

        w1_mh, w1_mh_map = calc_w1(mhv2_real_sts)
        w1_h, _ = calc_w1(ref_rows['Real_Holdout'])
        w1_rt, _ = calc_w1(ref_rows['OWH_RealTest'])

        rn_fid_mh = compute_frechet_distance(rn_e, mhv2_real_rn)
        rn_mmd_mh = compute_rbf_mmd(rn_e, mhv2_real_rn)
        vit_fid_mh = compute_frechet_distance(vit_e, mhv2_real_vit)
        vit_mmd_mh = compute_rbf_mmd(vit_e, mhv2_real_vit)
        auc_rn_mh = compute_domain_probe_auc(rn_e, mhv2_real_rn, seed=42)
        auc_vit_mh = compute_domain_probe_auc(vit_e, mhv2_real_vit, seed=42)

        rn_fid_h = compute_frechet_distance(rn_e, ref_npz['Real_Holdout'].astype(np.float32))
        vit_fid_h = compute_frechet_distance(vit_e, vit_npz['Real_Holdout'].astype(np.float32))
        rn_fid_rt = compute_frechet_distance(rn_e, ref_npz['OWH_RealTest'].astype(np.float32))
        vit_fid_rt = compute_frechet_distance(vit_e, vit_npz['OWH_RealTest'].astype(np.float32))

        p_real = float(np.mean(rn_scores['real_vs_synth_haze']))
        p_hazy = float(np.mean(rn_scores['hazy_zs']))

        med = lambda c: round(float(np.median([s[c] for s in sts])), 4)
        rec_out = {
            'fade_med': med('fade_384'),
            'dc_med': med('dc_mean'),
            'dc_mid_minus_bot_med': med('dc_mid_minus_bot'),
            'dc_spatial_std_med': med('dc_spatial_std'),
            'luma_std_med': med('luma_std'),
            'fft_high_med': med('fft_high_ratio'),
            'smooth_hf_med': med('smooth_hf'),
            'W1_MHv2': round(w1_mh, 4),
            'W1_MHv2_detail': w1_mh_map,
            'W1_Holdout': round(w1_h, 4),
            'W1_OWH_RT': round(w1_rt, 4),
            'RN101_FID_MHv2': round(rn_fid_mh, 4),
            'RN101_MMD_MHv2': round(rn_mmd_mh, 5),
            'ViTB32_FID_MHv2': round(vit_fid_mh, 4),
            'ViTB32_MMD_MHv2': round(vit_mmd_mh, 5),
            'AUC_RN_MHv2': round(auc_rn_mh, 4),
            'AUC_ViT_MHv2': round(auc_vit_mh, 4),
            'RN101_FID_Holdout': round(rn_fid_h, 4),
            'ViTB32_FID_Holdout': round(vit_fid_h, 4),
            'RN101_FID_OWH_RT': round(rn_fid_rt, 4),
            'ViTB32_FID_OWH_RT': round(vit_fid_rt, 4),
            'p_real_vs_synth': round(p_real, 4),
            'p_hazy_zs': round(p_hazy, 4),
            'rgb_depth_edge_prec': round(float(np.mean(rgb_d_corr)), 4),
            'mean_top_minus_bot': round(float(np.mean(bot_tops)), 4),
            'n_inverted': n_inv,
            'eval_sec': round(time.time() - t_m, 1),
        }
        axis_b_summary[vname] = rec_out
        print(
            f"{vname:24s} | {rec_out['fade_med']:5.2f} {rec_out['dc_med']:5.3f} {rec_out['dc_mid_minus_bot_med']:+6.3f} {rec_out['dc_spatial_std_med']:5.3f} | "
            f"{w1_mh:6.4f} {w1_h:6.4f} {w1_rt:6.4f} | "
            f"{rn_fid_mh:6.2f} {vit_fid_mh:7.2f} {0.5*(auc_rn_mh+auc_vit_mh):7.4f} | "
            f"{rn_fid_h:6.2f} {vit_fid_h:6.2f} | {p_real:6.4f} | {n_inv:3d}",
            flush=True,
        )

    # Also log real reference medians for context
    real_meds = {c: round(float(np.median([s[c] for s in mhv2_real_sts])), 4) for c, _ in w1_cols}
    print(f"{'MHv2_RealHazy (450 ref)':24s} | {real_meds['fade_384']:5.2f} {real_meds['dc_mean']:5.3f} {real_meds['dc_mid_minus_bot']:+6.3f} {real_meds['dc_spatial_std']:5.3f} |")

    cpu_pool.shutdown(wait=True)

    # =========================================================================
    # AXIS C: High-Resolution Visual Audit Sheets
    # =========================================================================
    # Sheet V02: 6 diverse val_fast200 M6 Haze Comparison (Depth + Hazy stacked pair per scene)
    tw2, th2 = 340, 205
    rows_v2 = []
    for idx in v2_indices:
        rec = val_200[idx]
        rgb = val_rgbs[idx]
        reg = rec['regime']
        src = rec['source']
        row_h = [fit_tile(rgb, tw2, th2, f'Clear [{src}]', f'regime={reg} seed={rec["seed"]}')]
        row_d = [fit_tile(rgb, tw2, th2, 'Reference', os.path.basename(rec['clear_rel_path'])[:28])]
        for m in valid_models:
            hz, dv, pr = v2_cache[idx][m]
            row_h.append(fit_tile(hz, tw2, th2, f'{m} M6 Haze', f't_mean={pr["t_mean"]:.2f} b0={pr["beta0"]:.2f}'))
            row_d.append(fit_tile(colorize_d(dv), tw2, th2, f'{m} Depth', f'mean={dv.mean():.2f} std={dv.std():.2f}'))
        rows_v2.append(np.concatenate(row_h, axis=1))
        rows_v2.append(np.concatenate(row_d, axis=1))
    cv2.imwrite(f'{vis_dir}/V02_m6_haze_comparison.jpg', cv2.cvtColor(np.concatenate(rows_v2, axis=0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Sheet V03: 3x Zoomed Crops around High-Frequency Ship Masts / Obstacle-Sky Boundaries (from LaRS!)
    zoom_candidates = []
    for i, e in enumerate(lars_80):
        mask = cv2.imread(e['mask_path'], cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
        obs = (mask == cids['obstacle']).astype(np.uint8)
        sky = (mask == cids['sky']).astype(np.uint8)
        # Look for obstacle-sky contact boundary rich in thin structure
        contact = (cv2.dilate(obs, np.ones((7, 7), np.uint8)) > 0) & (cv2.dilate(sky, np.ones((7, 7), np.uint8)) > 0)
        ys, xs = np.where(contact)
        if len(ys) > 600:
            # Prefer high vertical spread (masts/cranes/towers!)
            bgr = cv2.imread(e['clear_path'])
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 80, 180)
            score = float((edges[contact] > 0).sum())
            zoom_candidates.append((score, i, e, int(np.median(xs)), int(np.percentile(ys, 35))))
    zoom_candidates.sort(reverse=True)
    # Pick 5 distinct scenes separated by sequence
    picked_z = []
    seen_prefix = set()
    for sc, i, e, cx, cy in zoom_candidates:
        pref = e['stem'][:14]
        if pref in seen_prefix:
            continue
        seen_prefix.add(pref)
        picked_z.append((i, e, cx, cy))
        if len(picked_z) == 5:
            break

    tz = 290
    rows_v3 = []
    for i, e, cx, cy in picked_z:
        rgb = cv2.cvtColor(cv2.imread(e['clear_path']), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        cw = max(140, min(320, w // 4))
        ch = cw
        x0 = max(0, min(w - cw, cx - cw // 2))
        y0 = max(0, min(h - ch, cy - ch // 2))
        crop_rgb = rgb[y0:y0 + ch, x0:x0 + cw]
        rd = [fit_tile(crop_rgb, tz, tz, f'Clear 3x Crop', f'{e["stem"][:22]} ({cw}x{ch})')]
        rh = [fit_tile(crop_rgb, tz, tz, 'Haze Zoom (mod/dense)', f'xy=({x0},{y0})')]
        for m in valid_models:
            disp, _, _ = load_model_maps(m, e['clear_rel_path'], h, w)
            disp_c = clean_depth_osd_glitches(disp)
            dv = disparity_to_maritime_hybrid_depth(disp_c)
            hz, _ = synth.synthesize(rgb, disp_c, method='M6_maritime_wide_online', seed=7700 + i, regime='dense_seafog', defer_jpeg=False)
            rd.append(fit_tile(colorize_d(dv[y0:y0 + ch, x0:x0 + cw]), tz, tz, f'{m} Depth'))
            rh.append(fit_tile(hz[y0:y0 + ch, x0:x0 + cw], tz, tz, f'{m} Dense Fog'))
        rows_v3.append(np.concatenate(rd, axis=1))
        rows_v3.append(np.concatenate(rh, axis=1))
    if rows_v3:
        cv2.imwrite(f'{vis_dir}/V03_zoom_masts_edges_halos.jpg', cv2.cvtColor(np.concatenate(rows_v3, axis=0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 94])

    # Sheet V04: Drop-in Disparity vs Native Metric Log-Depth (zlog) on 4 scenes
    if metric_capable:
        rows_v4 = []
        show_v4 = ['dav2_large']
        for m in metric_capable[:3]:
            show_v4.extend([m, f'{m}__zlog'])
        for idx in v2_indices[:4]:
            rgb = val_rgbs[idx]
            rec = val_200[idx]
            rh = [fit_tile(rgb, 300, 185, f'Clear [{rec["source"]}]', rec['regime'])]
            rd = [fit_tile(rgb, 300, 185, 'Depth (Inferno)')]
            for vn in show_v4:
                if vn in v4_cache[idx]:
                    hz, dv, pr = v4_cache[idx][vn]
                    rh.append(fit_tile(hz, 300, 185, vn, f't_mean={pr["t_mean"]:.2f}'))
                    rd.append(fit_tile(colorize_d(dv), 300, 185, f'{vn} d'))
            rows_v4.append(np.concatenate(rh, axis=1))
            rows_v4.append(np.concatenate(rd, axis=1))
        cv2.imwrite(f'{vis_dir}/V04_metric_native_vs_disp.jpg', cv2.cvtColor(np.concatenate(rows_v4, axis=0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Sheet V05: Top-6 Largest Disagreements vs DAv2-Large across val_fast200
    if disagree_scores:
        ranked = sorted(disagree_scores.items(), key=lambda kv: float(np.mean(kv[1])), reverse=True)
        top6 = [i for i, _ in ranked[:6]]
        rows_v5 = []
        for idx in top6:
            rec = val_200[idx]
            rgb = val_rgbs[idx]
            h, w = rgb.shape[:2]
            mae_avg = float(np.mean(disagree_scores[idx]))
            tiles = [fit_tile(rgb, 330, 200, f'[{rec["source"]}]', f'avg MAE vs DAv2={mae_avg:.3f}')]
            for m in valid_models:
                disp, _, _ = load_model_maps(m, rec['clear_rel_path'], h, w)
                dv = disparity_to_maritime_hybrid_depth(clean_depth_osd_glitches(disp))
                mae_m = float(np.abs(dv - dav2_dhybs[idx]).mean())
                tiles.append(fit_tile(colorize_d(dv), 330, 200, m, f'MAE={mae_m:.3f}'))
            rows_v5.append(np.concatenate(tiles, axis=1))
        cv2.imwrite(f'{vis_dir}/V05_largest_disagreements.jpg', cv2.cvtColor(np.concatenate(rows_v5, axis=0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    out_json = {
        'models': valid_models,
        'latencies_ms': latencies,
        'peak_vram_mib': vram_peaks,
        'lars_cids': cids,
        'sky_iou_lars80': {m: round(float(np.mean(v)), 4) for m, v in sky_iou_agg.items() if v},
        'axis_a_lars80': axis_a_summary,
        'axis_b_val_fast200': axis_b_summary,
        'mhv2_real_hazy_medians': real_meds,
        'visual_sheets': sorted(glob.glob(f'{vis_dir}/V0*.jpg')),
    }
    with open(f'{EVAL_ROOT}/benchmark_results.json', 'w') as f:
        json.dump(out_json, f, indent=2)
    print(f'\n[eval] ALL DONE! Saved {EVAL_ROOT}/benchmark_results.json and {len(out_json["visual_sheets"])} visual sheets.', flush=True)


if __name__ == '__main__':
    main()
