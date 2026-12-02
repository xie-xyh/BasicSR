#!/usr/bin/env python3
"""Benchmark Depth-Anything-V2-Large (Relative Disparity) vs
Depth-Anything-V2-Metric-Outdoor-Large (Metric 80m Depth) vs Hybrid Fusion
on LaRS maritime scenes with ground-truth semantic masks (sky/water/obstacles)
plus diverse Tier-A curated clear maritime sources.

Produces:
  - research/data_maritime_haze_synthesis/depth_benchmark_metrics.json
  - research/data_maritime_haze_synthesis/visual_audits/01_depth_benchmark_comparison.jpg
"""
import argparse
import glob
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def detect_lars_class_ids(mask_paths):
    """Verify LaRS semantic mask class IDs (sky=top, water=bottom, obstacle=remaining)."""
    row_sums = defaultdict(list)
    for mp in mask_paths[:20]:
        m = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        h, w = m.shape[:2]
        ys = np.linspace(0, 1, h)[:, None]
        for cid in (0, 1, 2):
            bw = (m == cid)
            if bw.sum() > 100:
                row_sums[cid].append(float((ys * bw).sum() / bw.sum()))
    means = {k: float(np.mean(v)) for k, v in row_sums.items() if v}
    # Smallest mean y -> sky (top), largest mean y -> water (bottom), middle -> obstacle
    ordered = sorted(means.items(), key=lambda kv: kv[1])
    sky_id = ordered[0][0]
    water_id = ordered[-1][0]
    obs_id = [k for k in (0, 1, 2) if k not in (sky_id, water_id)][0]
    return {'sky': sky_id, 'water': water_id, 'obstacle': obs_id, 'mean_y': means}


@torch.no_grad()
def infer_depth_map(model, processor, pil_img, device):
    inputs = processor(images=pil_img, return_tensors='pt').to(device)
    t0 = time.perf_counter()
    outputs = model(**inputs)
    pred = outputs.predicted_depth
    w, h = pil_img.size
    pred = F.interpolate(pred.unsqueeze(1), size=(h, w), mode='bicubic', align_corners=False).squeeze().float()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return pred.cpu().numpy(), ms


def normalize_relative_linear(disp: np.ndarray) -> np.ndarray:
    """Convert relative inverse depth (disparity, large=near, ~0=sky) to normalized distance [0, 1]."""
    p1, p99 = np.percentile(disp, [1.0, 99.0])
    d_norm = np.clip((disp - p1) / (p99 - p1 + 1e-6), 0.0, 1.0)
    return 1.0 - d_norm


def normalize_relative_inverse(disp: np.ndarray, eps: float = 0.08) -> np.ndarray:
    """Convert relative disparity to pseudo-metric distance via 1/(norm_disp + eps), rescaled to [0, 1]."""
    p1, p99 = np.percentile(disp, [1.0, 99.0])
    d_norm = np.clip((disp - p1) / (p99 - p1 + 1e-6), 0.0, 1.0)
    z = 1.0 / (d_norm + eps)
    z_min, z_max = 1.0 / (1.0 + eps), 1.0 / eps
    return np.clip((z - z_min) / (z_max - z_min + 1e-6), 0.0, 1.0)


def normalize_metric_outdoor(metric_raw: np.ndarray, max_m: float = 80.0, scale_m: float = 28.0) -> np.ndarray:
    """Convert Metric-Outdoor prediction into normalized optical distance [0, 1].
    Note: transformers==4.44.2 omits `* max_depth` scaling if pred <= 1.5, so normalize robustly."""
    p99 = float(np.percentile(metric_raw, 99.5))
    z = metric_raw * max_m if p99 <= 1.5 else metric_raw
    z = np.clip(z, 0.0, max_m)
    denom = 1.0 - np.exp(-max_m / scale_m)
    return np.clip((1.0 - np.exp(-z / scale_m)) / denom, 0.0, 1.0)


def build_hybrid_depth(d_met_norm: np.ndarray, disp_rel: np.ndarray) -> np.ndarray:
    """Combine metric outdoor geometry (horizon/sky/water accuracy) with DAv2-Large crisp high-freq edges.

    Uses guided high-frequency residual transfer: keep metric low-frequency field and inject
    edge-aligned fine discontinuities (masts, cranes, thin rigging) from relative disparity.
    """
    d_rel_lin = normalize_relative_linear(disp_rel)
    k = max(15, int(round(min(d_met_norm.shape[:2]) * 0.04)) | 1)
    met_lp = cv2.GaussianBlur(d_met_norm.astype(np.float32), (k, k), 0)
    rel_lp = cv2.GaussianBlur(d_rel_lin.astype(np.float32), (k, k), 0)
    rel_hp = d_rel_lin - rel_lp
    # Weight relative high-freq detail mildly where metric depth is not saturated sky
    sky_guard = np.clip((0.97 - met_lp) / 0.15, 0.0, 1.0)
    fused = np.clip(d_met_norm + 0.35 * sky_guard * rel_hp, 0.0, 1.0)
    return fused


def eval_maritime_depth(d_norm: np.ndarray, mask: np.ndarray, cids: dict):
    sky = (mask == cids['sky'])
    wat = (mask == cids['water'])
    obs = (mask == cids['obstacle'])
    res = {}

    if sky.sum() > 200 and wat.sum() > 200:
        sky_vals = d_norm[sky]
        wat_vals = d_norm[wat]
        w_p90 = float(np.percentile(wat_vals, 90))
        res['sky_median'] = float(np.median(sky_vals))
        res['sky_p10'] = float(np.percentile(sky_vals, 10))
        res['sky_std'] = float(np.std(sky_vals))
        res['water_median'] = float(np.median(wat_vals))
        res['sky_minus_water_med'] = res['sky_median'] - res['water_median']
        res['sky_above_water_p90_frac'] = float((sky_vals >= w_p90).mean())

    if wat.sum() > 500:
        # Subsample water pixels for fast Spearman rank correlation between height (from bottom) and depth
        ys, xs = np.where(wat)
        step = max(1, len(ys) // 4000)
        ys_s = ys[::step]
        dv_s = d_norm[ys_s, xs[::step]]
        # Higher image row (smaller y) = farther toward horizon -> expect positive corr with -y
        rho, _ = spearmanr(-ys_s, dv_s)
        if np.isfinite(rho):
            res['water_vertical_spearman'] = float(rho)

    if obs.sum() > 200 and (wat.sum() > 200 or sky.sum() > 200):
        # Measure boundary contrast on 3px dilated obstacle rim vs interior
        obs_u8 = obs.astype(np.uint8)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        outer_rim = (cv2.dilate(obs_u8, kern) - obs_u8) > 0
        inner_rim = (obs_u8 - cv2.erode(obs_u8, kern)) > 0
        # Exclude ignore pixels
        outer_rim &= (mask != 255)
        if outer_rim.sum() > 50 and inner_rim.sum() > 50:
            gx = cv2.Sobel(d_norm.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(d_norm.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.sqrt(gx * gx + gy * gy)
            rim = outer_rim | inner_rim
            res['obstacle_edge_grad'] = float(gmag[rim].mean())
            # Also depth separation: background rim should be deeper than obstacle rim
            res['obs_bg_minus_fg'] = float(np.median(d_norm[outer_rim]) - np.median(d_norm[inner_rim]))

    return res


def colorize_depth(d_norm: np.ndarray) -> np.ndarray:
    u8 = np.clip(d_norm * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)


def colorize_lars_mask(mask: np.ndarray, cids: dict) -> np.ndarray:
    vis = np.zeros((*mask.shape[:2], 3), dtype=np.uint8)
    vis[mask == cids['sky']] = (230, 190, 120)       # light blue sky (BGR)
    vis[mask == cids['water']] = (140, 80, 30)       # deep ocean blue
    vis[mask == cids['obstacle']] = (60, 210, 80)    # green ship/coast/obstacle
    vis[mask == 255] = (100, 100, 100)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool')
    ap.add_argument('--models-root', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/depth_anything_v2')
    ap.add_argument('--out-dir', default='/home/xieyuhang/Learn/BasicSR/research/data_maritime_haze_synthesis')
    ap.add_argument('--n-lars', type=int, default=80)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rel_dir = os.path.join(args.models_root, 'Depth-Anything-V2-Large-hf')
    met_dir = os.path.join(args.models_root, 'Depth-Anything-V2-Metric-Outdoor-Large-hf')

    print('[bench] Loading Depth-Anything-V2-Large (Relative)...', flush=True)
    proc_rel = AutoImageProcessor.from_pretrained(rel_dir)
    mod_rel = AutoModelForDepthEstimation.from_pretrained(rel_dir).to(device).eval()

    print('[bench] Loading Depth-Anything-V2-Metric-Outdoor-Large (Metric 80m)...', flush=True)
    proc_met = AutoImageProcessor.from_pretrained(met_dir)
    mod_met = AutoModelForDepthEstimation.from_pretrained(met_dir).to(device).eval()

    # Gather LaRS Tier-A & Holdout clear scenes that have matching semantic masks
    mask_map = {}
    for split in ('train', 'val'):
        for mp in glob.glob(os.path.join(args.pool_root, f'raw_sources/lars_v1_annotations/{split}/semantic_masks/*.png')):
            mask_map[os.path.splitext(os.path.basename(mp))[0]] = mp

    lars_imgs = []
    for sub in ('curated_clear/holdout_downstream_eval/lars_v1', 'curated_clear/tierA_overcast_neutral/lars_v1'):
        d = os.path.join(args.pool_root, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            stem = os.path.splitext(fn)[0].split('__')[-1]
            if stem in mask_map:
                lars_imgs.append((os.path.join(d, fn), mask_map[stem], stem))

    # Deterministically sample n_lars scenes spanning diverse sequences
    rng = np.random.default_rng(42)
    idx = np.linspace(0, len(lars_imgs) - 1, min(args.n_lars, len(lars_imgs)), dtype=int)
    chosen_lars = [lars_imgs[i] for i in idx]
    cids = detect_lars_class_ids([x[1] for x in chosen_lars])
    print(f'[bench] Detected LaRS semantic IDs: {cids} | evaluating {len(chosen_lars)} scenes', flush=True)

    methods = ['rel_linear', 'rel_inverse', 'metric_raw80', 'metric_exp28', 'hybrid_met_rel']
    agg = {m: defaultdict(list) for m in methods}
    times_rel, times_met = [], []
    vis_rows = []

    for i, (img_p, mask_p, stem) in enumerate(chosen_lars):
        bgr = cv2.imread(img_p)
        mask = cv2.imread(mask_p, cv2.IMREAD_UNCHANGED)
        if bgr is None or mask is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        disp_rel, ms_r = infer_depth_map(mod_rel, proc_rel, pil, device)
        met_m, ms_m = infer_depth_map(mod_met, proc_met, pil, device)
        times_rel.append(ms_r)
        times_met.append(ms_m)

        p99_m = float(np.percentile(met_m, 99.5))
        met_scaled = met_m * 80.0 if p99_m <= 1.5 else met_m
        d_maps = {
            'rel_linear': normalize_relative_linear(disp_rel),
            'rel_inverse': normalize_relative_inverse(disp_rel, eps=0.08),
            'metric_raw80': np.clip(met_scaled / 80.0, 0.0, 1.0),
            'metric_exp28': normalize_metric_outdoor(met_m, max_m=80.0, scale_m=28.0),
        }
        d_maps['hybrid_met_rel'] = build_hybrid_depth(d_maps['metric_exp28'], disp_rel)

        for mname, dm in d_maps.items():
            stats = eval_maritime_depth(dm, mask, cids)
            for k, v in stats.items():
                agg[mname][k].append(v)

        if len(vis_rows) < 6 and i % max(1, len(chosen_lars) // 6) == 0:
            vis_rows.append((f'lars_v1/{stem}', bgr, colorize_lars_mask(mask, cids), d_maps))

    # Also add 4 diverse non-LaRS Tier-A scenes to visual comparison sheet
    for src in ('mvtd_keyframes', 'wutdet_partA', 'wsodd', 'shore_livecams'):
        sd = os.path.join(args.pool_root, 'curated_clear/tierA_overcast_neutral', src)
        fns = sorted(os.listdir(sd))
        if fns:
            img_p = os.path.join(sd, fns[len(fns) // 3])
            bgr = cv2.imread(img_p)
            if bgr is not None:
                pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                disp_rel, _ = infer_depth_map(mod_rel, proc_rel, pil, device)
                met_m, _ = infer_depth_map(mod_met, proc_met, pil, device)
                d_maps = {
                    'rel_linear': normalize_relative_linear(disp_rel),
                    'rel_inverse': normalize_relative_inverse(disp_rel, eps=0.08),
                    'metric_raw80': np.clip(met_m / 80.0, 0.0, 1.0),
                    'metric_exp28': normalize_metric_outdoor(met_m, max_m=80.0, scale_m=28.0),
                }
                d_maps['hybrid_met_rel'] = build_hybrid_depth(d_maps['metric_exp28'], disp_rel)
                placeholder = np.full_like(bgr, 235)
                cv2.putText(placeholder, f'{src} (no GT mask)', (20, placeholder.shape[0] // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (60, 60, 60), 2, cv2.LINE_AA)
                vis_rows.append((f'{src}/{os.path.basename(img_p)[:28]}', bgr, placeholder, d_maps))

    summary = {
        'n_lars_evaluated': len(chosen_lars),
        'lars_class_ids': cids,
        'latency_ms': {
            'DAv2_Large_Relative': round(float(np.mean(times_rel[2:])), 2),
            'DAv2_Metric_Outdoor_Large': round(float(np.mean(times_met[2:])), 2),
        },
        'methods': {},
    }
    print('\n=== MARITIME DEPTH BENCHMARK (LaRS GT Masks) ===')
    for mname in methods:
        msum = {k: round(float(np.mean(v)), 4) for k, v in agg[mname].items() if v}
        summary['methods'][mname] = msum
        print(f"  {mname:16s} | sky_med={msum.get('sky_median',0):.3f} sky_std={msum.get('sky_std',0):.3f} "
              f"sky>wat90={msum.get('sky_above_water_p90_frac',0):.3f} | wat_rho={msum.get('water_vertical_spearman',0):.3f} "
              f"| obs_edge={msum.get('obstacle_edge_grad',0):.4f} bg-fg={msum.get('obs_bg_minus_fg',0):.3f}")

    out_json = os.path.join(args.out_dir, 'depth_benchmark_metrics.json')
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Render side-by-side comparison contact sheet (10 scenes x 6 columns)
    tw, th = 320, 196
    pad = 6
    hdr_h = 38
    cols = ['RGB Clear', 'LaRS GT Mask', 'DAv2-Large (1-disp)', 'DAv2-Large (1/(d+e))', 'DAv2-Metric-Out (exp)', 'Hybrid (Metric+Rel)']
    W = len(cols) * tw + (len(cols) + 1) * pad
    H = hdr_h + len(vis_rows) * (th + 20 + pad) + pad
    sheet = np.full((H, W, 3), 255, dtype=np.uint8)
    for c_i, title in enumerate(cols):
        cv2.putText(sheet, title, (pad + c_i * (tw + pad) + 6, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (15, 15, 15), 2, cv2.LINE_AA)

    for r_i, (label, bgr, mask_vis, d_maps) in enumerate(vis_rows):
        y0 = hdr_h + pad + r_i * (th + 20 + pad)
        cv2.putText(sheet, label, (pad + 4, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (20, 60, 140), 1, cv2.LINE_AA)
        imgs = [
            bgr,
            mask_vis,
            colorize_depth(d_maps['rel_linear']),
            colorize_depth(d_maps['rel_inverse']),
            colorize_depth(d_maps['metric_exp28']),
            colorize_depth(d_maps['hybrid_met_rel']),
        ]
        for c_i, im in enumerate(imgs):
            x0 = pad + c_i * (tw + pad)
            rz = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
            sheet[y0 + 18:y0 + 18 + th, x0:x0 + tw] = rz

    out_vis = os.path.join(args.out_dir, 'visual_audits/01_depth_benchmark_comparison.jpg')
    os.makedirs(os.path.dirname(out_vis), exist_ok=True)
    cv2.imwrite(out_vis, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f'[bench] Saved metrics -> {out_json} and sheet -> {out_vis}', flush=True)


if __name__ == '__main__':
    main()
