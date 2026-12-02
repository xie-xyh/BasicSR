#!/usr/bin/env python3
"""Freeze a zero-leakage train/holdout split of newly harvested real maritime hazy images,
extract comprehensive optical + spatial + frequency + CLIP-RN101 multi-modal statistics
across Real Maritime Haze (Fit / Holdout / OWH real-test read-only), Old OWH Synthetic
(Dense/Moderate/Mist), and Curated Tier-A Clear, fit `real_haze_priors.json` strictly
on the Fit pool, and generate publication-grade comparison figures.
"""
import argparse
import csv
import glob
import json
import os
import random
import time
from collections import defaultdict

import clip
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyfade
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

WEB_WATERMARK_SOURCES = {'marine_obj_insseg', 'marishipinsseg', 'mcships_lite', 'small_shipinsseg'}
HOLDOUT_WHOLE_SOURCES = {
    'foggy_shipinsseg_realfog',
    'lars_v1',
    'shore_livecams',
    'owh_accv2020_clean',
    'mvtd_keyframes',
    'modd2_keyframes',
    'ots_sea_real',
    'ots_sea_clean',
    'seaships7000',
    'owh_accv2020_natural_test',
}

CLIP_PROMPTS = {
    'hazy_zs': (
        [
            'a real-world hazy maritime photograph with thick sea fog and low visibility',
            'a foggy and misty sea or harbor scene obscured by atmospheric haze',
            'a dense haze maritime photo with washed-out distant ships and shoreline',
        ],
        [
            'a crystal clear, crisp, haze-free maritime photograph with high visibility',
            'a clear sharp sea or coastal photograph with distinct distant horizon and details',
            'a clean haze-free overcast or daylight maritime photo',
        ],
    ),
    'real_vs_synth_haze': (
        [
            'an authentic real-world camera photograph of natural sea fog and marine mist over the ocean',
            'a genuine natural foggy maritime scene captured by a real camera with realistic atmospheric scattering',
            'a real coastal haze photograph with natural atmospheric depth and soft horizon veil',
        ],
        [
            'a synthetic computer-generated hazy image with an artificial flat uniform gray overlay',
            'a fake digitally edited foggy photo with unnatural gray fog mask or flat contrast',
            'an artificially fogged synthetic rendering with uniform gray veil',
        ],
    ),
    'overcast_vs_sunny': (
        [
            'a maritime photograph under overcast, cloudy, or soft neutral diffused daylight with grey or pale sky',
            'a cloudy day at sea with muted soft lighting and no harsh sun glare',
        ],
        [
            'a bright sunny maritime photograph under harsh direct sunlight with vivid deep blue sky and strong sun glare',
            'a bright sunny sea photo with intense saturated blue sky',
        ],
    ),
}


def build_zero_leakage_real_hazy_split(pool_root: str):
    """Split clean-camera high_conf_real_hazy into locked cross-sea eval holdout vs prior-fit pool."""
    hazy_root = os.path.join(pool_root, 'curated_real_hazy/high_conf_real_hazy')
    holdout_paths = []
    fit_paths = []
    split_counts = {'holdout': {}, 'fit': {}}

    for src in sorted(os.listdir(hazy_root)):
        sd = os.path.join(hazy_root, src)
        if not os.path.isdir(sd) or src in WEB_WATERMARK_SOURCES:
            continue
        fns = sorted(fn for fn in os.listdir(sd) if os.path.splitext(fn)[1].lower() in IMG_EXTS)
        fulls = [os.path.join(sd, fn) for fn in fns]
        if src in HOLDOUT_WHOLE_SOURCES:
            holdout_paths.extend(fulls)
            split_counts['holdout'][src] = len(fulls)
        elif src in ('wutdet_partA', 'wsodd'):
            # Deterministic tail 10% (sorted by timestamp/filename -> scene-contiguous block!)
            n_hold = max(1, int(round(len(fulls) * 0.10)))
            hold = fulls[-n_hold:]
            fit = fulls[:-n_hold]
            holdout_paths.extend(hold)
            fit_paths.extend(fit)
            split_counts['holdout'][src] = len(hold)
            split_counts['fit'][src] = len(fit)
        else:
            # waterscenes_mini, owh_mixed_clear
            fit_paths.extend(fulls)
            split_counts['fit'][src] = len(fulls)

    # Also add OWI/train (1,858) to prior-fit pool (never to holdout)
    owi_train = sorted(glob.glob('/home/xieyuhang/Learn/BasicSR/datasets/OWI/train/*'))
    owi_train = [p for p in owi_train if os.path.splitext(p)[1].lower() in IMG_EXTS]
    fit_paths_with_owi = owi_train + fit_paths
    split_counts['fit']['OWI_train'] = len(owi_train)

    # Save manifests for permanent traceability
    man_dir = os.path.join(pool_root, 'manifests')
    os.makedirs(man_dir, exist_ok=True)
    with open(os.path.join(man_dir, 'real_hazy_eval_holdout.txt'), 'w', encoding='utf-8') as f:
        for p in sorted(holdout_paths):
            f.write(os.path.relpath(p, pool_root) + '\n')
    with open(os.path.join(man_dir, 'real_hazy_prior_fit.txt'), 'w', encoding='utf-8') as f:
        for p in sorted(fit_paths_with_owi):
            f.write(p + '\n')

    return fit_paths_with_owi, holdout_paths, split_counts


def compute_optical_metrics(rgb_u8: np.ndarray) -> dict:
    """Extract comprehensive maritime optical, spatial, vertical-profile, and frequency statistics."""
    h, w = rgb_u8.shape[:2]
    # Resize to consistent analysis resolution (max side 640) for comparable dark channel / FFT / HF
    scale = min(1.0, 640.0 / max(h, w))
    if scale < 1.0:
        img_u8 = cv2.resize(rgb_u8, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                            interpolation=cv2.INTER_AREA)
    else:
        img_u8 = rgb_u8

    img = img_u8.astype(np.float32) / 255.0
    ih, iw = img.shape[:2]
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    # Luminance & contrast
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    luma_mean = float(luma.mean())
    luma_std = float(luma.std())
    p05, p50, p95 = np.percentile(luma, [5, 50, 95])
    dyn_range = float(p95 - p05)

    # Saturation & spectral channel dispersion (005_sim2real key signal)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / (cmax + 1e-6)
    ch_disp = float((cmax - cmin).mean())
    img_bmr = float((b - r).mean())
    img_gmr = float((g - r).mean())
    sat_mean = float(sat.mean())
    sat_p90 = float(np.percentile(sat, 90))

    # Dark Channel (15x15 local min of min RGB)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dc = cv2.erode(cmin, k)
    dc_mean = float(dc.mean())
    dc_p50, dc_p90 = [float(x) for x in np.percentile(dc, [50, 90])]

    # Airlight estimation (He et al.: top 0.1% brightest DC pixels -> mean RGB of brightest among them)
    flat_dc = dc.reshape(-1)
    n_top = max(20, int(round(flat_dc.size * 0.002)))
    top_idx = np.argpartition(flat_dc, -n_top)[-n_top:]
    flat_luma = luma.reshape(-1)
    # Take brightest 50% of top-DC candidates (robust to small white boats/specular highlights)
    cand_luma = flat_luma[top_idx]
    keep = top_idx[cand_luma >= np.median(cand_luma)]
    flat_rgb = img.reshape(-1, 3)
    A_rgb = flat_rgb[keep].mean(axis=0)
    A_r, A_g, A_b = float(A_rgb[0]), float(A_rgb[1]), float(A_rgb[2])
    A_sum = A_r + A_g + A_b + 1e-6
    A_chrom_r = A_r / A_sum
    A_chrom_b = A_b / A_sum
    A_bmr = A_b - A_r
    A_gmr = A_g - A_r
    A_luma = float(0.299 * A_r + 0.587 * A_g + 0.114 * A_b)
    A_sat = float((max(A_r, A_g, A_b) - min(A_r, A_g, A_b)) / (max(A_r, A_g, A_b) + 1e-6))

    # Top-25% sky strip average color (auxiliary atmospheric veil chromaticity)
    sky_strip = img[:max(8, ih // 4), :, :]
    sky_bmr = float((sky_strip[:, :, 2] - sky_strip[:, :, 0]).mean())
    sky_luma = float(luma[:max(8, ih // 4), :].mean())

    # Vertical maritime profile (top 33%, mid horizon 33%, bottom near-water 33%)
    t1, t2 = ih // 3, (2 * ih) // 3
    dc_top = float(dc[:t1].mean())
    dc_mid = float(dc[t1:t2].mean())
    dc_bot = float(dc[t2:].mean())
    luma_top = float(luma[:t1].mean())
    luma_mid = float(luma[t1:t2].mean())
    luma_bot = float(luma[t2:].mean())
    std_mid = float(luma[t1:t2].std())
    std_bot = float(luma[t2:].std())

    # Spatial non-uniformity of haze veil (std of 8x8 pooled DC inside middle+lower water/horizon band)
    dc_8 = cv2.resize(dc[t1:, :], (8, 6), interpolation=cv2.INTER_AREA)
    dc_spatial_std = float(dc_8.std())
    # Horizontal non-uniformity along horizon strip
    dc_horiz_std = float(cv2.resize(dc[t1:t2, :], (12, 2), interpolation=cv2.INTER_AREA).std())

    # Radial FFT energy ratios (captures multiple-scattering mid/high-frequency attenuation!)
    g256 = cv2.resize(luma, (256, 256), interpolation=cv2.INTER_AREA)
    g256 = g256 - g256.mean()
    fmag = np.abs(np.fft.fftshift(np.fft.fft2(g256))) ** 2
    yy, xx = np.ogrid[-128:128, -128:128]
    rr = np.sqrt(xx * xx + yy * yy) / 128.0
    tot_e = float(fmag.sum()) + 1e-12
    fft_low = float(fmag[rr < 0.05].sum() / tot_e)
    fft_mid = float(fmag[(rr >= 0.05) & (rr < 0.22)].sum() / tot_e)
    fft_high = float(fmag[rr >= 0.22].sum() / tot_e)

    # Smooth-region high-frequency noise (5x5 high-pass on bottom-40% gradient pixels)
    lp5 = cv2.GaussianBlur(luma, (5, 5), 1.0)
    hf = np.abs(luma - lp5)
    gx = cv2.Sobel(lp5, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lp5, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    smooth_mask = gmag <= np.percentile(gmag, 40)
    smooth_hf = float(hf[smooth_mask].mean() * 1000.0) if smooth_mask.any() else 0.0

    # Unified 512px FADE fog density (exact same protocol as curation pipeline: pyfade.fade_array)
    f_scale = min(1.0, 512.0 / max(h, w))
    rgb_512 = cv2.resize(rgb_u8, (max(64, int(round(w * f_scale))), max(64, int(round(h * f_scale)))),
                         interpolation=cv2.INTER_AREA)
    try:
        fade_384 = float(pyfade.fade_array(rgb_512))
        if not np.isfinite(fade_384):
            fade_384 = -1.0
    except Exception:
        fade_384 = -1.0

    return {
        'fade_384': round(fade_384, 4),
        'A_r': round(A_r, 4),
        'A_g': round(A_g, 4),
        'A_b': round(A_b, 4),
        'A_chrom_r': round(A_chrom_r, 5),
        'A_chrom_b': round(A_chrom_b, 5),
        'A_b_minus_r': round(A_bmr, 4),
        'A_g_minus_r': round(A_gmr, 4),
        'A_luma': round(A_luma, 4),
        'A_sat': round(A_sat, 4),
        'sky_b_minus_r': round(sky_bmr, 4),
        'sky_luma': round(sky_luma, 4),
        'ch_dispersion': round(ch_disp, 4),
        'img_b_minus_r': round(img_bmr, 4),
        'img_g_minus_r': round(img_gmr, 4),
        'dc_mean': round(dc_mean, 4),
        'dc_p50': round(dc_p50, 4),
        'dc_p90': round(dc_p90, 4),
        'luma_mean': round(luma_mean, 4),
        'luma_std': round(luma_std, 4),
        'dyn_range': round(dyn_range, 4),
        'sat_mean': round(sat_mean, 4),
        'sat_p90': round(sat_p90, 4),
        'dc_top': round(dc_top, 4),
        'dc_mid': round(dc_mid, 4),
        'dc_bot': round(dc_bot, 4),
        'dc_mid_minus_bot': round(dc_mid - dc_bot, 4),
        'luma_top_minus_bot': round(luma_top - luma_bot, 4),
        'std_mid_over_bot': round(std_mid / (std_bot + 1e-4), 4),
        'dc_spatial_std': round(dc_spatial_std, 4),
        'dc_horiz_std': round(dc_horiz_std, 4),
        'fft_low_ratio': round(fft_low, 4),
        'fft_mid_ratio': round(fft_mid, 4),
        'fft_high_ratio': round(fft_high, 4),
        'smooth_hf': round(smooth_hf, 4),
    }


class ImgDataset(Dataset):
    def __init__(self, items):
        self.items = items  # list of (cohort, path)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        cohort, p = self.items[idx]
        bgr = cv2.imread(p)
        if bgr is None:
            return cohort, p, 0, np.zeros((224, 224, 3), dtype=np.uint8), '{}'
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        stats = compute_optical_metrics(rgb)
        r224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        return cohort, p, 1, r224, json.dumps(stats)


def sample_list(paths, max_n, seed=42):
    if len(paths) <= max_n:
        return list(paths)
    rng = random.Random(seed)
    cp = list(paths)
    rng.shuffle(cp)
    return sorted(cp[:max_n])


def sample_stratified_tierA(pool_root, max_n=600, seed=42):
    tA = os.path.join(pool_root, 'curated_clear/tierA_overcast_neutral')
    by_s = {}
    for src in sorted(os.listdir(tA)):
        if src in WEB_WATERMARK_SOURCES:
            continue
        sd = os.path.join(tA, src)
        if os.path.isdir(sd):
            ps = [os.path.join(sd, fn) for fn in sorted(os.listdir(sd)) if os.path.splitext(fn)[1].lower() in IMG_EXTS]
            if ps:
                by_s[src] = ps
    rng = random.Random(seed)
    for s in by_s:
        rng.shuffle(by_s[s])
    out = []
    keys = sorted(by_s.keys())
    idx = 0
    while len(out) < max_n and any(by_s.values()):
        s = keys[idx % len(keys)]
        if by_s[s]:
            out.append(by_s[s].pop())
        idx += 1
    return out


def compute_frechet_distance(embs_a: np.ndarray, embs_b: np.ndarray) -> float:
    """Fréchet Distance in CLIP-RN101 embedding space (exact Gaussian FID)."""
    from scipy.linalg import sqrtm
    a = embs_a.astype(np.float64)
    b = embs_b.astype(np.float64)
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    cov_a = np.cov(a, rowvar=False) + np.eye(a.shape[1]) * 1e-6
    cov_b = np.cov(b, rowvar=False) + np.eye(b.shape[1]) * 1e-6
    diff = mu_a - mu_b
    covmean = sqrtm(cov_a @ cov_b)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(cov_a + cov_b - 2.0 * covmean))


def compute_rbf_mmd(embs_a: np.ndarray, embs_b: np.ndarray, sigmas=(0.25, 0.5, 1.0, 2.0)) -> float:
    a = torch.from_numpy(embs_a.astype(np.float32))
    b = torch.from_numpy(embs_b.astype(np.float32))
    daa = torch.cdist(a, a, p=2).pow(2)
    dbb = torch.cdist(b, b, p=2).pow(2)
    dab = torch.cdist(a, b, p=2).pow(2)
    mmd = 0.0
    for s in sigmas:
        g = 1.0 / (2.0 * s * s)
        mmd += (torch.exp(-g * daa).mean() + torch.exp(-g * dbb).mean() - 2.0 * torch.exp(-g * dab).mean()).item()
    return float(mmd / len(sigmas))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool')
    ap.add_argument('--clip-root', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/clip')
    ap.add_argument('--out-dir', default='/home/xieyuhang/Learn/BasicSR/research/data_maritime_haze_synthesis')
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(os.path.join(args.out_dir, 'figures'), exist_ok=True)

    fit_paths, holdout_paths, split_counts = build_zero_leakage_real_hazy_split(args.pool_root)
    print(f'[split] Real Hazy Prior-Fit pool: {len(fit_paths)} | Locked Eval Holdout: {len(holdout_paths)}', flush=True)
    print(f'[split] Breakdown: {json.dumps(split_counts, ensure_ascii=False)}', flush=True)

    cohorts = {
        'Real_Fit': sample_list(fit_paths, 1200, seed=42),
        'Real_Holdout': holdout_paths,
        'OWH_RealTest': sorted(glob.glob('/home/xieyuhang/Learn/BasicSR/datasets/OWH/real-test/*')),
        'Old_OWH_Dense': sample_list(sorted(glob.glob('/home/xieyuhang/Learn/BasicSR/datasets/OWH/Dense/test/hazy/*')), 400, seed=42),
        'Old_OWH_Moderate': sample_list(sorted(glob.glob('/home/xieyuhang/Learn/BasicSR/datasets/OWH/Moderate/test/hazy/*')), 400, seed=42),
        'Old_OWH_Mist': sample_list(sorted(glob.glob('/home/xieyuhang/Learn/BasicSR/datasets/OWH/Mist/test/hazy/*')), 400, seed=42),
        'Clear_TierA': sample_stratified_tierA(args.pool_root, max_n=600, seed=42),
    }
    items = []
    for cname, ps in cohorts.items():
        ps = [p for p in ps if os.path.splitext(p)[1].lower() in IMG_EXTS]
        print(f'  cohort {cname:18s}: {len(ps):5d} images', flush=True)
        for p in ps:
            items.append((cname, p))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    clip_model, _ = clip.load('RN101', device=device, download_root=args.clip_root)
    clip_model.eval().float()
    cmean = CLIP_MEAN.to(device)
    cstd = CLIP_STD.to(device)

    # Pre-encode prompt axes
    prompt_vecs = {}
    with torch.no_grad():
        for axis, (pos_t, neg_t) in CLIP_PROMPTS.items():
            pf = F.normalize(clip_model.encode_text(clip.tokenize(pos_t).to(device)).float(), dim=-1).mean(dim=0, keepdim=True)
            nf = F.normalize(clip_model.encode_text(clip.tokenize(neg_t).to(device)).float(), dim=-1).mean(dim=0, keepdim=True)
            prompt_vecs[axis] = (F.normalize(pf, dim=-1), F.normalize(nf, dim=-1))

    ds = ImgDataset(items)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=10)

    records = []
    embs_by_cohort = defaultdict(list)
    with torch.no_grad():
        for cnames, paths, oks, imgs, stats_js in dl:
            t = imgs.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
            t = (t - cmean) / cstd
            feat = F.normalize(clip_model.encode_image(t).float(), dim=-1)
            scores = {}
            for axis, (pf, nf) in prompt_vecs.items():
                sp = (feat @ pf.t()).squeeze(1) * 15.0
                sn = (feat @ nf.t()).squeeze(1) * 15.0
                scores[axis] = torch.softmax(torch.stack([sp, sn], dim=1), dim=1)[:, 0].cpu().numpy()
            feat_np = feat.cpu().numpy().astype(np.float32)

            for i in range(len(paths)):
                if int(oks[i]) != 1:
                    continue
                st = json.loads(stats_js[i])
                st['cohort'] = cnames[i]
                st['path'] = paths[i]
                st['p_hazy_zs'] = round(float(scores['hazy_zs'][i]), 4)
                st['p_real_vs_synth_haze'] = round(float(scores['real_vs_synth_haze'][i]), 4)
                st['p_overcast_vs_sunny'] = round(float(scores['overcast_vs_sunny'][i]), 4)
                records.append(st)
                embs_by_cohort[cnames[i]].append(feat_np[i])

    embs_by_cohort = {k: np.stack(v, axis=0) for k, v in embs_by_cohort.items()}

    # Save raw CSV & cached real reference embeddings (for synthesis evaluation!)
    raw_csv = os.path.join(args.out_dir, 'domain_stats_raw.csv')
    fields = ['cohort', 'path'] + [k for k in records[0].keys() if k not in ('cohort', 'path')]
    with open(raw_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)

    np.savez_compressed(
        os.path.join(args.out_dir, 'real_ref_clip_rn101.npz'),
        Real_Fit=embs_by_cohort['Real_Fit'].astype(np.float16),
        Real_Holdout=embs_by_cohort['Real_Holdout'].astype(np.float16),
        OWH_RealTest=embs_by_cohort['OWH_RealTest'].astype(np.float16),
        Old_OWH_Dense=embs_by_cohort['Old_OWH_Dense'].astype(np.float16),
        Old_OWH_Moderate=embs_by_cohort['Old_OWH_Moderate'].astype(np.float16),
        Old_OWH_Mist=embs_by_cohort['Old_OWH_Mist'].astype(np.float16),
        Clear_TierA=embs_by_cohort['Clear_TierA'].astype(np.float16),
    )

    # Summarize per cohort + CLIP Fréchet Distance / MMD to Real_Holdout & OWH_RealTest
    key_cols = [
        'fade_384', 'A_luma', 'A_b_minus_r', 'A_g_minus_r', 'A_chrom_r', 'A_chrom_b', 'A_sat',
        'ch_dispersion', 'img_b_minus_r', 'dc_mean', 'luma_mean', 'luma_std', 'dyn_range',
        'sat_mean', 'dc_mid_minus_bot', 'dc_spatial_std', 'fft_low_ratio', 'fft_mid_ratio',
        'fft_high_ratio', 'smooth_hf', 'p_hazy_zs', 'p_real_vs_synth_haze', 'p_overcast_vs_sunny',
    ]
    by_c = defaultdict(list)
    for r in records:
        by_c[r['cohort']].append(r)

    summary = {'split_counts': split_counts, 'cohorts': {}}
    print('\n=== OPTICAL & MULTI-MODAL DOMAIN COMPARISON ===')
    hdr = f"{'Cohort':18s} | {'N':>4s} | {'FADE':>5s} | {'A_lum':>5s} | {'A_B-R':>6s} | {'ChDis':>5s} | {'DC':>5s} | {'LStd':>5s} | {'SpStd':>5s} | {'pHazy':>5s} | {'pReal':>5s} | {'FID->Hold':>9s} | {'MMD->Hold':>9s}"
    print(hdr)
    print('-' * len(hdr))
    for cname in cohorts.keys():
        rs = by_c[cname]
        c_stat = {'count': len(rs), 'metrics': {}}
        for col in key_cols:
            vals = np.array([float(r[col]) for r in rs if float(r[col]) >= -0.9], dtype=np.float64)
            c_stat['metrics'][col] = {
                'mean': round(float(vals.mean()), 4),
                'std': round(float(vals.std()), 4),
                'p10': round(float(np.percentile(vals, 10)), 4),
                'p25': round(float(np.percentile(vals, 25)), 4),
                'p50': round(float(np.percentile(vals, 50)), 4),
                'p75': round(float(np.percentile(vals, 75)), 4),
                'p90': round(float(np.percentile(vals, 90)), 4),
            }
        fid_h = compute_frechet_distance(embs_by_cohort[cname], embs_by_cohort['Real_Holdout'])
        mmd_h = compute_rbf_mmd(embs_by_cohort[cname], embs_by_cohort['Real_Holdout'])
        fid_rt = compute_frechet_distance(embs_by_cohort[cname], embs_by_cohort['OWH_RealTest'])
        mmd_rt = compute_rbf_mmd(embs_by_cohort[cname], embs_by_cohort['OWH_RealTest'])
        c_stat['clip_fid_to_Real_Holdout'] = round(fid_h, 5)
        c_stat['clip_mmd_to_Real_Holdout'] = round(mmd_h, 5)
        c_stat['clip_fid_to_OWH_RealTest'] = round(fid_rt, 5)
        c_stat['clip_mmd_to_OWH_RealTest'] = round(mmd_rt, 5)
        summary['cohorts'][cname] = c_stat
        m = c_stat['metrics']
        print(f"{cname:18s} | {len(rs):4d} | {m['fade_384']['p50']:5.2f} | {m['A_luma']['p50']:5.3f} | "
              f"{m['A_b_minus_r']['mean']:+6.4f} | {m['ch_dispersion']['mean']:5.4f} | {m['dc_mean']['p50']:5.3f} | "
              f"{m['luma_std']['p50']:5.3f} | {m['dc_spatial_std']['p50']:5.3f} | "
              f"{m['p_hazy_zs']['p50']:5.3f} | {m['p_real_vs_synth_haze']['p50']:5.3f} | {fid_h:9.4f} | {mmd_h:9.5f}")

    with open(os.path.join(args.out_dir, 'domain_stats_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Fit empirical Real Maritime Haze Priors STRICTLY from Real_Fit (zero holdout/real-test leakage!)
    fit_rows = by_c['Real_Fit']
    airlight_bank = [
        [float(r['A_r']), float(r['A_g']), float(r['A_b']), float(r['fade_384']), float(r['ch_dispersion'])]
        for r in fit_rows if 0.55 <= float(r['A_luma']) <= 0.99 and float(r['fade_384']) >= 1.2
    ]
    priors = {
        'fit_source': 'OWI/train + high_conf_real_hazy (fit fold only; zero overlap with Real_Holdout or OWH/real-test)',
        'n_fit_samples': len(fit_rows),
        'n_airlight_bank': len(airlight_bank),
        'quantiles': summary['cohorts']['Real_Fit']['metrics'],
        'airlight_bank_rgb_fade_disp': airlight_bank,
    }
    with open(os.path.join(args.out_dir, 'real_haze_priors.json'), 'w', encoding='utf-8') as f:
        json.dump(priors, f, indent=2, ensure_ascii=False)

    # Generate publication-grade 6-panel comparison figure
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=160)
    palette = {
        'Real_Fit': ('#1f77b4', 2.4, '-'),
        'Real_Holdout': ('#0d3b66', 2.2, '--'),
        'OWH_RealTest': ('#2ca02c', 2.2, '-.'),
        'Old_OWH_Dense': ('#d62728', 1.8, ':'),
        'Old_OWH_Moderate': ('#ff7f0e', 1.8, ':'),
        'Old_OWH_Mist': ('#9467bd', 1.6, ':'),
        'Clear_TierA': ('#7f7f7f', 1.6, '-'),
    }

    def plot_hist(ax, col, xlabel, xlim):
        bins = np.linspace(xlim[0], xlim[1], 36)
        for cname, (colr, lw, ls) in palette.items():
            vals = np.array([float(r[col]) for r in by_c[cname] if xlim[0] <= float(r[col]) <= xlim[1]])
            if len(vals) > 5:
                hist, edges = np.histogram(vals, bins=bins, density=True)
                centers = 0.5 * (edges[:-1] + edges[1:])
                ax.plot(centers, hist, label=cname, color=colr, lw=lw, ls=ls)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel('Density', fontsize=9)
        ax.grid(alpha=0.25)

    plot_hist(axes[0, 0], 'fade_384', 'FADE_384 Fog Density (Higher = Denser Haze)', (0.0, 7.5))
    axes[0, 0].set_title('(a) Perceptual Fog Density (FADE_384)')

    # Panel (b): Airlight chromaticity scatter (r, b) showing real blue-spread vs old OWH neutral point!
    ax = axes[0, 1]
    for cname, mk, al, sz in [
        ('Real_Fit', 'o', 0.25, 14),
        ('OWH_RealTest', '^', 0.35, 16),
        ('Old_OWH_Dense', 's', 0.45, 14),
        ('Old_OWH_Moderate', 'x', 0.45, 16),
    ]:
        xr = [float(r['A_chrom_r']) for r in by_c[cname]]
        xb = [float(r['A_chrom_b']) for r in by_c[cname]]
        ax.scatter(xr, xb, label=cname, color=palette[cname][0], alpha=al, s=sz, marker=mk)
    ax.axvline(1/3, color='k', ls='--', lw=0.8, alpha=0.5)
    ax.axhline(1/3, color='k', ls='--', lw=0.8, alpha=0.5)
    ax.set_xlim(0.28, 0.37)
    ax.set_ylim(0.30, 0.40)
    ax.set_xlabel('Airlight Chromaticity r = A_R / (A_R+A_G+A_B)')
    ax.set_ylabel('Airlight Chromaticity b = A_B / (A_R+A_G+A_B)')
    ax.set_title('(b) Airlight Chromaticity: Real Blue Spread vs Old Neutral')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc='upper right')

    plot_hist(axes[0, 2], 'ch_dispersion', 'Inter-Channel Dispersion mean(max-min RGB)', (0.0, 0.16))
    axes[0, 2].set_title('(c) Spectral Channel Dispersion (005 Key Signal)')

    plot_hist(axes[1, 0], 'dc_mean', 'Dark Channel Mean (15x15)', (0.0, 0.90))
    axes[1, 0].set_title('(d) Dark Channel Distribution')

    plot_hist(axes[1, 1], 'luma_std', 'Luminance Contrast Std', (0.0, 0.32))
    axes[1, 1].set_title('(e) Global Contrast Attenuation')

    plot_hist(axes[1, 2], 'p_real_vs_synth_haze', 'CLIP-RN101 P(Real Natural Haze vs Synthetic)', (0.0, 1.0))
    axes[1, 2].set_title('(f) CLIP Multi-Modal Real-Haze Score')

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=7, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_fig = os.path.join(args.out_dir, 'figures/01_real_vs_old_owh_statistics.png')
    fig.savefig(out_fig)
    plt.close(fig)

    print(f'[done] Saved priors, stats & figure -> {out_fig} in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
