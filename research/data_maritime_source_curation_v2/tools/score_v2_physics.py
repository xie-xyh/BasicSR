#!/usr/bin/env python3
"""Fast Multi-Process CPU V2 Objective Physics, Solid-Bar, Color-Cast, Glare & Lens-Smudge Scorer.

Runs across ALL resolution-eligible images (min_side >= 448, ar in [0.85, 2.75], RGB) in ~2-3 min.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Tuple

import cv2
import numpy as np


def _init_worker():
    cv2.setNumThreads(1)


def detect_solid_bars(gray_u8: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Detect consecutive near-constant black/white/solid telemetry strips on all 4 sides + white corner triangles."""
    h, w = gray_u8.shape
    max_h = max(2, int(h * 0.25))
    max_w = max(2, int(w * 0.25))

    def scan_rows(start, step, limit):
        cnt = 0
        for k in range(limit):
            row = gray_u8[start + k * step, :]
            std = float(row.std())
            mean = float(row.mean())
            # Strict solid black/white letterbox (std < 2.2) OR black CCTV telemetry HUD bar
            dark_frac = float((row < 32).mean())
            if (std < 2.2 and (mean < 14 or mean > 251)) or (dark_frac > 0.72 and float(np.median(row)) < 20):
                cnt += 1
            else:
                break
        return cnt / float(h)

    def scan_cols(start, step, limit):
        cnt = 0
        for k in range(limit):
            col = gray_u8[:, start + k * step]
            std = float(col.std())
            mean = float(col.mean())
            dark_frac = float((col < 28).mean())
            if (std < 2.2 and (mean < 14 or mean > 251)) or (dark_frac > 0.85 and float(np.median(col)) < 18):
                cnt += 1
            else:
                break
        return cnt / float(w)

    top_bar = scan_rows(0, 1, max_h)
    bot_bar = scan_rows(h - 1, -1, max_h)
    left_bar = scan_cols(0, 1, max_w)
    right_bar = scan_cols(w - 1, -1, max_w)

    ch, cw = max(4, int(h * 0.04)), max(4, int(w * 0.04))
    corners = [
        gray_u8[:ch, :cw],
        gray_u8[:ch, w - cw:],
        gray_u8[h - ch:, :cw],
        gray_u8[h - ch:, w - cw:],
    ]
    corner_white_frac = float(np.mean([(c > 250).mean() for c in corners]))
    return top_bar, bot_bar, left_bar, right_bar, corner_white_frac


def analyze_physics_one(task):
    idx, row = task
    abs_path = row['abs_path']
    rec = {
        'source': row['source'],
        'rel_path': row['rel_path'],
        'abs_path': abs_path,
        'phys_ok': 0,
    }
    try:
        bgr = cv2.imread(abs_path)
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            return idx, rec
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        sc512 = min(1.0, 512.0 / float(max(h, w)))
        rgb_s = cv2.resize(rgb, (max(32, int(round(w * sc512))), max(32, int(round(h * sc512)))),
                           interpolation=cv2.INTER_AREA) if sc512 < 1.0 else rgb
        sh, sw = rgb_s.shape[:2]
        img = rgb_s.astype(np.float32) / 255.0
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        gray_u8 = np.clip(np.round(luma * 255.0), 0, 255).astype(np.uint8)

        # 1. Per-side solid bars & white corner triangles
        top_bar, bot_bar, left_bar, right_bar, corner_white = detect_solid_bars(gray_u8)

        # 2. Color-cast, monochrome/B&W & filter forensics
        ch_diff_255 = (rgb_s.max(axis=2).astype(np.float32) - rgb_s.min(axis=2).astype(np.float32))
        rgb_ch_diff_mean = float(ch_diff_255.mean())
        rgb_ch_diff_p95 = float(np.percentile(ch_diff_255, 95))
        green_cast_idx = float((g - 0.5 * (r + b)).mean())
        lab = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_a_mean = float(lab[:, :, 1].mean() - 128.0)
        lab_b_mean = float(lab[:, :, 2].mean() - 128.0)

        # 3. Harsh sunlight, specular water glint & hard shadow contrast
        lp9 = cv2.GaussianBlur(luma, (9, 9), 2.0)
        water_luma = luma[sh // 2:, :]
        water_hp = water_luma - lp9[sh // 2:, :]
        water_glint_frac = float(((water_luma > 0.88) & (water_hp > 0.05)).mean())
        sky_luma = luma[:max(4, int(sh * 0.30)), :]
        sky_bright_frac = float((sky_luma > 0.92).mean())
        mid_dark_frac = float((luma[int(sh * 0.25):int(sh * 0.85), :] < 0.08).mean())
        q05, q95 = np.percentile(luma, [5, 95])
        harsh_contrast_idx = float((q95 - q05) * (mid_dark_frac + float((luma > 0.95).mean())))

        # 4. Localized lens-smudge / blur asymmetry + synthetic-fog forensics
        lap = np.abs(cv2.Laplacian(luma, cv2.CV_32F))
        t_top = int(sh * 0.30)
        t_bot = int(sh * 0.70)
        bw8 = max(4, sw // 8)
        mid_sharp_blocks = []
        for c in range(8):
            blk = lap[t_top:t_bot, c * bw8:(c + 1) * bw8]
            if blk.size > 16:
                mid_sharp_blocks.append(float(np.percentile(blk, 90)))
        sharp_mid_p80 = float(np.percentile(mid_sharp_blocks, 80)) if mid_sharp_blocks else 0.0
        sharp_mid_p20 = float(np.percentile(mid_sharp_blocks, 20)) if mid_sharp_blocks else 0.0
        sharp_mid_cv = float(np.std(mid_sharp_blocks) / (np.mean(mid_sharp_blocks) + 1e-6)) if mid_sharp_blocks else 0.0
        bot_sharp_blocks = []
        for c in range(8):
            blk = lap[t_bot:, c * bw8:(c + 1) * bw8]
            if blk.size > 16:
                bot_sharp_blocks.append(float(np.percentile(blk, 90)))
        sharp_bot_p80 = float(np.percentile(bot_sharp_blocks, 80)) if bot_sharp_blocks else 0.0
        sharp_mid_to_bot = float(sharp_mid_p80 / (sharp_bot_p80 + 1e-5))

        lp5 = cv2.GaussianBlur(luma, (5, 5), 1.0)
        hf = np.abs(luma - lp5)
        gx = cv2.Sobel(lp5, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lp5, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        sm = gmag <= np.percentile(gmag, 40)
        smooth_hf = float(hf[sm].mean() * 1000.0) if sm.any() else 0.0

        cmin = np.minimum(np.minimum(r, g), b)
        dc = cv2.erode(cmin, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        flat_dc = dc.reshape(-1)
        n_top = max(20, int(round(flat_dc.size * 0.002)))
        top_idx = np.argpartition(flat_dc, -n_top)[-n_top:]
        flat_luma = luma.reshape(-1)
        keep = top_idx[flat_luma[top_idx] >= np.median(flat_luma[top_idx])]
        A_rgb = img.reshape(-1, 3)[keep].mean(axis=0)
        airlight_luma = float(0.299 * A_rgb[0] + 0.587 * A_rgb[1] + 0.114 * A_rgb[2])
        airlight_bmr = float(A_rgb[2] - A_rgb[0])

        rec.update({
            'phys_ok': 1,
            'top_bar_frac': round(top_bar, 4),
            'bot_bar_frac': round(bot_bar, 4),
            'left_bar_frac': round(left_bar, 4),
            'right_bar_frac': round(right_bar, 4),
            'corner_white_frac': round(corner_white, 4),
            'rgb_ch_diff_mean': round(rgb_ch_diff_mean, 3),
            'rgb_ch_diff_p95': round(rgb_ch_diff_p95, 3),
            'green_cast_idx': round(green_cast_idx, 4),
            'lab_a_mean': round(lab_a_mean, 3),
            'lab_b_mean': round(lab_b_mean, 3),
            'water_glint_frac': round(water_glint_frac, 5),
            'sky_bright_frac': round(sky_bright_frac, 4),
            'mid_dark_frac': round(mid_dark_frac, 4),
            'harsh_contrast_idx': round(harsh_contrast_idx, 4),
            'sharp_mid_p80': round(sharp_mid_p80, 5),
            'sharp_mid_p20': round(sharp_mid_p20, 5),
            'sharp_mid_cv': round(sharp_mid_cv, 4),
            'sharp_bot_p80': round(sharp_bot_p80, 5),
            'sharp_mid_to_bot': round(sharp_mid_to_bot, 4),
            'smooth_hf': round(smooth_hf, 3),
            'airlight_luma': round(airlight_luma, 4),
            'airlight_bmr': round(airlight_bmr, 4),
        })
        return idx, rec
    except Exception:
        return idx, rec


def is_eligible_v2(row: dict, min_side: int = 448, min_ar: float = 0.85, max_ar: float = 2.75) -> bool:
    if str(row.get('readable', '0')) != '1':
        return False
    try:
        ms = int(float(row.get('min_side') or 0))
        ar = float(row.get('aspect_ratio') or 0.0)
    except Exception:
        return False
    if ms < min_side or ar < min_ar or ar > max_ar:
        return False
    src = row.get('source', '')
    rel_l = row.get('rel_path', '').replace('\\', '/').lower()
    if src == 'multiaqua_sample' and ('stereo_front_left' in rel_l or 'polarization_camera' in rel_l):
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v1-audit-csv', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/manifests/all_images_audit.csv')
    ap.add_argument('--out-csv', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/manifests/v2_physics.csv')
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.v1_audit_csv, 'r', encoding='utf-8') as f:
        all_rows = list(csv.DictReader(f))
    elig = [r for r in all_rows if is_eligible_v2(r)]
    print(f'[v2_physics] Scoring {len(elig)} eligible images across {args.workers} workers...', flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        for done, (idx, rec) in enumerate(pool.map(analyze_physics_one, enumerate(elig), chunksize=32), 1):
            results.append((idx, rec))
            if done % 10000 == 0 or done == len(elig):
                dt = time.time() - t0
                print(f'[v2_physics] {done}/{len(elig)} ({100*done/len(elig):.1f}%) | {done/max(dt,1e-6):.1f} img/s', flush=True)

    results.sort(key=lambda x: x[0])
    out_recs = [r for _, r in results]
    fieldnames = list(out_recs[0].keys())
    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_recs)
    print(f'[v2_physics] SAVED {len(out_recs)} rows -> {args.out_csv} ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
