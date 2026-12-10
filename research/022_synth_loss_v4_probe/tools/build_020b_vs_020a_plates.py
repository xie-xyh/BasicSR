#!/usr/bin/env python3
"""Build global + 1:1 native-pixel visual comparison plates for 020b_80k vs 020a_100k vs hazy."""
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
EVAL_DIR = REPO / 'research/022_synth_loss_v4_probe/eval_hust_020b'
VIS_DIR = EVAL_DIR / 'vis'
PLATE_DIR = EVAL_DIR / 'plates'


def load_csv_map(arm: str, split: str):
    p = EVAL_DIR / f'{arm}__{split}.csv'
    out = {}
    with open(p, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            out[r['name']] = r
    return out


def put_banner(im: np.ndarray, text: str, bg=(18, 24, 32)):
    h, w = im.shape[:2]
    bar_h = 28
    bar = np.full((bar_h, w, 3), bg, dtype=np.uint8)
    cv2.putText(bar, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 252), 1, cv2.LINE_AA)
    return np.vstack([bar, im])


def resize_fit(im: np.ndarray, tw=520, th=320):
    h, w = im.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    canvas = np.full((th, tw, 3), 12, dtype=np.uint8)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return canvas


def smart_crop_1to1(ref_im: np.ndarray, crop_w=380, crop_h=280):
    """Find highest-detail (Sobel energy) crop coordinates in middle-lower 75% (ships/horizon/water)."""
    h, w = ref_im.shape[:2]
    cw = min(crop_w, w)
    ch = min(crop_h, h)
    if h <= ch and w <= cw:
        return 0, 0, cw, ch
    gray = cv2.cvtColor(ref_im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    best_score = -1.0
    best = (0, 0)
    y_lo = int(0.15 * max(0, h - ch))
    for y in range(y_lo, max(y_lo + 1, h - ch + 1), max(16, (h - ch) // 6 or 1)):
        for x in range(0, max(1, w - cw + 1), max(16, (w - cw) // 6 or 1)):
            sc = float(mag[y:y + ch, x:x + cw].mean())
            if sc > best_score:
                best_score = sc
                best = (y, x)
    return best[0], best[1], cw, ch


def build_grid(rows_imgs, pad=6):
    # Ensure equal width per column & height per row
    grid_rows = []
    for r in rows_imgs:
        max_h = max(im.shape[0] for im in r)
        padded = []
        for im in r:
            if im.shape[0] < max_h:
                im = cv2.copyMakeBorder(im, 0, max_h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(12, 12, 12))
            padded.append(im)
        sep = np.full((max_h, pad, 3), 12, dtype=np.uint8)
        row_cat = padded[0]
        for im in padded[1:]:
            row_cat = np.hstack([row_cat, sep, im])
        grid_rows.append(row_cat)
    max_w = max(r.shape[1] for r in grid_rows)
    out = []
    for r in grid_rows:
        if r.shape[1] < max_w:
            r = cv2.copyMakeBorder(r, 0, 0, 0, max_w - r.shape[1], cv2.BORDER_CONSTANT, value=(12, 12, 12))
        out.append(r)
    hsep = np.full((pad, max_w, 3), 12, dtype=np.uint8)
    final = out[0]
    for r in out[1:]:
        final = np.vstack([final, hsep, r])
    return final


def make_nr_plates(split: str, names: list, out_prefix: str):
    arms = [('hazy', 'Hazy'), ('020a_100k', '020a_100k (Old M6+4L)'), ('020b_80k', '020b_80k (New M6.1+2L)')]
    csvs = {a: load_csv_map(a, split) for a, _ in arms}
    g_rows, c_rows = [], []
    for nm in names:
        ims = {}
        for a, _ in arms:
            stem = os.path.splitext(nm)[0]
            p = VIS_DIR / a / split / f'{stem}.png'
            ims[a] = cv2.imread(str(p), cv2.IMREAD_COLOR)
            assert ims[a] is not None, f'Missing {p}'
        y0, x0, cw, ch = smart_crop_1to1(ims['020b_80k'], 420, 280)
        gr, cr = [], []
        for a, lbl in arms:
            row = csvs[a][nm]
            tag = f"{lbl} | F={float(row['fade']):.2f} N={float(row['niqe']):.2f} M={float(row['musiq']):.1f} sHF={float(row['smooth_hf']):.2f}"
            if a == 'hazy':
                tag = f"{nm[:26]} | F={float(row['fade']):.2f} N={float(row['niqe']):.2f}"
            gr.append(put_banner(resize_fit(ims[a], 500, 300), tag))
            crop = ims[a][y0:y0 + ch, x0:x0 + cw]
            if crop.shape[1] < 420 or crop.shape[0] < 280:
                crop = resize_fit(crop, 420, 280)
            cr.append(put_banner(crop, f"1:1 {lbl} | F={float(row['fade']):.2f} dBR={float(row['sky_b_minus_r_delta']):+.3f}"))
        g_rows.append(gr)
        c_rows.append(cr)
    cv2.imwrite(str(PLATE_DIR / f'{out_prefix}_global.jpg'), build_grid(g_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite(str(PLATE_DIR / f'{out_prefix}_1to1.png'), build_grid(c_rows))
    print(f'[PLATE] Wrote {out_prefix}_global.jpg & _1to1.png ({len(names)} scenes)')


def make_syn_plates(split: str, out_prefix: str):
    arms = [('hazy', 'M6.1 Input'), ('020a_100k', '020a_100k'), ('020b_80k', '020b_80k')]
    csvs = {a: load_csv_map(a, split) for a, _ in arms}
    # Pick 6 representative scenes: 2 heavy_whiteout, 2 dense/moderate, 1 near_clear, 1 is_identity
    params = {}
    with open(REPO / 'datasets/MaritimeHazeV2/manifests/synthetic_test_m61_params.jsonl') as f:
        for ln in f:
            j = json.loads(ln)
            nm = j['flat_name']
            params[nm] = j
    by_reg = {'heavy_whiteout': [], 'dense_seafog': [], 'moderate_haze': [], 'near_clear': [], 'identity': []}
    for nm, j in params.items():
        if nm not in csvs['020b_80k']:
            continue
        if j.get('is_identity') == 1:
            by_reg['identity'].append(nm)
        elif j.get('regime') == 'near_clear_guard':
            by_reg['near_clear'].append(nm)
        elif j.get('regime') in by_reg:
            by_reg[j['regime']].append(nm)
    picks = []
    for k, cnt in [('heavy_whiteout', 2), ('dense_seafog', 1), ('moderate_haze', 1), ('near_clear', 1), ('identity', 1)]:
        arr = sorted(by_reg[k])
        if arr:
            step = max(1, len(arr) // (cnt + 1))
            picks.extend(arr[step:step * (cnt + 1):step][:cnt])
    g_rows, c_rows = [], []
    for nm in picks[:6]:
        j = params[nm]
        reg = 'IDENTITY(Clear)' if j.get('is_identity') == 1 else j.get('regime', '')
        gt_im = cv2.imread(str(REPO / 'datasets/MaritimeHazeV2/synthetic/test/gt' / nm), cv2.IMREAD_COLOR)
        stem = os.path.splitext(nm)[0]
        ims = {a: cv2.imread(str(VIS_DIR / a / split / f'{stem}.png'), cv2.IMREAD_COLOR) for a, _ in arms}
        for a in ims:
            assert ims[a] is not None, f'Missing vis for {a} {stem}'
        ims['gt'] = gt_im
        y0, x0, cw, ch = smart_crop_1to1(gt_im, 360, 240)
        gr, cr = [], []
        for a, lbl in arms + [('gt', 'GT Clear')]:
            if a == 'gt':
                tag = f"GT Clear | {reg}"
                ctag = f"1:1 GT | {reg}"
            else:
                row = csvs[a][nm]
                ps = float(row['psnr'])
                ss = float(row['ssim'])
                ps_s = 'inf' if not np.isfinite(ps) else f'{ps:.2f}dB'
                tag = f"{lbl} | {ps_s} / {ss:.3f}"
                ctag = f"1:1 {lbl} | {ps_s}"
            gr.append(put_banner(resize_fit(ims[a], 420, 260), tag))
            crop = ims[a][y0:y0 + ch, x0:x0 + cw]
            if crop.shape[1] < 360 or crop.shape[0] < 240:
                crop = resize_fit(crop, 360, 240)
            cr.append(put_banner(crop, ctag))
        g_rows.append(gr)
        c_rows.append(cr)
    cv2.imwrite(str(PLATE_DIR / f'{out_prefix}_global.jpg'), build_grid(g_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite(str(PLATE_DIR / f'{out_prefix}_1to1.png'), build_grid(c_rows))
    print(f'[PLATE] Wrote {out_prefix}_global.jpg & _1to1.png ({len(picks[:6])} scenes)')


def main():
    PLATE_DIR.mkdir(parents=True, exist_ok=True)
    # 1. MaritimeRealHazy/test: pick 1 high-FADE scene from each of 6 key sources
    m_hazy = load_csv_map('hazy', 'real_test')
    by_src = {}
    for nm, r in m_hazy.items():
        by_src.setdefault(r['source'], []).append((float(r['fade']), nm))
    real_picks = []
    for src in ['foggy_shipinsseg_realfog', 'wutdet_partA', 'wsodd', 'owh_accv2020_hazy', 'owh_mixed_clear', 'small_shipinsseg']:
        if src in by_src:
            arr = sorted(by_src[src], reverse=True)
            # Pick ~30th percentile from top (clearly foggy, not broken extreme)
            idx = min(len(arr) - 1, max(0, len(arr) // 4))
            real_picks.append(arr[idx][1])
    make_nr_plates('real_test', real_picks, 'P01_real_test')

    # 2. OWH/real-test: exact iconic 6 scenes from Probe 022
    m_owh = load_csv_map('hazy', 'owh_real_test')
    owh_targets = ['013', '187', '387', '396', '419', '446']
    owh_picks = [t for t in owh_targets if t in m_owh]
    if len(owh_picks) < 6:
        owh_picks = sorted(m_owh.keys())[:6]
    make_nr_plates('owh_real_test', owh_picks, 'P02_owh_test')

    # 3. syn_test_m61
    make_syn_plates('syn_test_m61', 'P03_syn_m61')


if __name__ == '__main__':
    main()
