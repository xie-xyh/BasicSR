#!/usr/bin/env python3
"""Build 6-column global + 1:1 native-pixel visual comparison plates for Exp C Stage-2 LoRA probes:
Hazy | 020b_80k | P1 (016d 3c ctrl) | P2 (016e 2c pure diff H2C) | P3 (ZS 2c diff H2C+QA) | P4 (016e 2c CE+diff H2C).
"""
import csv
import os
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
EVAL_023 = REPO / 'research/023_stage2_lora_hust/eval'
EVAL_020B = REPO / 'research/022_synth_loss_v4_probe/eval_hust_020b'
PLATE_DIR = EVAL_023 / 'plates'


def load_csv_map(eval_dir: Path, arm: str, split: str):
    p = eval_dir / f'{arm}__{split}.csv'
    out = {}
    with open(p, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            out[r['name']] = r
    return out


def put_banner(im: np.ndarray, text: str, bg=(18, 24, 32)):
    h, w = im.shape[:2]
    bar = np.full((26, w, 3), bg, dtype=np.uint8)
    cv2.putText(bar, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 245, 252), 1, cv2.LINE_AA)
    return np.vstack([bar, im])


def resize_fit(im: np.ndarray, tw=380, th=240):
    h, w = im.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    canvas = np.full((th, tw, 3), 12, dtype=np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return canvas


def smart_crop_1to1(ref_im: np.ndarray, crop_w=300, crop_h=220):
    h, w = ref_im.shape[:2]
    cw, ch = min(crop_w, w), min(crop_h, h)
    if h <= ch and w <= cw:
        return 0, 0, cw, ch
    gray = cv2.cvtColor(ref_im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    best_sc, best = -1.0, (0, 0)
    y_lo = int(0.15 * max(0, h - ch))
    for y in range(y_lo, max(y_lo + 1, h - ch + 1), max(16, (h - ch) // 6 or 1)):
        for x in range(0, max(1, w - cw + 1), max(16, (w - cw) // 6 or 1)):
            sc = float(mag[y:y + ch, x:x + cw].mean())
            if sc > best_sc:
                best_sc, best = sc, (y, x)
    return best[0], best[1], cw, ch


def build_grid(rows_imgs, pad=5):
    grid_rows = []
    for r in rows_imgs:
        max_h = max(im.shape[0] for im in r)
        padded = [
            cv2.copyMakeBorder(im, 0, max_h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(12, 12, 12))
            if im.shape[0] < max_h else im for im in r
        ]
        sep = np.full((max_h, pad, 3), 12, dtype=np.uint8)
        row_cat = padded[0]
        for im in padded[1:]:
            row_cat = np.hstack([row_cat, sep, im])
        grid_rows.append(row_cat)
    max_w = max(r.shape[1] for r in grid_rows)
    out = [
        cv2.copyMakeBorder(r, 0, 0, 0, max_w - r.shape[1], cv2.BORDER_CONSTANT, value=(12, 12, 12))
        if r.shape[1] < max_w else r for r in grid_rows
    ]
    hsep = np.full((pad, max_w, 3), 12, dtype=np.uint8)
    final = out[0]
    for r in out[1:]:
        final = np.vstack([final, hsep, r])
    return final


def make_plate(split: str, names: list, arms_spec: list, out_prefix: str):
    """arms_spec: list of (arm_id, label, eval_dir, vis_dir)."""
    csvs = {a: load_csv_map(ed, a, split) for a, _, ed, _ in arms_spec}
    g_rows, c_rows = [], []
    for nm in names:
        stem = os.path.splitext(nm)[0]
        ims = {}
        for a, _, _, vd in arms_spec:
            p = vd / a / split / f'{stem}.png'
            ims[a] = cv2.imread(str(p), cv2.IMREAD_COLOR)
            assert ims[a] is not None, f'Missing {p}'
        y0, x0, cw, ch = smart_crop_1to1(ims[arms_spec[1][0]], 300, 220)
        gr, cr = [], []
        for a, lbl, _, _ in arms_spec:
            row = csvs[a][nm]
            if a == 'hazy':
                tag = f"{nm[:22]} | F={float(row['fade']):.2f} N={float(row['niqe']):.2f}"
                ctag = f"1:1 Hazy | F={float(row['fade']):.2f}"
            else:
                tag = f"{lbl} | F={float(row['fade']):.2f} N={float(row['niqe']):.2f} M={float(row['musiq']):.1f}"
                ctag = f"{lbl} | sHF={float(row['smooth_hf']):.2f} dBR={float(row['sky_b_minus_r_delta']):+.3f}"
            gr.append(put_banner(resize_fit(ims[a], 360, 225), tag))
            crop = ims[a][y0:y0 + ch, x0:x0 + cw]
            if crop.shape[1] < 300 or crop.shape[0] < 220:
                crop = resize_fit(crop, 300, 220)
            cr.append(put_banner(crop, ctag))
        g_rows.append(gr)
        c_rows.append(cr)
    cv2.imwrite(str(PLATE_DIR / f'{out_prefix}_global.jpg'), build_grid(g_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite(str(PLATE_DIR / f'{out_prefix}_1to1.png'), build_grid(c_rows))
    print(f'[PLATE] Wrote {out_prefix}_global.jpg & _1to1.png ({len(names)} scenes)')


def main():
    PLATE_DIR.mkdir(parents=True, exist_ok=True)
    arms_val = [
        ('hazy', 'Hazy', EVAL_023, EVAL_023 / 'vis'),
        ('020b_80k', '020b@80k (S1)', EVAL_023, EVAL_023 / 'vis'),
        ('p1_016d3c_1k2', 'P1 016d-3c', EVAL_023, EVAL_023 / 'vis'),
        ('p2_016e2c_h2c_1k2', 'P2 016e-H2C', EVAL_023, EVAL_023 / 'vis'),
        ('p3_zs2c_qa_1k2', 'P3 ZS2c+QA', EVAL_023, EVAL_023 / 'vis'),
        ('p4_016e2c_both_1k2', 'P4 016e-Both', EVAL_023, EVAL_023 / 'vis'),
    ]
    arms_owh = [
        ('hazy', 'Hazy', EVAL_020B, EVAL_020B / 'vis'),
        ('020b_80k', '020b@80k (S1)', EVAL_020B, EVAL_020B / 'vis'),
        ('p1_016d3c_1k2', 'P1 016d-3c', EVAL_023, EVAL_023 / 'vis'),
        ('p2_016e2c_h2c_1k2', 'P2 016e-H2C', EVAL_023, EVAL_023 / 'vis'),
        ('p3_zs2c_qa_1k2', 'P3 ZS2c+QA', EVAL_023, EVAL_023 / 'vis'),
        ('p4_016e2c_both_1k2', 'P4 016e-Both', EVAL_023, EVAL_023 / 'vis'),
    ]

    # 1. MaritimeRealHazy/val: 6 diverse scenes across sources
    m_val = load_csv_map(EVAL_023, 'hazy', 'real_val')
    by_src = {}
    for nm, r in m_val.items():
        by_src.setdefault(r['source'], []).append((float(r['fade']), nm))
    val_picks = []
    for src in ['foggy_shipinsseg_realfog', 'wutdet_partA', 'wsodd', 'owh_accv2020_hazy', 'owh_mixed_clear', 'small_shipinsseg']:
        if src in by_src:
            arr = sorted(by_src[src], reverse=True)
            val_picks.append(arr[min(len(arr) - 1, max(0, len(arr) // 4))][1])
    make_plate('real_val', val_picks, arms_val, 'C01_real_val')

    # 2. OWH/real-test: iconic 6 scenes (013, 187, 387, 396, 419, 446)
    m_owh = load_csv_map(EVAL_020B, 'hazy', 'owh_real_test')
    owh_picks = [t for t in ['013', '187', '387', '396', '419', '446'] if t in m_owh]
    make_plate('owh_real_test', owh_picks, arms_owh, 'C02_owh_test')


if __name__ == '__main__':
    main()
