#!/usr/bin/env python3
"""Dedicated Multi-Process YOLO-Aware RapidOCR Watermark & OSD Localizer (V2).

Runs on post-dedup / non-rejected candidate images (or all eligible images) with properly pinned
single-thread ONNX sessions (`det_limit_type='max'`, `intra_op_num_threads=1`) to achieve high
throughput without CPU thread thrashing.

Distinguishes:
  - `clean`: zero watermark/OSD text and zero solid border bars
  - `border_removable`: all watermark/OSD text boxes and solid bars lie strictly inside outer strips
    (top<=14%, bottom<=14%, left<=10%, right<=10%) AND post-crop resolution/aspect still passes
  - `center_unremovable`: any non-hull watermark/OSD intrudes into interior core, OR any tiled
    stock-agency keyword (dreamstime/shutterstock/getty/alamy/istock/123rf/depositphotos) appears
  - `border_too_large`: border watermark/bars require excessive cropping
"""
import argparse
import csv
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple

import cv2
import numpy as np

STOCK_TILED_RE = re.compile(
    r'(dreamstime|shutterstock|getty|alamy|istock|123rf|depositphotos|vecteezy|adobe\s*stock|watermark)',
    re.IGNORECASE,
)

WM_KW_RE = re.compile(
    r'(dreamstime|shutterstock|getty|alamy|istock|123rf|depositphotos|vecteezy|adobe\s*stock|'
    r'nipic|昵图|vcg|视觉中国|全景|quanjing|红动|hongdong|千图|摄图|包图|图虫|fine\s*art|fineart|'
    r'watermark|stock\s*photo|copyright|©|\(c\)|all\s*rights|photo\s*by|foto\s*by|download\s*from|'
    r'shipspotting|marinetraffic|vesseltracker|www\.|http|\.com|\.net|\.org|\.cn|\.ru|'
    r'ptz|ip\s*camera|ipc|cam\d|球机|可见光|红外|俯仰|左摆|右摆|左弦|右弦|船舶\d|双目|星期[一二三四五六日天]|'
    r'海事|航道|码头|北侧|南侧|东侧|西侧|20\d{2}[-/.年]\d{1,2}[-/.月]\d{1,2}|\d{1,2}:\d{2}:\d{2}|\d+\.\d+°)',
    re.IGNORECASE,
)

MAX_BORDER_TOP = 0.14
MAX_BORDER_BOT = 0.14
MAX_BORDER_LEFT = 0.10
MAX_BORDER_RIGHT = 0.10
CROP_PAD_FRAC = 0.008

_OCR = None


def _init_worker():
    global _OCR
    cv2.setNumThreads(1)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    from rapidocr_onnxruntime import RapidOCR
    _OCR = RapidOCR(
        use_det=True,
        use_cls=False,
        use_rec=True,
        intra_op_num_threads=1,
        inter_op_num_threads=1,
        det_limit_side_len=640,
        det_limit_type='max',
        det_thresh=0.25,
        det_box_thresh=0.40,
    )


def fval(row, k, default=0.0):
    v = row.get(k, '')
    if v == '' or v is None:
        return default
    try:
        return float(v)
    except Exception:
        return default


def box_ioa_with_boats(box_xyxy: Tuple[float, float, float, float], boat_boxes: List[List[float]]) -> float:
    x1, y1, x2, y2 = box_xyxy
    area = max(1e-8, (x2 - x1) * (y2 - y1))
    best = 0.0
    for b in boat_boxes:
        bx1, by1, bx2, by2 = b[0], b[1], b[2], b[3]
        ix1, iy1 = max(x1, bx1), max(y1, by1)
        ix2, iy2 = min(x2, bx2), min(y2, by2)
        if ix2 > ix1 and iy2 > iy1:
            ioa = ((ix2 - ix1) * (iy2 - iy1)) / area
            if ioa > best:
                best = ioa
    return best


def is_box_in_removable_border(x1: float, y1: float, x2: float, y2: float) -> Tuple[bool, str]:
    if y2 <= MAX_BORDER_TOP:
        return True, 'top'
    if y1 >= 1.0 - MAX_BORDER_BOT:
        return True, 'bot'
    if x2 <= MAX_BORDER_LEFT:
        return True, 'left'
    if x1 >= 1.0 - MAX_BORDER_RIGHT:
        return True, 'right'
    return False, 'center'


def ocr_one(task):
    idx, row = task
    abs_path = row['abs_path']
    rec = {'abs_path': abs_path, 'ocr_ok': 0}
    try:
        bgr = cv2.imread(abs_path)
        if bgr is None:
            return idx, rec
        h, w = bgr.shape[:2]

        boat_boxes = []
        sb_json = row.get('ship_boxes_json', '')
        if sb_json:
            try:
                boat_boxes = json.loads(sb_json)
            except Exception:
                boat_boxes = []

        sc_ocr = min(1.0, 768.0 / float(max(h, w)))
        bgr_ocr = cv2.resize(bgr, (max(32, int(round(w * sc_ocr))), max(32, int(round(h * sc_ocr)))),
                             interpolation=cv2.INTER_AREA) if sc_ocr < 1.0 else bgr
        oh, ow = bgr_ocr.shape[:2]

        ocr_res, _ = _OCR(bgr_ocr)
        ocr_total = 0
        ocr_hull_ignored = 0
        center_boxes, center_texts = [], []
        border_boxes, border_texts = [], []
        center_kw, border_kw, tiled_stock_kw = 0, 0, 0

        top_bar = fval(row, 'top_bar_frac', 0.0)
        bot_bar = fval(row, 'bot_bar_frac', 0.0)
        left_bar = fval(row, 'left_bar_frac', 0.0)
        right_bar = fval(row, 'right_bar_frac', 0.0)
        corner_white = fval(row, 'corner_white_frac', 0.0)

        crop_top = top_bar if 0.004 < top_bar <= MAX_BORDER_TOP else 0.0
        crop_bot = bot_bar if 0.004 < bot_bar <= MAX_BORDER_BOT else 0.0
        crop_left = left_bar if 0.004 < left_bar <= MAX_BORDER_LEFT else 0.0
        crop_right = right_bar if 0.004 < right_bar <= MAX_BORDER_RIGHT else 0.0
        border_too_large = (
            top_bar > MAX_BORDER_TOP or bot_bar > MAX_BORDER_BOT
            or left_bar > MAX_BORDER_LEFT or right_bar > MAX_BORDER_RIGHT
        )

        if ocr_res:
            for item in ocr_res:
                pts, txt, score = item[0], str(item[1]).strip(), float(item[2])
                is_tiled_stock = bool(STOCK_TILED_RE.search(txt))
                is_kw = bool(WM_KW_RE.search(txt)) or is_tiled_stock
                min_sc = 0.40 if is_kw else 0.52
                if score < min_sc or len(txt) < 2:
                    continue
                xs = [p[0] / float(ow) for p in pts]
                ys = [p[1] / float(oh) for p in pts]
                x1, y1 = max(0.0, min(xs)), max(0.0, min(ys))
                x2, y2 = min(1.0, max(xs)), min(1.0, max(ys))
                if (x2 - x1) < 0.008 or (y2 - y1) < 0.006:
                    continue
                ocr_total += 1
                if is_tiled_stock:
                    tiled_stock_kw = 1
                ioa_boat = box_ioa_with_boats((x1, y1, x2, y2), boat_boxes)
                if (not is_kw) and ioa_boat >= 0.50:
                    ocr_hull_ignored += 1
                    continue
                alnum_len = len(re.findall(r'[A-Za-z0-9\u4e00-\u9fff©]', txt))
                if (not is_kw) and (alnum_len < 3 or score < 0.62):
                    continue

                in_border, side = is_box_in_removable_border(x1, y1, x2, y2)
                if in_border:
                    border_boxes.append([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)])
                    border_texts.append(txt[:28])
                    if is_kw:
                        border_kw = 1
                    if side == 'top':
                        crop_top = max(crop_top, y2 + CROP_PAD_FRAC)
                    elif side == 'bot':
                        crop_bot = max(crop_bot, (1.0 - y1) + CROP_PAD_FRAC)
                    elif side == 'left':
                        crop_left = max(crop_left, x2 + CROP_PAD_FRAC)
                    elif side == 'right':
                        crop_right = max(crop_right, (1.0 - x1) + CROP_PAD_FRAC)
                else:
                    center_boxes.append([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)])
                    center_texts.append(txt[:28])
                    if is_kw:
                        center_kw = 1

        if corner_white > 0.15 and crop_top == 0.0 and crop_bot == 0.0:
            crop_top = max(crop_top, 0.035)
            crop_bot = max(crop_bot, 0.035)

        center_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in center_boxes)
        cropped_h = int(round(h * max(0.0, 1.0 - crop_top - crop_bot)))
        cropped_w = int(round(w * max(0.0, 1.0 - crop_left - crop_right)))
        cropped_min_side = min(cropped_h, cropped_w)
        cropped_ar = round(float(cropped_w) / max(1.0, float(cropped_h)), 4)

        has_border_issue = (crop_top > 0.0 or crop_bot > 0.0 or crop_left > 0.0 or crop_right > 0.0)
        if center_boxes or tiled_stock_kw:
            wm_zone_status = 'center_unremovable'
        elif border_too_large or (has_border_issue and (
            cropped_min_side < 448 or cropped_ar < 0.88 or cropped_ar > 2.65
            or (crop_top + crop_bot) > 0.24 or (crop_left + crop_right) > 0.20
        )):
            wm_zone_status = 'border_too_large'
        elif has_border_issue:
            wm_zone_status = 'border_removable'
        else:
            wm_zone_status = 'clean'

        rec.update({
            'ocr_ok': 1,
            'ocr_total_boxes': ocr_total,
            'ocr_hull_ignored': ocr_hull_ignored,
            'ocr_wm_center_count': len(center_boxes),
            'ocr_wm_center_kw': center_kw,
            'ocr_tiled_stock_kw': tiled_stock_kw,
            'ocr_wm_center_area': round(center_area, 5),
            'ocr_wm_center_texts': ' | '.join(center_texts[:4]),
            'ocr_wm_border_count': len(border_boxes),
            'ocr_wm_border_kw': border_kw,
            'ocr_wm_border_texts': ' | '.join(border_texts[:4]),
            'ocr_center_boxes_json': json.dumps(center_boxes[:6]),
            'ocr_border_boxes_json': json.dumps(border_boxes[:6]),
            'crop_top_frac': round(crop_top, 4),
            'crop_bot_frac': round(crop_bot, 4),
            'crop_left_frac': round(crop_left, 4),
            'crop_right_frac': round(crop_right, 4),
            'cropped_w': cropped_w,
            'cropped_h': cropped_h,
            'cropped_min_side': cropped_min_side,
            'cropped_ar': cropped_ar,
            'wm_zone_status': wm_zone_status,
        })
        return idx, rec
    except Exception:
        return idx, rec


def needs_ocr(row: dict) -> bool:
    """Run OCR on EVERY unique candidate that could enter clear_for_synthesis/* or real_hazy/*
    (skipping only rows already hard-rejected by resolution, leak, dup, night, non-maritime,
    ship-dominated >0.42, severe blur/low-MUSIQ, severe lens-dirty, or confirmed CGI/twin)."""
    if str(row.get('siglip_ok', '0')) != '1':
        return False
    test_leaks = {'OWH_real_test', 'OWH_Dense_test_clear', 'OWH_Moderate_test_clear', 'OWH_Mist_test_clear', 'OWI_val'}
    if row.get('v2_leak_tag', '') in test_leaks:
        return False
    if row.get('v2_dup_type', ''):
        return False
    if fval(row, 'ship_max_ratio', 0.0) > 0.43:
        return False
    if fval(row, 'v2_p_night_dark', 0.0) >= 0.48 or fval(row, 'p_night', 0.0) > 0.46 or fval(row, 'luma_mean', 0.5) < 0.19:
        return False
    if fval(row, 'v2_p_maritime', 1.0) < 0.78 or fval(row, 'p_maritime', 1.0) < 0.26 or fval(row, 'non_maritime_obj_ratio', 0.0) > 0.26:
        return False
    if fval(row, 'musiq', 0.0) < 40.0:
        return False
    if fval(row, 'v2_p_lens_dirty_rain', 0.0) >= 0.73:
        return False
    if fval(row, 'v2_p_synthetic_cgi_art', 0.0) >= 0.75:
        return False
    if fval(row, 'v2_p_center_watermark', 0.0) >= 0.70:
        return False
    # Also skip harsh direct sunlight clear non-hazy images that are already hard-rejected
    if fval(row, 'v2_p_harsh_sun_glare', 0.0) >= 0.50 and fval(row, 'v2_p_real_fog', 0.0) < 0.48 and fval(row, 'fade_384', 0.0) < 1.60:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--merged-csv', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/manifests/v2_merged_dedup.csv')
    ap.add_argument('--out-csv', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/manifests/v2_ocr.csv')
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--all-eligible', action='store_true')
    ap.add_argument('--resume-csv', default='', help='Existing v2_ocr.csv to preserve and only run OCR on newly added candidates')
    args = ap.parse_args()

    t0 = time.time()
    with open(args.merged_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if args.all_eligible:
        cands = [r for r in rows if str(r.get('siglip_ok', '0')) == '1']
    else:
        cands = [r for r in rows if needs_ocr(r)]

    existing_map = {}
    if args.resume_csv and os.path.isfile(args.resume_csv):
        with open(args.resume_csv, 'r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if str(r.get('ocr_ok', '0')) == '1':
                    existing_map[r['abs_path']] = r
        todo = [r for r in cands if r['abs_path'] not in existing_map]
        print(f'[v2_ocr] Incremental resume: {len(existing_map)} cached, {len(todo)} new candidates to OCR ({args.workers} workers)...', flush=True)
    else:
        todo = cands
        print(f'[v2_ocr] Running YOLO-aware RapidOCR on {len(todo)}/{len(rows)} surviving unique candidates ({args.workers} workers)...', flush=True)

    results = []
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            for done, (idx, rec) in enumerate(pool.map(ocr_one, enumerate(todo), chunksize=16), 1):
                results.append((idx, rec))
                if done % 1500 == 0 or done == len(todo):
                    dt = time.time() - t0
                    rate = done / max(dt, 1e-6)
                    eta = (len(todo) - done) / max(rate, 1e-6) / 60.0
                    print(f'[v2_ocr] {done}/{len(todo)} ({100*done/len(todo):.1f}%) | {rate:.1f} img/s | ETA {eta:.1f}m', flush=True)

    results.sort(key=lambda x: x[0])
    for _, rec in results:
        existing_map[rec['abs_path']] = rec
    out_recs = list(existing_map.values())
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    fieldnames = list(out_recs[0].keys()) if out_recs else ['abs_path', 'ocr_ok']
    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_recs)
    print(f'[v2_ocr] SAVED {len(out_recs)} total rows (+{len(results)} new) -> {args.out_csv} ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
