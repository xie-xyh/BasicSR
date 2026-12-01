#!/usr/bin/env python3
"""Generate annotated visual audit contact sheets (with YOLO boat boxes & numeric metrics)
for human & agent visual verification of every curated bucket and source dataset."""
import argparse
import csv
import json
import os
import random
from collections import defaultdict

import cv2
import numpy as np


def render_tile(row, tw=384, th=240, draw_boxes=True):
    canvas = np.full((th + 52, tw, 3), 245, dtype=np.uint8)
    bgr = cv2.imread(row['abs_path'])
    if bgr is None:
        cv2.putText(canvas, 'UNREADABLE', (20, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 220), 2)
    else:
        ih, iw = bgr.shape[:2]
        scale = min(tw / iw, th / ih)
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        ox, oy = (tw - nw) // 2, (th - nh) // 2
        if draw_boxes:
            try:
                boxes = json.loads(row.get('ship_boxes_json') or '[]')
                for b in boxes:
                    x1, y1, x2, y2, cf = b
                    p1 = (int(round(x1 * nw)), int(round(y1 * nh)))
                    p2 = (int(round(x2 * nw)), int(round(y2 * nh)))
                    color = (0, 0, 230) if float(row.get('ship_max_ratio') or 0) > 0.32 else (0, 200, 0)
                    cv2.rectangle(resized, p1, p2, color, 2)
            except Exception:
                pass
        canvas[oy:oy + nh, ox:ox + nw] = resized

    name = f"{row['source']}/{os.path.basename(row['rel_path'])}"
    if len(name) > 46:
        name = name[:43] + '...'
    l1 = f"{name} ({row.get('width','?')}x{row.get('height','?')})"
    l2 = (
        f"ship={float(row.get('ship_max_ratio') or 0):.2f}/{float(row.get('ship_union_ratio') or 0):.2f} "
        f"F={float(row.get('fade_384') or -1):.2f} M={float(row.get('musiq') or 0):.0f} "
        f"ovc={float(row.get('p_overcast_vs_sunny') or 0):.2f}"
    )
    l3 = (
        f"hz={float(row.get('p_hazy_zs') or 0):.2f}/{float(row.get('p_hazy_016d') or -1):.2f} "
        f"skyS={float(row.get('sky_sat_mean') or 0):.2f} ngt={float(row.get('p_night') or 0):.2f} "
        f"mar={float(row.get('p_maritime') or 0):.2f}"
    )
    cv2.putText(canvas, l1, (6, th + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, l2, (6, th + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (15, 70, 150), 1, cv2.LINE_AA)
    cv2.putText(canvas, l3, (6, th + 47), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (70, 70, 70), 1, cv2.LINE_AA)
    return canvas


def make_sheet(rows, title, out_path, cols=5, max_tiles=25, draw_boxes=True):
    if not rows:
        return False
    chosen = rows[:max_tiles]
    tiles = [render_tile(r, draw_boxes=draw_boxes) for r in chosen]
    th, tw = tiles[0].shape[:2]
    nrows = (len(tiles) + cols - 1) // cols
    pad = 8
    header_h = 44
    W = cols * tw + (cols + 1) * pad
    H = header_h + nrows * th + (nrows + 1) * pad
    sheet = np.full((H, W, 3), 255, dtype=np.uint8)
    cv2.putText(sheet, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 2, cv2.LINE_AA)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        y0 = header_h + pad + r * (th + pad)
        x0 = pad + c * (tw + pad)
        sheet[y0:y0 + th, x0:x0 + tw] = tile
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit-csv', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    with open(args.audit_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    by_bucket = defaultdict(list)
    by_src_bucket = defaultdict(list)
    for r in rows:
        by_bucket[r['final_bucket']].append(r)
        by_src_bucket[(r['source'], r['final_bucket'])].append(r)

    # 1. Global overview sheets for key buckets (stratified across sources!)
    def stratified_sample(items, k=25):
        by_s = defaultdict(list)
        for x in items:
            by_s[x['source']].append(x)
        for s in by_s:
            rng.shuffle(by_s[s])
        out = []
        keys = sorted(by_s.keys())
        idx = 0
        while len(out) < k and any(by_s.values()):
            s = keys[idx % len(keys)]
            if by_s[s]:
                out.append(by_s[s].pop())
            idx += 1
            if idx > 5000:
                break
        return out

    global_specs = [
        ('curated_clear/tierA_overcast_neutral', 'GLOBAL_01_tierA_overcast_neutral.jpg', 'Tier A Clear (Overcast / Soft Neutral Daylight) - Stratified Across Sources'),
        ('curated_clear/tierB_bright_sunny', 'GLOBAL_02_tierB_bright_sunny.jpg', 'Tier B Clear (Bright Blue-Sky Sunny Backup) - Stratified Across Sources'),
        ('curated_clear/holdout_downstream_eval', 'GLOBAL_03_holdout_downstream_eval.jpg', 'Downstream Holdout Clear (LaRS val scenes w/ masks)'),
        ('curated_real_hazy/high_conf_real_hazy', 'GLOBAL_04_real_hazy_high_conf.jpg', 'Harvested Real Maritime Hazy (High Confidence, Zero Leakage)'),
        ('curated_real_hazy/mild_hazy_review', 'GLOBAL_05_real_hazy_mild_review.jpg', 'Harvested Mild / Borderline Hazy (For Human Review)'),
        ('rejected_audit/ship_dominated_closeup', 'GLOBAL_06_rejected_ship_dominated.jpg', 'Rejected: Ship-Dominated Closeups (Red YOLO Boxes)'),
        ('rejected_audit/night_or_dark', 'GLOBAL_07_rejected_night_dark.jpg', 'Rejected: Night / Dark Twilight'),
        ('rejected_audit/rain_or_glare', 'GLOBAL_08_rejected_rain_glare.jpg', 'Rejected: Rain / Severe Glare / Overexposure'),
        ('rejected_audit/low_quality_or_blur', 'GLOBAL_09_rejected_low_quality.jpg', 'Rejected: Low Quality / Blur / Heavy Border'),
        ('rejected_audit/non_maritime_or_indoor', 'GLOBAL_10_rejected_non_maritime.jpg', 'Rejected: Non-Maritime / Indoor / Land Scene'),
    ]

    import shutil
    if os.path.exists(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    generated = []
    for bkey, fn, title in global_specs:
        items = by_bucket.get(bkey, [])
        if not items:
            continue
        samp = stratified_sample(items, 25)
        out_p = os.path.join(args.out_dir, fn)
        if make_sheet(samp, f'{title} (total={len(items)})', out_p):
            generated.append(out_p)

    # 2. Boundary audit sheet: ship_max_ratio in [0.25, 0.42] on OWH & external to verify YOLO threshold!
    boundary_ship = [r for r in rows if 0.25 <= float(r.get('ship_max_ratio') or 0) <= 0.42 and r['final_bucket'].startswith(('curated_clear/', 'rejected_audit/ship_dominated'))]
    rng.shuffle(boundary_ship)
    boundary_ship.sort(key=lambda r: float(r.get('ship_max_ratio') or 0))
    if boundary_ship:
        idx = np.linspace(0, len(boundary_ship) - 1, min(25, len(boundary_ship)), dtype=int)
        out_p = os.path.join(args.out_dir, 'BOUNDARY_ship_ratio_025_to_042.jpg')
        if make_sheet([boundary_ship[i] for i in idx], 'Boundary Audit: YOLO ship_max_ratio 0.25 -> 0.42 (Green=Kept <=0.32, Red=Rejected >0.32)', out_p):
            generated.append(out_p)

    # 3. Per-source Tier A sheets so user can audit every single dataset individually!
    per_src_dir = os.path.join(args.out_dir, 'per_source')
    for src in sorted(set(r['source'] for r in rows)):
        for bkey, tag in [
            ('curated_clear/tierA_overcast_neutral', 'tierA'),
            ('curated_real_hazy/high_conf_real_hazy', 'real_hazy'),
        ]:
            items = list(by_src_bucket.get((src, bkey), []))
            if not items:
                continue
            rng.shuffle(items)
            out_p = os.path.join(per_src_dir, f'{src}_{tag}.jpg')
            if make_sheet(items[:20], f'{src} | {bkey} (total={len(items)})', out_p, cols=5, max_tiles=20):
                generated.append(out_p)

    print(f'[visual] Generated {len(generated)} visual audit contact sheets in {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
