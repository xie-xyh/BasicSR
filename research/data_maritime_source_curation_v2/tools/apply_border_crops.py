#!/usr/bin/env python3
"""Optional post-processing utility: materialize cleanly cropped watermark/OSD-free copies
from `datasets/MaritimeSourcePool_V2/manifests/border_crop_plan.csv`.

Usage example:
  python research/data_maritime_source_curation_v2/tools/apply_border_crops.py \
      --crop-csv datasets/MaritimeSourcePool_V2/manifests/border_crop_plan.csv \
      --out-root datasets/MaritimeSourcePool_V2/cropped_materialized \
      --bucket clear_for_synthesis/border_crop_needed
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import cv2


def _crop_one(task):
    row, out_root, jpeg_q = task
    src_p = row['abs_path']
    im = cv2.imread(src_p)
    if im is None:
        return False, src_p
    h, w = im.shape[:2]
    x1 = max(0, min(w - 1, int(row['x1'])))
    y1 = max(0, min(h - 1, int(row['y1'])))
    x2 = max(x1 + 1, min(w, int(row['x2'])))
    y2 = max(y1 + 1, min(h, int(row['y2'])))
    cropped = im[y1:y2, x1:x2]
    dst_p = os.path.join(out_root, row['v2_view_link'])
    os.makedirs(os.path.dirname(dst_p), exist_ok=True)
    ext = os.path.splitext(dst_p)[1].lower()
    if ext in ('.jpg', '.jpeg'):
        ok = cv2.imwrite(dst_p, cropped, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    else:
        ok = cv2.imwrite(dst_p, cropped)
    return bool(ok), dst_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crop-csv', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/manifests/border_crop_plan.csv')
    ap.add_argument('--out-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/cropped_materialized')
    ap.add_argument('--bucket', default=None, help='Optional bucket filter, e.g. clear_for_synthesis/border_crop_needed')
    ap.add_argument('--jpeg-quality', type=int, default=96)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()

    with open(args.crop_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if args.bucket:
        rows = [r for r in rows if r['v2_final_bucket'] == args.bucket]
    print(f'[apply_border_crops] Cropping {len(rows)} images -> {args.out_root}...', flush=True)

    tasks = [(r, args.out_root, args.jpeg_quality) for r in rows]
    ok_cnt = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for ok, _ in pool.map(_crop_one, tasks, chunksize=16):
            if ok:
                ok_cnt += 1
    print(f'[apply_border_crops] DONE: {ok_cnt}/{len(rows)} succeeded', flush=True)


if __name__ == '__main__':
    main()
