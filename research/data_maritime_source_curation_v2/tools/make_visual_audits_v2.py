#!/usr/bin/env python3
"""Generate annotated V2 visual contact sheets for every kept bucket, manual-review bucket,
and key rejected bucket (showing YOLO ship boxes, OCR center/border boxes, green crop preview,
and full V2 SigLIP/physics scores)."""
import argparse
import csv
import json
import os
from collections import defaultdict

import cv2
import numpy as np


def fval(r, k, d=0.0):
    v = r.get(k, '')
    try:
        return float(v) if v != '' else d
    except Exception:
        return d


def render_grid(rows, title, out_path, cols=5, max_items=25, cell_w=360, cell_h=235):
    if not rows:
        return
    # Stratified sampling across sources so every source is represented
    by_s = defaultdict(list)
    for r in rows:
        by_s[r['source']].append(r)
    rng = np.random.default_rng(20261205)
    picked = []
    sources = sorted(by_s.keys())
    for s in sources:
        rng.shuffle(by_s[s])
    idx_s = {s: 0 for s in sources}
    while len(picked) < min(max_items, len(rows)):
        progressed = False
        for s in sources:
            if idx_s[s] < len(by_s[s]) and len(picked) < max_items:
                picked.append(by_s[s][idx_s[s]])
                idx_s[s] += 1
                progressed = True
        if not progressed:
            break

    n_rows = (len(picked) + cols - 1) // cols
    footer_h = 46
    canvas = np.full((58 + n_rows * (cell_h + footer_h), cols * (cell_w + 10) + 10, 3), 246, dtype=np.uint8)
    cv2.putText(canvas, f"{title} (total={len(rows)}, shown={len(picked)})", (14, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.90, (20, 20, 20), 2, cv2.LINE_AA)

    for i, r in enumerate(picked):
        rr, cc = divmod(i, cols)
        y0 = 58 + rr * (cell_h + footer_h)
        x0 = 10 + cc * (cell_w + 10)
        im = cv2.imread(r['abs_path'])
        if im is None:
            continue
        oh, ow = im.shape[:2]
        sc = min(cell_w / ow, cell_h / oh)
        nw, nh = max(1, int(round(ow * sc))), max(1, int(round(oh * sc)))
        rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)

        # Draw YOLO ship boxes (blue)
        sb = r.get('ship_boxes_json', '')
        if sb:
            try:
                for b in json.loads(sb)[:3]:
                    cv2.rectangle(rs, (int(b[0]*nw), int(b[1]*nh)), (int(b[2]*nw), int(b[3]*nh)), (220, 120, 0), 1)
            except Exception:
                pass
        # Draw OCR border boxes (orange) and center boxes (red)
        for key, color in [('ocr_border_boxes_json', (0, 140, 255)), ('ocr_center_boxes_json', (0, 0, 255))]:
            js = r.get(key, '')
            if js:
                try:
                    for b in json.loads(js):
                        cv2.rectangle(rs, (int(b[0]*nw), int(b[1]*nh)), (int(b[2]*nw), int(b[3]*nh)), color, 2)
                except Exception:
                    pass
        # Draw safe-crop preview rectangle (green) if border_removable
        ct, cb, cl, cr = fval(r, 'crop_top_frac'), fval(r, 'crop_bot_frac'), fval(r, 'crop_left_frac'), fval(r, 'crop_right_frac')
        if ct > 0 or cb > 0 or cl > 0 or cr > 0:
            cv2.rectangle(rs, (int(cl*nw), int(ct*nh)), (int((1-cr)*nw), int((1-cb)*nh)), (0, 210, 0), 2)

        ox = x0 + (cell_w - nw) // 2
        oy = y0 + (cell_h - nh) // 2
        canvas[oy:oy+nh, ox:ox+nw] = rs

        bn = os.path.basename(r['rel_path'])
        l1 = f"{r['source']}/{bn}"[:44] + f" ({int(fval(r,'width'))}x{int(fval(r,'height'))})"
        l2 = (
            f"F={fval(r,'fade_384'):.2f} M={fval(r,'musiq'):.0f} sh={fval(r,'ship_max_ratio'):.2f} "
            f"fog={fval(r,'v2_p_real_fog'):.2f} sun={fval(r,'v2_p_harsh_sun_glare'):.2f} wm={fval(r,'v2_p_center_watermark'):.2f}"
        )
        l3 = (
            f"ln={fval(r,'v2_p_lens_dirty_rain'):.2f} cg={fval(r,'v2_p_synthetic_cgi_art'):.2f} "
            f"fl={fval(r,'v2_p_color_filter_cast'):.2f} sf={fval(r,'v2_p_synth_fog_fake'):.2f} "
            f"rsn={r.get('v2_decision_reason','')[:20]}"
        )
        cv2.putText(canvas, l1[:54], (x0, y0 + cell_h + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(canvas, l2[:58], (x0, y0 + cell_h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 40, 20), 1, cv2.LINE_AA)
        cv2.putText(canvas, l3[:58], (x0, y0 + cell_h + 41), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 90, 40), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    print(f'[audit_v2] Saved {out_path} ({len(picked)}/{len(rows)})', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit-csv', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/manifests/all_images_audit_v2.csv')
    ap.add_argument('--out-dir', default='/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation_v2/visual_audits')
    args = ap.parse_args()

    with open(args.audit_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    by_b = defaultdict(list)
    for r in rows:
        by_b[r['v2_final_bucket']].append(r)

    plates = [
        ('01_clear_clean_ready.jpg', 'clear_for_synthesis/clean_ready', 'CLEAR: clean_ready (zero watermark/OSD)'),
        ('02_clear_border_crop_needed.jpg', 'clear_for_synthesis/border_crop_needed', 'CLEAR: border_crop_needed (green=safe crop, orange=OCR border)'),
        ('03_clear_manual_review_borderline.jpg', 'clear_for_synthesis/manual_review_borderline', 'CLEAR: manual_review_borderline'),
        ('04_real_hazy_verified_clean.jpg', 'real_hazy/verified_clean', 'REAL HAZY: verified_clean (zero watermark/OSD)'),
        ('05_real_hazy_verified_border_crop.jpg', 'real_hazy/verified_border_crop', 'REAL HAZY: verified_border_crop (green=safe crop)'),
        ('06_real_review_suspect_synth_cgi.jpg', 'real_hazy/manual_review_suspicious/suspect_synthetic_or_cgi', 'REAL REVIEW: suspect_synthetic_or_cgi'),
        ('07_real_review_suspect_lens_blur.jpg', 'real_hazy/manual_review_suspicious/suspect_lens_smudge_or_blur', 'REAL REVIEW: suspect_lens_smudge_or_blur'),
        ('08_real_review_suspect_wm_cast.jpg', 'real_hazy/manual_review_suspicious/suspect_watermark_or_color_cast', 'REAL REVIEW: suspect_watermark_or_color_cast'),
        ('09_real_review_suspect_overcast.jpg', 'real_hazy/manual_review_suspicious/suspect_overcast_or_low_haze', 'REAL REVIEW: suspect_overcast_or_low_haze'),
        ('10_rej_center_watermark_cgi.jpg', 'rejected_audit/04_center_watermark_or_cgi', 'REJECTED: 04_center_watermark_or_cgi'),
        ('11_rej_synthetic_haze_confirmed.jpg', 'rejected_audit/05_synthetic_haze_confirmed', 'REJECTED: 05_synthetic_haze_confirmed (content twin match)'),
        ('12_rej_rain_lens_dirty.jpg', 'rejected_audit/07_rain_or_lens_contamination', 'REJECTED: 07_rain_or_lens_contamination'),
        ('13_rej_filter_bw_cast.jpg', 'rejected_audit/08_filter_bw_or_color_cast', 'REJECTED: 08_filter_bw_or_color_cast'),
        ('14_rej_harsh_sun_glare.jpg', 'rejected_audit/11_harsh_sunlight_or_glare', 'REJECTED: 11_harsh_sunlight_or_glare'),
    ]
    for fn, bkey, title in plates:
        render_grid(by_b.get(bkey, []), title, os.path.join(args.out_dir, fn), cols=5, max_items=25)

    # Per-source visual sheets for verified_clean + verified_border_crop combined (all major real_hazy sources)
    rh_ver = by_b.get('real_hazy/verified_clean', []) + by_b.get('real_hazy/verified_border_crop', [])
    by_src_rh = defaultdict(list)
    for r in rh_ver:
        by_src_rh[r['source']].append(r)
    for src, lst in sorted(by_src_rh.items()):
        render_grid(lst, f'REAL VERIFIED [{src}]', os.path.join(args.out_dir, 'per_source_real', f'{src}.jpg'), cols=5, max_items=20)

    clr_ver = by_b.get('clear_for_synthesis/clean_ready', []) + by_b.get('clear_for_synthesis/border_crop_needed', [])
    by_src_clr = defaultdict(list)
    for r in clr_ver:
        by_src_clr[r['source']].append(r)
    for src, lst in sorted(by_src_clr.items()):
        render_grid(lst, f'CLEAR ACCEPTED [{src}]', os.path.join(args.out_dir, 'per_source_clear', f'{src}.jpg'), cols=5, max_items=20)


if __name__ == '__main__':
    main()
