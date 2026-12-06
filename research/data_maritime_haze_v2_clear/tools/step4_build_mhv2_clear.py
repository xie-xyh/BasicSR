#!/usr/bin/env python3
"""Step 4: Apply verified second-pass lossless border crops + post-crop RapidOCR check,
run calibrated secondary cleaning funnel (watermark, haze, color/B&W, leak, dedup),
materialize `/home/xieyuhang/Learn/BasicSR/datasets/MaritimeHazeV2/clear/`,
write full manifests & audit logs, and generate final visual verification sheets (S23-S26).
"""
import csv
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = '/home/xieyuhang/Learn/BasicSR'
POOL_V2 = os.path.join(ROOT, 'datasets/MaritimeSourcePool_V2')
OUT = os.path.join(ROOT, 'research/data_maritime_haze_v2_clear')
STAGE_CROP = os.path.join(OUT, 'staging_crops')
SHEETS = os.path.join(OUT, 'audit_sheets')
MHV2 = os.path.join(ROOT, 'datasets/MaritimeHazeV2')
MHV2_CLEAR = os.path.join(MHV2, 'clear')
MHV2_MAN = os.path.join(MHV2, 'manifests')

# =============================================================================
# 1. Visually verified per-image exclusions (cand_idx -> reason)
#    Every ID was directly confirmed via multimodal inspection of S01-S22.
# =============================================================================
MANUAL_REJECT = {
    # Center / tiled / dual unremovable watermarks
    359: 'manual_watermark_dual_ershoujunshi',
    367: 'manual_watermark_faint_dreamstime_center_s27',
    368: 'manual_watermark_faint_dreamstime_center_s27',
    370: 'manual_watermark_faint_dreamstime_center_s27',
    371: 'manual_watermark_faint_dreamstime_center_s27',
    378: 'manual_watermark_tiled_huitu_sky',
    394: 'manual_watermark_faint_dreamstime_sky_s24',
    410: 'manual_watermark_pink_bottom_bar_s28',
    436: 'manual_watermark_faint_dreamstime_center',
    438: 'manual_watermark_center_evian',
    439: 'manual_watermark_giant_vshi_center_s27',
    443: 'manual_watermark_faint_dreamstime_center',
    444: 'manual_watermark_faint_dreamstime_sky_s24',
    446: 'manual_watermark_faint_dreamstime_horizon_s27',
    453: 'manual_watermark_dianping_bottom_s28',
    684: 'manual_watermark_center_text',
    700: 'manual_watermark_center_wlin',
    3031: 'manual_watermark_center_roel_vandevelde',
    3753: 'manual_watermark_center_saiooz',
    # Rotated / composite / collage / vignette frame / closeup / non-maritime / tilted
    415: 'manual_poster_drop_shadow_frame_s28',
    429: 'manual_soft_white_vignette_frame_s28',
    456: 'manual_paper_scan_border_s28',
    473: 'manual_3panel_photo_collage_s28',
    504: 'manual_rope_obstructed_and_date_stamp_s28',
    518: 'manual_cream_paper_border_s28',
    559: 'manual_non_maritime_cow_on_pier_s24',
    620: 'manual_closeup_ship_bow_unsegmented',
    690: 'manual_photoshop_composite_bottle_titanic',
    1526: 'manual_non_maritime_person_dog_portrait',
    3427: 'manual_rotated_90deg_sideways',
    5424: 'manual_indoor_cabin_curtain_frame_s25',
    68: 'manual_tilted_monochrome_fog_yt090',
    250: 'manual_tilted_monochrome_fog_yt090',
    1004: 'manual_park_sunset_backlit_ots_sea',
    1006: 'manual_park_tv_tower_silhouette_ots_sea',
    1007: 'manual_park_narrow_canal_ots_sea',
    1012: 'manual_stone_marble_boat_statue_ots_sea',
    # Dirty/smudged rain lens, harsh sun/glare fog, storm spray
    74: 'manual_lens_smudge_palm_inhouse_seq113',
    119: 'manual_lens_glare_mist_lars',
    125: 'manual_lens_glare_mist_lars',
    255: 'manual_lens_smudge_osd_inhouse_seq113',
    629: 'manual_haze_backlit_sun_glare',
    631: 'manual_heavy_golden_sun_glare_filter',
    647: 'manual_heavy_backlit_sun_glare',
    1430: 'manual_rainstorm_sea_spray',
    1693: 'manual_rain_mist_dark_lake',
    5421: 'manual_crepuscular_sun_glare_mist',
    # Visually confirmed haze/mist
    366: 'manual_hazy_river_bridge_s27',
    468: 'manual_morning_lake_mist',
    692: 'manual_morning_lake_mist',
    5825: 'manual_city_skyline_river_smog',
    # Vintage sepia / B&W / heavy color filter / scan cast
    416: 'manual_color_cast_heavy_cyan',
    477: 'manual_color_cast_neon_cyan',
    516: 'manual_color_cast_magenta_purple',
    532: 'manual_color_cast_green_hazy_river',
    664: 'manual_vintage_sepia_bw',
    668: 'manual_color_cast_purple_glare',
    704: 'manual_vintage_yellow_sepia_filter',
    760: 'manual_vintage_green_sepia_border',
    1993: 'manual_color_cast_purple_scan',
    2300: 'manual_true_bw_monochrome',
    2686: 'manual_near_bw_monochrome_scan',
    2850: 'manual_near_bw_foggy_monochrome',
    2938: 'manual_vintage_yellow_scan',
    2939: 'manual_vintage_yellow_scan',
    3144: 'manual_vintage_faded_film_scan',
    3253: 'manual_vintage_sepia_foggy',
    3529: 'manual_vintage_yellow_scan',
    3973: 'manual_near_bw_monochrome',
    4442: 'manual_desaturated_hdr_artifact',
    4762: 'manual_color_cast_green_vintage_scan',
    5137: 'manual_color_cast_cyan_vintage_scan',
    5844: 'manual_dark_foggy_hull_closeup',
    # MODD2 entire green/cyan overexposed sensor stream (all 7)
    792: 'manual_modd2_green_overexp_sensor_cast',
    793: 'manual_modd2_green_overexp_sensor_cast',
    794: 'manual_modd2_green_overexp_sensor_cast',
    795: 'manual_modd2_green_overexp_sensor_cast',
    796: 'manual_modd2_green_overexp_sensor_cast',
    797: 'manual_modd2_green_overexp_sensor_cast',
    798: 'manual_modd2_green_overexp_sensor_cast',
    # Visually verified duplicates (burst, identical pixel, cross-source SMD)
    67: 'manual_dup_of_249_lars_yt090_iceberg',
    246: 'manual_dup_of_62_lars_yt073',
    419: 'manual_dup_of_417_stena_bulk_burst_s28',
    466: 'manual_dup_of_382_white_boat_burst_s28',
    494: 'manual_dup_of_493_tanker_burst_s28',
    495: 'manual_dup_of_493_tanker_burst_s28',
    496: 'manual_dup_of_493_tanker_burst_s28',
    497: 'manual_dup_of_420_tanker_burst_s28',
    776: 'manual_dup_of_779_mcships_warship_burst',
    791: 'manual_dup_of_780_mcships_lcs_and_wm',
    1643: 'manual_exact_dup_of_1283_ncc0994',
    525: 'manual_cross_src_dup_smd_seq07_lars159',
    593: 'manual_cross_src_dup_smd_seq06_lars340',
    594: 'manual_cross_src_dup_smd_seq06_lars340',
    595: 'manual_cross_src_dup_smd_seq07_lars158',
    641: 'manual_cross_src_dup_smd_seq07_lars158',
    716: 'manual_cross_src_dup_smd_seq04_lars339',
    717: 'manual_cross_src_dup_smd_seq07_lars158',
    # OWI_train hazy Es Vedra island rock overlap (sim 0.92-0.96)
    1346: 'manual_owi_train_overlap_0956_hazy_rock',
    1351: 'manual_owi_train_overlap_0917_hazy_rock',
    1366: 'manual_owi_train_overlap_0938_hazy_rock',
}

# =============================================================================
# 2. Visually verified SECOND-PASS lossless edge crops (cand_idx -> mode)
#    mode: 'auto_top', 'auto_bot', or ('fixed', ct, cb, cl, cr)
#    All verified from S01, S02, S03, S04, S08, S16, S21.
# =============================================================================
PASS2_CROPS = {
    # S01 residual OCR on already-cropped images
    3161: 'auto_bot',
    5201: 'auto_bot',
    6205: 'auto_bot',
    6212: 'auto_bot',
    # S02 new keyword OCR missed by V2 640px OCR
    375: 'auto_top',
    386: 'auto_bot',
    413: 'auto_bot',
    467: 'auto_bot',
    479: 'auto_bot',
    599: 'auto_bot',
    600: 'auto_bot',
    730: 'auto_bot',
    757: ('fixed', 0.0, 0.088, 0.0, 0.0),
    1603: 'auto_bot',
    1728: 'auto_bot',
    3065: 'auto_bot',
    3446: 'auto_bot',
    3739: 'auto_bot',
    4444: 'auto_bot',
    6180: 'auto_top',
    # S03 + S21 lars_v1/yt019 rainbow globe YouTube badge (all 6 siblings!)
    54: ('fixed', 0.115, 0.0, 0.0, 0.0),
    55: ('fixed', 0.115, 0.0, 0.0, 0.0),
    56: ('fixed', 0.115, 0.0, 0.0, 0.0),
    57: ('fixed', 0.115, 0.0, 0.0, 0.0),
    168: ('fixed', 0.115, 0.0, 0.0, 0.0),
    349: ('fixed', 0.115, 0.0, 0.0, 0.0),
    # S03 uncropped non-keyword photographer signatures / 4000x2666 tags
    422: 'auto_bot',
    1737: 'auto_bot',
    1924: 'auto_bot',
    2060: 'auto_top',
    2287: 'auto_bot',
    2397: 'auto_bot',
    2476: 'auto_bot',
    2591: 'auto_bot',
    2691: 'auto_bot',
    2823: 'auto_bot',
    2910: 'auto_bot',
    3001: 'auto_bot',
    3126: 'auto_bot',
    3209: 'auto_bot',
    3315: 'auto_bot',
    3479: 'auto_bot',
    3487: 'auto_bot',
    3540: 'auto_bot',
    3549: 'auto_bot',
    3604: 'auto_bot',
    3606: 'auto_bot',
    3717: 'auto_bot',
    # S04 uncropped non-keyword photographer signatures / 4000x2666 tags
    3758: 'auto_bot',
    3996: 'auto_bot',
    4001: 'auto_bot',
    4101: 'auto_bot',
    4119: 'auto_bot',
    4544: 'auto_bot',
    4660: 'auto_bot',
    4834: 'auto_bot',
    4870: 'auto_bot',
    4945: 'auto_bot',
    5115: 'auto_bot',
    5138: 'auto_bot',
    5180: 'auto_bot',
    # S08 & S16 visually caught faint bottom corner signatures
    452: ('fixed', 0.0, 0.075, 0.0, 0.0),
    2217: ('fixed', 0.0, 0.085, 0.0, 0.0),
    3374: ('fixed', 0.0, 0.085, 0.0, 0.0),
    4517: ('fixed', 0.0, 0.085, 0.0, 0.0),
}

FIXED_CAM_SRCS = {
    'wutdet_partA', 'wsodd', 'seaships7000', 'waterscenes_mini',
    'shore_livecams', 'modd2_keyframes', 'mvtd_keyframes', 'lars_v1',
}


def fval(r, k, d=0.0):
    v = r.get(k, '')
    if v in ('', None, 'nan', 'NaN', 'None'):
        return d
    try:
        return float(v)
    except Exception:
        return d


def haze_score(r):
    return (
        fval(r, 'fade_384') / 1.85
        + 1.2 * fval(r, 'v2_p_real_fog')
        + 0.8 * fval(r, 'p_hazy_zs')
        + 0.9 * fval(r, 'dc_low_mean')
        - 1.2 * fval(r, 'low_luma_std')
    )


def safe_fname(src, rel, force_png=False):
    base = rel.replace('/', '__')
    stem, ext = os.path.splitext(base)
    if force_png:
        return f'{stem}.png'
    return f'{stem}{ext.lower()}'


def load_font(sz=13):
    for fp in [
        '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    ]:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def read_rgb(path, max_w=380, max_h=245, draw_box=None, clahe_boost=False):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return Image.new('RGB', (max_w, max_h), (40, 40, 40))
    if clahe_boost:
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        im = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    if draw_box is not None:
        x1, y1, x2, y2 = draw_box
        t = max(3, int(round(max(h, w) / 260.0)))
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 220, 0), t)
    sc = min(max_w / w, max_h / h)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = Image.new('RGB', (max_w, max_h), (242, 242, 242))
    canvas.paste(Image.fromarray(resized), ((max_w - nw) // 2, (max_h - nh) // 2))
    return canvas


def make_grid(title, items, out_path, cols=5, tile_w=380, tile_h=245, clahe_boost=False):
    if not items:
        return
    FT, FS, FX = load_font(22), load_font(12), load_font(11)
    n = len(items)
    rn = math.ceil(n / cols)
    pad, hdr, cap_h = 8, 44, 44
    W = cols * (tile_w + pad) + pad
    H = hdr + rn * (tile_h + cap_h + pad) + pad
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 4, 10), f'{title}  (n={n})', fill=(15, 15, 15), font=FT)
    for i, (path, l1, l2) in enumerate(items):
        r, c = divmod(i, cols)
        x = pad + c * (tile_w + pad)
        y = hdr + r * (tile_h + cap_h + pad)
        canvas.paste(read_rgb(path, tile_w, tile_h, clahe_boost=clahe_boost), (x, y))
        draw.rectangle([x, y, x + tile_w - 1, y + tile_h - 1], outline=(185, 185, 185), width=1)
        draw.text((x + 2, y + tile_h + 3), l1[:58], fill=(10, 10, 10), font=FS)
        draw.text((x + 2, y + tile_h + 20), l2[:62], fill=(60, 60, 100), font=FX)
    canvas.save(out_path, quality=88, optimize=True)
    print(f'  saved {os.path.basename(out_path)} ({W}x{H}, {n} tiles)', flush=True)


def make_pair_grid(title, pairs, out_path, cols=4, img_w=230, img_h=155):
    if not pairs:
        return
    FT, FS = load_font(22), load_font(11)
    n = len(pairs)
    rn = math.ceil(n / cols)
    pw = img_w * 2 + 4
    pad, hdr, cap_h = 8, 44, 28
    W = cols * (pw + pad) + pad
    H = hdr + rn * (img_h + cap_h + pad) + pad
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 4, 10), f'{title}  (n={n} pairs)', fill=(15, 15, 15), font=FT)
    for i, (pa, pb, box_a, cap) in enumerate(pairs):
        r, c = divmod(i, cols)
        x = pad + c * (pw + pad)
        y = hdr + r * (img_h + cap_h + pad)
        canvas.paste(read_rgb(pa, img_w, img_h, draw_box=box_a), (x, y))
        canvas.paste(read_rgb(pb, img_w, img_h), (x + img_w + 4, y))
        draw.rectangle([x, y, x + pw - 1, y + img_h - 1], outline=(130, 130, 160), width=1)
        draw.text((x + 2, y + img_h + 5), cap[:72], fill=(15, 15, 15), font=FS)
    canvas.save(out_path, quality=86, optimize=True)
    print(f'  saved {os.path.basename(out_path)} ({W}x{H}, {n} pairs)', flush=True)


def ncc64(pa, pb):
    ia = cv2.imread(pa, cv2.IMREAD_GRAYSCALE)
    ib = cv2.imread(pb, cv2.IMREAD_GRAYSCALE)
    if ia is None or ib is None:
        return -1.0
    a = cv2.resize(ia, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(ib, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    return float((a * b).sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-6))


def main():
    t0 = time.time()
    with open(f'{OUT}/secondary_audit_6421.csv', 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    assert n == 6421, f'Expected 6421 rows, got {n}'

    with open(f'{OUT}/unified_crop_plan.csv', 'r', encoding='utf-8') as f:
        p1_map = {int(r['cand_idx']): r for r in csv.DictReader(f)}

    # =========================================================================
    # A. Execute verified SECOND-PASS lossless edge crops + residual OCR check
    # =========================================================================
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR(use_det=True, use_cls=False, use_rec=True,
                   intra_op_num_threads=4, inter_op_num_threads=1,
                   det_limit_side_len=1440, det_limit_type='max',
                   det_thresh=0.25, det_box_thresh=0.45)

    p2_dir = os.path.join(OUT, 'staging_crops_p2')
    os.makedirs(p2_dir, exist_ok=True)
    p2_pairs_vis = []
    p2_residuals = []
    p2_info = {}  # ci -> (work_path, cw, ch, cum_xyxy_str)

    PAD2 = 0.014
    print(f'[PASS2] Cropping & verifying {len(PASS2_CROPS)} newly flagged edge watermark/OSD images...', flush=True)
    for ci, mode in sorted(PASS2_CROPS.items()):
        r = rows[ci]
        in_p = r['work_path']
        im = cv2.imread(in_p, cv2.IMREAD_COLOR)
        assert im is not None, f'Cannot read {in_p}'
        h, w = im.shape[:2]
        ct = cb = cl = cr = 0.0
        if isinstance(mode, tuple) and mode[0] == 'fixed':
            _, ct, cb, cl, cr = mode
        else:
            hits = json.loads(r.get('hr_ocr_json', '[]') or '[]')
            for hit in hits:
                st = hit.get('strip', '')
                bx1, by1, bx2, by2 = hit.get('box', [0, 0, 0, 0])
                if mode == 'auto_top' and st == 'top' and by2 <= 0.16:
                    ct = max(ct, by2 + PAD2)
                elif mode == 'auto_bot' and st == 'bot' and by1 >= 0.84:
                    cb = max(cb, (1.0 - by1) + PAD2)
            # Special fallback if box was slightly wider
            if ct == 0.0 and mode == 'auto_top':
                ct = 0.075
            if cb == 0.0 and mode == 'auto_bot':
                cb = 0.075
        # Extra slight bump for #3161 (shipol line right above 中国船舶在线)
        if ci == 3161:
            cb = max(cb, 0.095)
        x1 = int(round(w * cl))
        y1 = int(round(h * ct))
        x2 = int(round(w * (1.0 - cr)))
        y2 = int(round(h * (1.0 - cb)))
        cropped = im[y1:y2, x1:x2]
        ch, cw = cropped.shape[:2]
        dst_dir = os.path.join(p2_dir, r['source'])
        os.makedirs(dst_dir, exist_ok=True)
        out_p = os.path.join(dst_dir, f"{r['source']}__{safe_fname(r['source'], r['rel_path'], force_png=True)}")
        cv2.imwrite(out_p, cropped, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])

        # Compute cumulative box in original coordinates
        if ci in p1_map:
            ox1, oy1 = int(p1_map[ci]['x1']), int(p1_map[ci]['y1'])
        else:
            ox1, oy1 = 0, 0
        cum = (ox1 + x1, oy1 + y1, ox1 + x2, oy1 + y2)
        p2_info[ci] = (out_p, cw, ch, f'{cum[0]},{cum[1]},{cum[2]},{cum[3]}', round(ct + cb + cl + cr, 4))

        # Re-run high-res OCR on the newly cropped edge!
        res_txt = []
        if ct > 0:
            st_im = cropped[:max(32, int(ch * 0.10)), :]
            ores, _ = ocr(st_im)
            if ores:
                for _, t, s in ores:
                    if float(s) >= 0.65 and len(str(t).strip()) >= 2:
                        res_txt.append(f'top:{t}({s:.2f})')
        if cb > 0:
            st_im = cropped[max(0, ch - max(32, int(ch * 0.10))):, :]
            ores, _ = ocr(st_im)
            if ores:
                for _, t, s in ores:
                    if float(s) >= 0.65 and len(str(t).strip()) >= 2:
                        res_txt.append(f'bot:{t}({s:.2f})')
        if res_txt:
            p2_residuals.append((ci, r['source'], os.path.basename(r['rel_path']), ' | '.join(res_txt)))

        p2_pairs_vis.append((in_p, out_p, (x1, y1, x2, y2),
                             f"#{ci} {r['source'][:10]}/{os.path.basename(r['rel_path'])[:18]} t={ct:.2f} b={cb:.2f} ({cw}x{ch})"))

    print(f'[PASS2] Done {len(p2_info)} images. Residual OCR hits after pass-2 crop: {len(p2_residuals)}', flush=True)
    for item in p2_residuals:
        print('   RESIDUAL:', item, flush=True)

    # =========================================================================
    # B. Also build final image working path / dims per candidate
    # =========================================================================
    final_path = []
    final_w = []
    final_h = []
    crop_pass = []
    crop_box_str = []
    for ci, r in enumerate(rows):
        if ci in p2_info:
            wp, cw, ch, cstr, _ = p2_info[ci]
            final_path.append(wp)
            final_w.append(cw)
            final_h.append(ch)
            crop_pass.append(2 if int(r['cropped']) == 1 else 2)
            crop_box_str.append(cstr)
        elif int(r['cropped']) == 1:
            final_path.append(r['work_path'])
            final_w.append(int(r['work_w']))
            final_h.append(int(r['work_h']))
            crop_pass.append(1)
            cp = p1_map[ci]
            crop_box_str.append(f"{cp['x1']},{cp['y1']},{cp['x2']},{cp['y2']}")
        else:
            final_path.append(r['abs_path'])
            final_w.append(int(r['width']))
            final_h.append(int(r['height']))
            crop_pass.append(0)
            crop_box_str.append('')

    # =========================================================================
    # C. Apply secondary cleaning rules R1 -> R5 (before greedy dedup R6)
    # =========================================================================
    rejected = {}  # ci -> (rule, reason, detail)
    for ci, r in enumerate(rows):
        # R1: Manual visually-verified rejects
        if ci in MANUAL_REJECT:
            rejected[ci] = ('R1_visual_audit', MANUAL_REJECT[ci], '')
            continue

        # R2: Zero-leakage against holdout_downstream_eval (26) & verified real_hazy (499)
        ho_s = fval(r, 'sec_ho_max_sim')
        if ho_s >= 0.850:
            rejected[ci] = ('R2_holdout_leak', 'near_holdout_lars_val', f'{ho_s:.4f}:{r["sec_ho_nn_key"]}')
            continue
        re_s = fval(r, 'sec_real_max_sim')
        if re_s >= 0.880:
            rejected[ci] = ('R2_real_hazy_overlap', 'same_seq_verified_real_hazy', f'{re_s:.4f}:{r["sec_real_nn_key"]}')
            continue

        # R3: Post-crop geometry guard
        w, h = final_w[ci], final_h[ci]
        ms = min(w, h)
        ar = w / max(h, 1)
        if ms < 440 or ar < 0.88 or ar > 2.85:
            rejected[ci] = ('R3_postcrop_geometry', 'postcrop_too_small_or_aspect', f'{w}x{h} ar={ar:.2f}')
            continue

        # R4: Calibrated strict haze-free gate (S12, S13, S14, S19)
        fade = fval(r, 'fade_384')
        pfog = fval(r, 'v2_p_real_fog')
        phz = fval(r, 'p_hazy_zs')
        dcl = fval(r, 'dc_low_mean')
        lstd = fval(r, 'low_luma_std')
        hs = haze_score(r)
        if pfog >= 0.71 and fade >= 0.55:
            rejected[ci] = ('R4_secondary_haze', 'high_siglip_fog', f'fog={pfog:.3f},F={fade:.2f},S={hs:.2f}')
            continue
        if pfog >= 0.66 and (fade >= 1.05 or phz >= 0.45 or dcl >= 0.44):
            rejected[ci] = ('R4_secondary_haze', 'mid_siglip_fog_plus_optics', f'fog={pfog:.3f},F={fade:.2f},hz={phz:.2f},dcl={dcl:.2f}')
            continue
        if phz >= 0.53 and (fade >= 0.90 or pfog >= 0.52):
            rejected[ci] = ('R4_secondary_haze', 'high_clip_hazy_whiteout', f'hz={phz:.3f},fog={pfog:.2f},F={fade:.2f}')
            continue
        if hs >= 2.06:
            rejected[ci] = ('R4_secondary_haze', 'high_composite_haze_score', f'S={hs:.3f},F={fade:.2f},fog={pfog:.2f},dcl={dcl:.2f},std={lstd:.2f}')
            continue
        if fade >= 1.78 and (pfog >= 0.52 or lstd <= 0.06):
            rejected[ci] = ('R4_secondary_haze', 'high_fade_with_fog_or_flat', f'F={fade:.3f},fog={pfog:.2f},std={lstd:.2f}')
            continue

        # R5: Calibrated monochrome / vintage sepia / strong color-cast gate (S11, S22)
        ch = fval(r, 'rgb_ch_diff_mean', 20.0)
        pfl = fval(r, 'v2_p_color_filter_cast')
        la = fval(r, 'lab_a_mean')
        lb = fval(r, 'lab_b_mean')
        grn = fval(r, 'green_cast_idx')
        if ch < 3.6:
            rejected[ci] = ('R5_color_bw_filter', 'monochrome_near_bw', f'ch={ch:.2f}')
            continue
        if pfl >= 0.76:
            rejected[ci] = ('R5_color_bw_filter', 'strong_vintage_or_filter', f'fl={pfl:.3f},la={la:.1f},lb={lb:.1f}')
            continue
        if pfl >= 0.72 and (abs(la) >= 7.5 or abs(lb) >= 16.0):
            rejected[ci] = ('R5_color_bw_filter', 'vintage_filter_plus_tint', f'fl={pfl:.3f},la={la:.1f},lb={lb:.1f}')
            continue
        if la <= -11.5 and grn >= 0.08 and lb <= -7.0:
            rejected[ci] = ('R5_color_bw_filter', 'neon_cyan_cast', f'la={la:.1f},lb={lb:.1f},grn={grn:.3f}')
            continue

    print(f'[FUNNEL] Pre-dedup rejected: {len(rejected)} / {n}', flush=True)

    # =========================================================================
    # D. Rule R6: Exact global SigLIP-384 + post-crop dHash/NCC greedy dedup
    # =========================================================================
    def quality_key(ci):
        r = rows[ci]
        bk = r['v2_final_bucket'].split('/')[-1]
        bk_rank = 0 if bk == 'clean_ready' else (1 if bk == 'border_crop_needed' else 2)
        return (bk_rank, 1 if crop_pass[ci] > 0 else 0, -fval(r, 'musiq'), -min(final_w[ci], final_h[ci]), ci)

    # D1. Post-crop near-exact dHash <= 4 and NCC64 >= 0.965 (same source)
    with open(f'{OUT}/dhash_same_pairs.json') as f:
        dsp = json.load(f)
    for p in dsp:
        a, b = int(p['a_idx']), int(p['b_idx'])
        if a in rejected or b in rejected:
            continue
        if rows[a]['source'] != rows[b]['source']:
            continue
        c = ncc64(final_path[a], final_path[b])
        if c >= 0.965:
            keep, drop = (a, b) if quality_key(a) <= quality_key(b) else (b, a)
            rejected[drop] = ('R6_secondary_dedup', 'postcrop_dhash_ncc_exact',
                              f'ncc={c:.4f},dup_of=#{keep}:{rows[keep]["source"]}/{rows[keep]["rel_path"]}')

    # D2. Load full centered SigLIP-SO400M-384 embeddings for exact similarity among ALL survivors
    key_to_emb = {}
    for scsv in sorted(glob.glob(os.path.join(POOL_V2, 'manifests/siglip_shards/siglip_s*.csv'))):
        embs = np.load(scsv.replace('.csv', '_emb.npy'))
        with open(scsv, 'r', encoding='utf-8') as f:
            for r, e in zip(csv.DictReader(f), embs):
                key_to_emb[(r['source'], r['rel_path'])] = e
    all_e = np.stack(list(key_to_emb.values()), axis=0).astype(np.float32)
    mu = all_e.mean(axis=0, keepdims=True)
    del all_e

    surv = [ci for ci in range(n) if ci not in rejected]
    surv_e = np.stack([key_to_emb[(rows[ci]['source'], rows[ci]['rel_path'])].astype(np.float32) for ci in surv], axis=0)
    surv_e -= mu
    surv_e /= np.clip(np.linalg.norm(surv_e, axis=1, keepdims=True), 1e-8, None)

    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    te = torch.from_numpy(surv_e).to(dev)
    sim_m = (te @ te.T).cpu().numpy()
    np.fill_diagonal(sim_m, -1.0)

    # Sort survivors by quality_key ascending (highest quality first -> greedy keep)
    order = sorted(range(len(surv)), key=lambda pos: quality_key(surv[pos]))
    dropped_pos = set()
    srcs_s = [rows[ci]['source'] for ci in surv]
    for pos in order:
        if pos in dropped_pos:
            continue
        ci = surv[pos]
        sa = srcs_s[pos]
        row_sim = sim_m[pos]
        cand_js = np.where(row_sim >= 0.870)[0]
        for j in cand_js.tolist():
            if j == pos or j in dropped_pos:
                continue
            sb = srcs_s[j]
            v = float(row_sim[j])
            if sa != sb:
                if v >= 0.870:
                    dropped_pos.add(j)
                    rejected[surv[j]] = ('R6_secondary_dedup', 'cross_src_siglip_ge_0870',
                                         f'sim={v:.4f},dup_of=#{ci}:{sa}/{rows[ci]["rel_path"]}')
            else:
                th = 0.900 if sa in FIXED_CAM_SRCS else 0.915
                if v >= th:
                    dropped_pos.add(j)
                    rejected[surv[j]] = ('R6_secondary_dedup', f'same_src_siglip_ge_{int(th*1000)}',
                                         f'sim={v:.4f},dup_of=#{ci}:{sa}/{rows[ci]["rel_path"]}')

    # Final accepted list & fresh union-find scene clustering (SigLIP >= 0.860)
    kept_pos = [pos for pos in range(len(surv)) if pos not in dropped_pos]
    kept_cis = [surv[pos] for pos in kept_pos]
    print(f'[FUNNEL] Final KEPT: {len(kept_cis)} / {n}  (total rejected: {len(rejected)})', flush=True)

    # Compute exact max residual pairwise sim on kept set!
    sub_sim = sim_m[np.ix_(kept_pos, kept_pos)]
    np.fill_diagonal(sub_sim, -1.0)
    k_srcs = [rows[ci]['source'] for ci in kept_cis]
    max_same_fixed = max_same_gen = max_cross = -1.0
    # Union-find at 0.860
    parent = list(range(len(kept_cis)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    iu, ju = np.where(np.triu(sub_sim, k=1) >= 0.800)
    for a, b in zip(iu.tolist(), ju.tolist()):
        v = float(sub_sim[a, b])
        if k_srcs[a] == k_srcs[b]:
            if k_srcs[a] in FIXED_CAM_SRCS:
                if v > max_same_fixed:
                    max_same_fixed = v
            else:
                if v > max_same_gen:
                    max_same_gen = v
        else:
            if v > max_cross:
                max_cross = v
        if v >= 0.860:
            union(a, b)

    root_to_cid = {}
    new_cids = []
    for i in range(len(kept_cis)):
        rt = find(i)
        if rt not in root_to_cid:
            root_to_cid[rt] = f'mhv2_sc_{len(root_to_cid):05d}'
        new_cids.append(root_to_cid[rt])

    print(f'[VERIFY-SIM] Kept max pairwise SigLIP -> fixed_same={max_same_fixed:.4f}, gen_same={max_same_gen:.4f}, cross={max_cross:.4f}, unique_clusters={len(root_to_cid)}', flush=True)

    # =========================================================================
    # E. Materialize /home/xieyuhang/Learn/BasicSR/datasets/MaritimeHazeV2/clear/
    # =========================================================================
    if os.path.exists(MHV2_CLEAR):
        shutil.rmtree(MHV2_CLEAR)
    os.makedirs(MHV2_CLEAR, exist_ok=True)
    os.makedirs(MHV2_MAN, exist_ok=True)

    kept_manifest = []
    used_names = defaultdict(set)
    n_symlink = 0
    n_cropped_png = 0
    for ki, ci in enumerate(kept_cis):
        r = rows[ci]
        src = r['source']
        dst_dir = os.path.join(MHV2_CLEAR, src)
        os.makedirs(dst_dir, exist_ok=True)
        is_crop = crop_pass[ci] > 0
        fn = safe_fname(src, r['rel_path'], force_png=is_crop)
        if fn in used_names[src]:
            stem, ext = os.path.splitext(fn)
            fn = f'{stem}__id{ci}{ext}'
        used_names[src].add(fn)
        dst_p = os.path.join(dst_dir, fn)
        src_p = final_path[ci]

        if is_crop:
            shutil.copy2(src_p, dst_p)
            n_cropped_png += 1
            storage_mode = 'lossless_cropped_png'
        else:
            rel_target = os.path.relpath(os.path.realpath(src_p), start=dst_dir)
            os.symlink(rel_target, dst_p)
            n_symlink += 1
            storage_mode = 'relative_symlink'

        kept_manifest.append({
            'cand_idx': ci,
            'source': src,
            'clear_rel_path': f'{src}/{fn}',
            'orig_rel_path': r['rel_path'],
            'orig_v2_bucket': r['v2_final_bucket'].split('/')[-1],
            'orig_v2_reason': r['v2_decision_reason'],
            'storage_mode': storage_mode,
            'crop_pass': crop_pass[ci],
            'crop_box_orig_xyxy': crop_box_str[ci],
            'orig_w': r['width'],
            'orig_h': r['height'],
            'width': final_w[ci],
            'height': final_h[ci],
            'min_side': min(final_w[ci], final_h[ci]),
            'aspect_ratio': round(final_w[ci] / max(final_h[ci], 1), 4),
            'v2_scene_cluster_id': r['v2_scene_cluster_id'],
            'mhv2_scene_cluster_id': new_cids[ki],
            'fade_384': r['fade_384'],
            'v2_p_real_fog': r['v2_p_real_fog'],
            'p_hazy_zs': r['p_hazy_zs'],
            'dc_low_mean': r['dc_low_mean'],
            'low_luma_std': r['low_luma_std'],
            'composite_haze_s': round(haze_score(r), 4),
            'v2_p_center_watermark': r['v2_p_center_watermark'],
            'v2_p_synthetic_cgi_art': r['v2_p_synthetic_cgi_art'],
            'v2_p_lens_dirty_rain': r['v2_p_lens_dirty_rain'],
            'v2_p_color_filter_cast': r['v2_p_color_filter_cast'],
            'v2_p_harsh_sun_glare': r['v2_p_harsh_sun_glare'],
            'musiq': r['musiq'],
            'ship_max_ratio': r['ship_max_ratio'],
            'sky_sat_mean': r['sky_sat_mean'],
            'rgb_ch_diff_mean': r['rgb_ch_diff_mean'],
            'post_dhash': r['post_dhash'],
            'sec_ho_max_sim': r['sec_ho_max_sim'],
            'sec_real_max_sim': r['sec_real_max_sim'],
            'sec_ref5469_max_sim': r['sec_ref5469_max_sim'],
        })

    with open(f'{MHV2_MAN}/clear_manifest.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(kept_manifest[0].keys()))
        w.writeheader()
        w.writerows(kept_manifest)

    with open(f'{MHV2_MAN}/clear_list.txt', 'w', encoding='utf-8') as f:
        for m in sorted(kept_manifest, key=lambda x: x['clear_rel_path']):
            f.write(m['clear_rel_path'] + '\n')

    rej_rows = []
    for ci in sorted(rejected.keys()):
        r = rows[ci]
        rule, reason, detail = rejected[ci]
        rej_rows.append({
            'cand_idx': ci,
            'source': r['source'],
            'orig_rel_path': r['rel_path'],
            'orig_v2_bucket': r['v2_final_bucket'].split('/')[-1],
            'orig_v2_reason': r['v2_decision_reason'],
            'reject_rule': rule,
            'reject_reason': reason,
            'detail': detail,
            'fade_384': r['fade_384'],
            'v2_p_real_fog': r['v2_p_real_fog'],
            'p_hazy_zs': r['p_hazy_zs'],
            'composite_haze_s': round(haze_score(r), 4),
            'v2_p_color_filter_cast': r['v2_p_color_filter_cast'],
            'rgb_ch_diff_mean': r['rgb_ch_diff_mean'],
            'musiq': r['musiq'],
        })
    with open(f'{MHV2_MAN}/clear_rejected_audit.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rej_rows[0].keys()))
        w.writeheader()
        w.writerows(rej_rows)

    # Summary JSON
    by_rule = Counter(x['reject_rule'] for x in rej_rows)
    by_src_kept = Counter(x['source'] for x in kept_manifest)
    by_src_orig = Counter(r['source'] for r in rows)
    by_bk_kept = Counter(x['orig_v2_bucket'] for x in kept_manifest)
    by_bk_orig = Counter(r['v2_final_bucket'].split('/')[-1] for r in rows)
    kept_ref_max = max(float(x['sec_ref5469_max_sim']) for x in kept_manifest)
    kept_ho_max = max(float(x['sec_ho_max_sim']) for x in kept_manifest)
    kept_re_max = max(float(x['sec_real_max_sim']) for x in kept_manifest)

    summary = {
        'input_total_excl_holdout': n,
        'holdout_lars_v1_excluded': 26,
        'kept_total': len(kept_manifest),
        'rejected_total': len(rej_rows),
        'kept_retention_pct': round(100.0 * len(kept_manifest) / n, 2),
        'storage_relative_symlinks': n_symlink,
        'storage_lossless_cropped_pngs': n_cropped_png,
        'pass2_crops_executed': len(p2_info),
        'pass2_ocr_residuals': p2_residuals,
        'unique_mhv2_scene_clusters': len(root_to_cid),
        'max_pairwise_siglip_fixed_same': round(max_same_fixed, 4),
        'max_pairwise_siglip_gen_same': round(max_same_gen, 4),
        'max_pairwise_siglip_cross': round(max_cross, 4),
        'max_sim_vs_holdout_lars26': round(kept_ho_max, 4),
        'max_sim_vs_real_hazy_499': round(kept_re_max, 4),
        'max_sim_vs_ref5469': round(kept_ref_max, 4),
        'by_origin_bucket_orig': dict(sorted(by_bk_orig.items())),
        'by_origin_bucket_kept': dict(sorted(by_bk_kept.items())),
        'rejected_by_rule': dict(sorted(by_rule.items())),
        'by_source': {
            s: {'orig': by_src_orig[s], 'kept': by_src_kept.get(s, 0), 'dropped': by_src_orig[s] - by_src_kept.get(s, 0)}
            for s in sorted(by_src_orig.keys())
        },
        'kept_quantiles': {
            col: {
                qname: round(float(np.quantile([float(x[col]) for x in kept_manifest], q)), 4)
                for qname, q in [('min', 0.0), ('p50', 0.5), ('p95', 0.95), ('max', 1.0)]
            }
            for col in ['fade_384', 'v2_p_real_fog', 'p_hazy_zs', 'composite_haze_s', 'musiq', 'min_side', 'rgb_ch_diff_mean', 'v2_p_color_filter_cast', 'v2_p_center_watermark']
        },
        'elapsed_sec': round(time.time() - t0, 1),
    }
    with open(f'{MHV2_MAN}/clear_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('\n=== MARITIMEHAZE V2 CLEAR SUMMARY ===')
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    # =========================================================================
    # F. Final verification contact sheets (S23-S26)
    # =========================================================================
    print('\n[SHEETS] Building final verification sheets S23-S26...', flush=True)
    # S23: Second-pass crops before -> after (split 2 halves or 32 pairs on S23a + rest on S23b)
    make_pair_grid('S23a: Pass-2 Edge Crops BEFORE (green) -> AFTER (part 1/2)',
                   p2_pairs_vis[:32], f'{SHEETS}/S23a_pass2_crops_p1.jpg', cols=4, img_w=230, img_h=150)
    make_pair_grid('S23b: Pass-2 Edge Crops BEFORE (green) -> AFTER (part 2/2)',
                   p2_pairs_vis[32:], f'{SHEETS}/S23b_pass2_crops_p2.jpg', cols=4, img_w=230, img_h=150)

    # S24: Remaining web-source images with highest v2_p_center_watermark (CLAHE boosted!)
    web_srcs = {'marine_obj_insseg', 'marishipinsseg', 'small_shipinsseg', 'mcships_lite'}
    rem_web_wm = sorted([m for m in kept_manifest if m['source'] in web_srcs],
                        key=lambda x: -float(x['v2_p_center_watermark']))[:40]
    make_grid('S24: CLAHE check of top-40 remaining web-source images by p_center_watermark',
              [(os.path.join(MHV2_CLEAR, m['clear_rel_path']),
                f"#{m['cand_idx']} pwm={float(m['v2_p_center_watermark']):.3f} [{m['source'][:10]}]",
                f"crop={m['crop_pass']} {os.path.basename(m['clear_rel_path'])[:32]}") for m in rem_web_wm],
              f'{SHEETS}/S24_remaining_web_top_wm_clahe.jpg', cols=5, clahe_boost=True)

    # S25: Stratified random 40 from FINAL datasets/MaritimeHazeV2/clear/
    rng = random.Random(20261206)
    by_s = defaultdict(list)
    for m in kept_manifest:
        by_s[m['source']].append(m)
    sample_kept = []
    # Guarantee at least 1-2 per source, rest proportional
    for s in sorted(by_s.keys()):
        pool = list(by_s[s])
        rng.shuffle(pool)
        sample_kept.extend(pool[:min(2, len(pool))])
    rem_pool = [m for m in kept_manifest if m not in sample_kept]
    rng.shuffle(rem_pool)
    sample_kept.extend(rem_pool[:max(0, 40 - len(sample_kept))])
    sample_kept = sample_kept[:40]
    make_grid('S25: Stratified Random 40 from FINAL MaritimeHazeV2/clear/',
              [(os.path.join(MHV2_CLEAR, m['clear_rel_path']),
                f"#{m['cand_idx']} [{m['source'][:12]}] c={m['crop_pass']} {m['width']}x{m['height']}",
                f"F={float(m['fade_384']):.2f} fog={float(m['v2_p_real_fog']):.2f} M={float(m['musiq']):.0f} ({m['orig_v2_bucket'][:5]})") for m in sample_kept],
              f'{SHEETS}/S25_final_mhv2_clear_random40.jpg', cols=5)

    # S26: Sample 35 rejected by automated R4_haze / R5_color to confirm precision (low false reject!)
    r4_list = [x for x in rej_rows if x['reject_rule'] == 'R4_secondary_haze']
    r5_list = [x for x in rej_rows if x['reject_rule'] == 'R5_color_bw_filter']
    rng.shuffle(r4_list)
    rng.shuffle(r5_list)
    rej_samp = r4_list[:25] + r5_list[:10]
    make_grid('S26: Random Sample of Automated Rejects — R4_haze(25) + R5_color(10)',
              [(final_path[x['cand_idx']],
                f"[{x['reject_rule'][:2]}] #{x['cand_idx']} {x['reject_reason'][:26]}",
                f"{x['source'][:11]} F={float(x['fade_384']):.2f} fog={float(x['v2_p_real_fog']):.2f} S={x['composite_haze_s']:.2f} fl={float(x['v2_p_color_filter_cast']):.2f}") for x in rej_samp],
              f'{SHEETS}/S26_auto_rejected_precision_35.jpg', cols=5)

    print('=== STEP 4 COMPLETE ===', flush=True)


if __name__ == '__main__':
    main()
