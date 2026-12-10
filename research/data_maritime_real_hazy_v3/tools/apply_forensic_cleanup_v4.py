#!/usr/bin/env python3
"""Apply V4 visually-verified forensic cleanup atomically to MaritimeRealHazy_V3_Staging.

Reads current files from `final_dst_rel` inside `manifests/all_candidates_final_3folders.csv`
and scores from `manifests/v4_forensic_wm_synth_4465.csv`.

NEVER modifies raw source datasets, NEVER touches `MaritimeHazeV2/real_hazy`,
NEVER touches `manual_screening_decisions.json.bak_20261208_224608`.

Stages everything into `_reorg_v4/{chosen,clean,rejected}` via symlinks (uncropped)
and hardlinks (existing cropped PNGs) + lossless PNG writes (12 new bottom-edge crops).
Verifies exact total == 5,837, broken == 0, and every new crop decodes cleanly with
min_side >= 448 BEFORE swapping into `{chosen,clean,rejected}`.
"""
import csv
import json
import os
import shutil
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

cv2.setNumThreads(0)

STAGE = '/home/xieyuhang/Learn/BasicSR/datasets/MaritimeRealHazy_V3_Staging'
IN_CSV = os.path.join(STAGE, 'manifests/all_candidates_final_3folders.csv')
V4_CSV = os.path.join(STAGE, 'manifests/v4_forensic_wm_synth_4465.csv')
DEC_CUR = os.path.join(STAGE, 'manifests/manual_screening_decisions.json')
DEC_BAK_V4 = os.path.join(STAGE, 'manifests/manual_screening_decisions.v4_forensic_clean.json')
DEC_PRE_V4 = os.path.join(STAGE, 'manifests/manual_screening_decisions.pre_v4_bak.json')
AUDIT_DIR = os.path.join(STAGE, 'visual_audits/v4_post_clean')

# 1. Confirmed unremovable / stock / post-crop-<448 watermarked files (exact final_dst_rel)
CONFIRMED_WM_REJECT = {
    # Hollow/translucent center `dreamstime.` stock watermarks (7)
    'clean/foggy_shipinsseg_realfog/train__fog-5.jpg': 'v4_center_dreamstime_hollow_wm',
    'clean/foggy_shipinsseg_realfog/train__fog-125.jpg': 'v4_center_dreamstime_hollow_wm',
    'clean/marine_obj_insseg/Boat-Train__pic__00099.jpg': 'v4_center_dreamstime_hollow_wm',
    'clean/marine_obj_insseg/Boat-Train__pic__00113.jpg': 'v4_center_dreamstime_hollow_wm',
    'clean/marine_obj_insseg/Boat-Train__pic__00859.jpg': 'v4_center_dreamstime_hollow_wm',
    'clean/marine_obj_insseg/Boat-Train__pic__02217.jpg': 'v4_center_dreamstime_hollow_wm',
    'clean/marine_obj_insseg/Boat-Train__pic__02230.jpg': 'v4_center_dreamstime_hollow_wm',
    # Tiled diagonal `huitu.com` (汇图网) watermark (1)
    'clean/marine_obj_insseg/Boat-Train__pic__00563_crop.png': 'v4_tiled_huitu_stock_wm',
    # Agency / unremovable / duplicate / post-crop-<448 watermarks (12)
    'clean/marine_obj_insseg/Boat-Train__pic__02895.jpg': 'v4_quanjing_stock_wm',
    'clean/mcships_lite/008487_crop.png': 'v4_red_cn_wm_and_dup_of_006201',
    'clean/owh_mixed_clear/Mist_04586_crop.png': 'v4_hull_ghost_watermark_overlay',
    'clean/owh_accv2020_hazy/1023.jpg': 'v4_goibibo_logo_wm_640x480',
    'clean/owh_accv2020_hazy/1572.jpg': 'v4_corner_box_wm_640x480',
    'clean/owh_accv2020_hazy/347_crop.png': 'v4_residual_cn_wm_after_crop',
    'clean/owh_accv2020_hazy/835.jpg': 'v4_bottom_znbrod2016_wm_640x480',
    'clean/owh_accv2020_clean/2085.jpg': 'v4_blogspot_url_wm_would_be_lt448',
    'clean/owh_accv2020_clean/257.jpg': 'v4_blogspot_url_wm_would_be_lt448',
    'clean/marine_obj_insseg/Boat-Train__pic__02496.jpg': 'v4_bdoor_url_wm_would_be_lt448',
    'clean/owh_mixed_clear/Mist_01335.jpg': 'v4_bottom_sig_wm_would_be_lt448',
    'clean/owh_mixed_clear/Mist_07604.jpg': 'v4_bottom_kortsen_sig_would_be_lt448',
}

# 2. Easily croppable bottom-edge photographer signature / URL / caption strip (strict post-crop min_side >= 448!)
NEW_BOTTOM_CROPS = {
    # exact final_dst_rel -> (crop_bot_frac, note)
    'clean/foggy_shipinsseg_realfog/train__fog-18.jpg': (0.140, 'crop_bot_troy_stapek_sig'),
    'clean/owh_mixed_clear/Dense_03975.jpg': (0.125, 'crop_bot_marc_piche_2012'),
    'clean/owh_mixed_clear/Dense_04297.jpg': (0.085, 'crop_bot_g_cailler_sig'),
    'clean/owh_mixed_clear/Dense_08049.jpg': (0.060, 'crop_bot_fu_photo_credit'),
    'clean/owh_mixed_clear/Mist_00296.jpg': (0.085, 'crop_bot_quicknet_nl_url'),
    'clean/owh_mixed_clear/Moderate_01958.jpg': (0.055, 'crop_bot_quicknet_nl_url'),
    'clean/owh_mixed_clear/Moderate_03242.jpg': (0.068, 'crop_bot_themis_orange_text'),
    'clean/owh_mixed_clear/Dense_03625.jpg': (0.065, 'crop_bot_shaktinphoto_fr_url'),
    'clean/owh_mixed_clear/Dense_05836.jpg': (0.060, 'crop_bot_jeppe_hagelback_bar'),
    'clean/owh_mixed_clear/Dense_07057.jpg': (0.105, 'crop_bot_g_cailler_sig'),
    'clean/owh_mixed_clear/Mist_02399.jpg': (0.080, 'crop_bot_gilbert_cailler_sig'),
    'clean/owh_mixed_clear/Mist_03080.jpg': (0.050, 'crop_bot_frank_behrends_sig'),
}

# 3. Clean dry-dome `waterscenes_mini` basenames verified on X01a/X01b (all other 59 have white wet-lens condensation smears!)
WATERSCENES_DRY_KEEP = {
    '10783.jpg', '36912.jpg', '36142.jpg', '27693.jpg', '31750.jpg',
    '01853.jpg', '24532.jpg', '10147.jpg', '53468.jpg', '30806.jpg',
    '09300.jpg', '46520.jpg', '16705.jpg', '40052.jpg', '53375.jpg',
    '51122.jpg', '19747.jpg', '00850.jpg', '45028_crop.png', '49849.jpg',
    '43334_crop.png',
}

# 4. Individual visually confirmed raindrop-on-lens images outside c_suspect
CONFIRMED_LENS_DROP_REJECT = {
    'chosen/wutdet_partA/0060380_crop.png': 'v4_lens_raindrop_chosen_wutdet',
    'clean/owh_accv2020_hazy/1660.jpg': 'v4_lens_raindrops_top_half',
}

# 5. Visually confirmed non-fog / smoke / fireboat spray / waterfall / B&W / heavy cast / dup / test-split
CONFIRMED_NON_FOG_REJECT = {
    # External test split hygiene
    'clean/owh_accv2020_natural_test/100.jpg': 'v4_natural_test_split_hygiene',
    # Exact duplicate missed across crop boundary (matches chosen/owh_accv2020_hazy/1317.jpg)
    'clean/owh_accv2020_hazy/1374_crop.png': 'v4_exact_dup_of_chosen_1317',
    # Naval warship artificial smoke screens (2)
    'clean/foggy_shipinsseg_realfog/train__fog-103.jpg': 'v4_naval_smoke_screen_not_fog',
    'clean/foggy_shipinsseg_realfog/train__fog-77.jpg': 'v4_naval_smoke_screen_not_fog',
    # Fireboat water-cannon spray plumes mislabeled as fog (12)
    'clean/owh_mixed_clear/Dense_08841.jpg': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Dense_08842.jpg': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Dense_08867.jpg': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Mist_08665.jpg': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Mist_08674.jpg': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Mist_08730.jpg': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Mist_08871.jpg': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Mist_08875.jpg': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Moderate_09057.jpg': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Moderate_09058_crop.png': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Moderate_04632_crop.png': 'v4_fireboat_water_spray_not_fog',
    'clean/owh_mixed_clear/Moderate_04635.jpg': 'v4_fireboat_water_spray_not_fog',
    # Dam spillway / waterfall / rafting splash (3)
    'clean/owh_accv2020_hazy/723.jpg': 'v4_dam_spillway_spray_not_fog',
    'clean/owh_accv2020_hazy/483.jpg': 'v4_niagara_waterfall_spray_not_fog',
    'clean/owh_accv2020_hazy/460.jpg': 'v4_whitewater_rafting_splash',
    # Pure grayscale / B&W (3, rgb_diff_p95 == 2.0)
    'clean/marishipinsseg/trainboat__train__2019_000029.jpg': 'v4_pure_bw_grayscale',
    'clean/marishipinsseg/trainboat__train__2019_000038.jpg': 'v4_pure_bw_grayscale',
    'clean/marishipinsseg/trainboat__train__2019_000069.jpg': 'v4_pure_bw_grayscale',
    # Extreme electric-blue cast & direct blazing sun disk (2)
    'clean/foggy_shipinsseg_realfog/train__fog-128.jpg': 'v4_extreme_blue_color_cast',
    'clean/small_shipinsseg/2022testboat__JPEGImages__small_train_000049.jpg': 'v4_direct_sun_glare_cast',
    # Non-scene / occluded / non-maritime outliers spotted visually (4)
    'clean/owh_accv2020_hazy/1842.jpg': 'v4_topdown_seaweed_no_horizon',
    'clean/owh_accv2020_hazy/1456.jpg': 'v4_dense_crowd_no_water',
    'clean/owh_accv2020_hazy/1587.jpg': 'v4_snowy_forest_road_no_water',
    'clean/wsodd/192.168.0.64_01_20201012165907594.jpg': 'v4_yellow_cone_occluding_lens',
    # Crisp sunny white cliffs (no fog)
    'clean/marine_obj_insseg/Boat-Train__pic__08801.jpg': 'v4_clear_sunny_blue_sky_nofog',
}


def is_fake_foggy_prefix(bn):
    bl = bn.lower()
    return ('fog-dsc' in bl) or ('fog-img' in bl) or ('fog-vl' in bl) or ('shenghai168' in bl)


def build_crop_verify_sheet(crop_records, out_path):
    """Side-by-side BEFORE (with red crop line) vs AFTER (bottom strip zoomed) proof sheet."""
    if not crop_records:
        return
    cols = 2  # each item = (before, after) pair side by side -> 4 images per row
    tw, th = 360, 240
    zh = 44
    lh = 28
    pair_w = tw * 2 + 12
    cell_h = th + zh + lh + 10
    nrows = (len(crop_records) + cols - 1) // cols
    hdr = 32
    canvas = Image.new('RGB', (cols * (pair_w + 10) + 10, nrows * cell_h + hdr + 10), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), 'V4 NEW LOSSLESS BOTTOM CROPS — BEFORE (red line) vs AFTER (post-crop bottom zoom)  (n=%d)' % len(crop_records), fill=(255, 230, 100))

    for i, rec in enumerate(crop_records):
        rr, cc = i // cols, i % cols
        x0 = 10 + cc * (pair_w + 10)
        y0 = hdr + rr * cell_h

        bef = cv2.cvtColor(cv2.imread(rec['src_abs']), cv2.COLOR_BGR2RGB)
        aft = cv2.cvtColor(cv2.imread(rec['dst_abs']), cv2.COLOR_BGR2RGB)
        bh, bw = bef.shape[:2]
        ah, aw = aft.shape[:2]
        cut_y = ah

        # Draw bright red crop line on BEFORE copy
        bef_l = bef.copy()
        lw = max(2, int(round(bh * 0.006)))
        bef_l[max(0, cut_y - lw):min(bh, cut_y + lw), :] = (255, 45, 45)

        def fit_img(rgb):
            ih, iw = rgb.shape[:2]
            sc = min(tw / float(iw), th / float(ih))
            nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
            rs = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            box = np.full((th, tw, 3), 30, dtype=np.uint8)
            ox, oy = (tw - nw) // 2, (th - nh) // 2
            box[oy:oy + nh, ox:ox + nw] = rs
            return Image.fromarray(box)

        canvas.paste(fit_img(bef_l), (x0, y0))
        canvas.paste(fit_img(aft), (x0 + tw + 8, y0))

        # Zoom bottom 14% of BEFORE (left) & bottom 10% of AFTER (right)
        zb = cv2.resize(bef[int(bh * 0.85):bh, :], (tw, zh - 4), interpolation=cv2.INTER_AREA)
        za = cv2.resize(aft[int(ah * 0.89):ah, :], (tw, zh - 4), interpolation=cv2.INTER_AREA)
        canvas.paste(Image.fromarray(zb), (x0, y0 + th + 2))
        canvas.paste(Image.fromarray(za), (x0 + tw + 8, y0 + th + 2))
        draw.rectangle([x0 - 1, y0 - 1, x0 + pair_w - 3, y0 + th + zh + lh], outline=(90, 195, 130), width=1)
        draw.text((x0 + 4, y0 + th + zh + 3),
                  '%s  %dx%d -> %dx%d  (bot -%.1f%%)  [%s]' % (
                      rec['dst_bn'], bw, bh, aw, ah, rec['frac'] * 100.0, rec['note']),
                  fill=(180, 255, 200))
        draw.text((x0 + 4, y0 + th + zh + 15),
                  'BEFORE bottom 15%%                                      AFTER bottom 11%% (verify ZERO residual!)',
                  fill=(255, 200, 120))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, quality=92)
    print('[verify-sheet] Saved %s (%dx%d)' % (out_path, canvas.width, canvas.height), flush=True)


def materialize_existing(src_path, dst_path):
    """Preserve symlinks as symlinks and regular files (cropped PNGs) via zero-copy hardlinks."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if os.path.islink(src_path):
        target = os.readlink(src_path)
        os.symlink(target, dst_path)
        return 'symlink'
    else:
        os.link(src_path, dst_path)
        return 'hardlink'


def main():
    t0 = time.time()
    # Backup current CSV & decisions defensively (never touch .bak_20261208_224608!)
    pre_csv = IN_CSV.replace('.csv', '.pre_v4_bak.csv')
    if not os.path.isfile(pre_csv):
        shutil.copy2(IN_CSV, pre_csv)
    if os.path.isfile(DEC_CUR) and not os.path.isfile(DEC_PRE_V4):
        shutil.copy2(DEC_CUR, DEC_PRE_V4)

    all_rows = list(csv.DictReader(open(IN_CSV, encoding='utf-8')))
    v4_map = {r['final_dst_rel']: r for r in csv.DictReader(open(V4_CSV, encoding='utf-8'))}
    assert len(all_rows) == 5837, 'Expected 5837 rows, got %d' % len(all_rows)
    assert len(v4_map) == 4465, 'Expected 4465 v4 rows, got %d' % len(v4_map)

    # Verify every explicit key in our dictionaries actually exists in v4_map!
    for dname, d in [
        ('CONFIRMED_WM_REJECT', CONFIRMED_WM_REJECT),
        ('NEW_BOTTOM_CROPS', NEW_BOTTOM_CROPS),
        ('CONFIRMED_LENS_DROP_REJECT', CONFIRMED_LENS_DROP_REJECT),
        ('CONFIRMED_NON_FOG_REJECT', CONFIRMED_NON_FOG_REJECT),
    ]:
        missing = [k for k in d if k not in v4_map]
        assert not missing, 'Missing keys in %s: %s' % (dname, missing)
    print('[v4-apply] All explicit manual/forensic keys verified present in v4_map.', flush=True)

    reorg = os.path.join(STAGE, '_reorg_v4')
    if os.path.exists(reorg):
        shutil.rmtree(reorg)
    os.makedirs(reorg, exist_ok=True)

    stats = Counter()
    reason_stats = Counter()
    crop_records = []
    updated_rows = []
    new_crops_ok = 0
    existing_png_kept = 0

    for r in all_rows:
        cur_top = r['final_top']
        cur_rel = r['final_dst_rel']
        cur_abs = os.path.join(STAGE, cur_rel)
        assert os.path.lexists(cur_abs), 'Missing current file: %s' % cur_abs
        src = r['source']
        bn = os.path.basename(cur_rel)
        ob = r.get('orig_v3_bucket', '')

        new_top = cur_top
        new_bucket = r['final_bucket']
        new_rel = cur_rel
        new_reason = r.get('final_reason', '')
        did_v4_crop = '0'
        v4_crop_bot = '0.0'

        if cur_top in ('chosen', 'clean'):
            vr = v4_map[cur_rel]
            gp01 = float(vr['g_p01'] or 0)
            m_clr = float(vr['m_c_clear_nofog'] or 0)
            bsky = float(vr['blue_sky_frac'] or 0)

            # Precedence 1: Fake uniform white-lift fog (ShipInsseg family)
            if (src == 'foggy_shipinsseg_realfog' and is_fake_foggy_prefix(bn)) or (
                src == 'small_shipinsseg' and (is_fake_foggy_prefix(bn) or gp01 >= 125.0)
            ):
                new_top = 'rejected'
                new_bucket = 'rejected/14_fake_fog_uniform_white_lift'
                new_rel = '%s/%s/%s' % (new_bucket, src, bn)
                tag = 'from_chosen' if cur_top == 'chosen' else 'from_clean'
                if is_fake_foggy_prefix(bn):
                    new_reason = 'v4_fake_fog_prefix_white_lift_%s' % tag
                else:
                    new_reason = 'v4_fake_fog_small_shipinsseg_reindexed_p01_%.0f_%s' % (gp01, tag)
                stats[('moved_fake_fog', cur_top, src)] += 1

            # Precedence 2: Confirmed unremovable / stock / post-crop-<448 watermarks
            elif cur_rel in CONFIRMED_WM_REJECT:
                new_top = 'rejected'
                new_bucket = 'rejected/15_watermark_confirmed_center_or_stock'
                new_rel = '%s/%s/%s' % (new_bucket, src, bn)
                new_reason = CONFIRMED_WM_REJECT[cur_rel]
                stats[('moved_wm_confirmed', cur_top, src)] += 1

            # Precedence 3: Easily croppable bottom-edge signatures / URLs (keep in clean as lossless PNG!)
            elif cur_rel in NEW_BOTTOM_CROPS:
                frac, note = NEW_BOTTOM_CROPS[cur_rel]
                im = cv2.imread(cur_abs, cv2.IMREAD_COLOR)
                assert im is not None, 'Failed to read crop target: %s' % cur_abs
                ih, iw = im.shape[:2]
                new_h = int(round(ih * (1.0 - frac)))
                assert min(iw, new_h) >= 448, 'Crop min_side < 448 for %s: %dx%d' % (cur_rel, iw, new_h)
                cropped = im[:new_h, :, :]
                stem = os.path.splitext(bn)[0]
                if not stem.endswith('_crop'):
                    dst_bn = stem + '_crop.png'
                else:
                    dst_bn = stem + '_v4.png'
                new_top = cur_top
                new_bucket = cur_top
                new_rel = '%s/%s/%s' % (cur_top, src, dst_bn)
                dst_abs = os.path.join(reorg, new_rel)
                os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
                ok = cv2.imwrite(dst_abs, cropped, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                assert ok and os.path.isfile(dst_abs), 'Failed writing %s' % dst_abs
                # Verify decode immediately
                chk = cv2.imread(dst_abs, cv2.IMREAD_COLOR)
                assert chk is not None and chk.shape[:2] == (new_h, iw)
                new_crops_ok += 1
                did_v4_crop = '1'
                v4_crop_bot = '%.4f' % frac
                new_reason = (new_reason + ';' if new_reason else '') + 'v4_' + note
                r['v3_cropped'] = '1'
                r['cropped_w'] = str(iw)
                r['cropped_h'] = str(new_h)
                r['cropped_min_side'] = str(min(iw, new_h))
                r['crop_bot_frac'] = '%.4f' % (float(r.get('crop_bot_frac') or 0) + frac)
                crop_records.append({
                    'src_abs': os.path.realpath(cur_abs),
                    'dst_abs': dst_abs,
                    'dst_bn': dst_bn,
                    'orig_rel': cur_rel,
                    'new_rel': new_rel,
                    'frac': frac,
                    'note': note,
                    'orig_wh': '%dx%d' % (iw, ih),
                    'new_wh': '%dx%d' % (iw, new_h),
                })
                stats[('cropped_kept', cur_top, src)] += 1

            # Precedence 4: Confirmed lens raindrop & wet-lens dome condensation (`waterscenes_mini`)
            elif cur_rel in CONFIRMED_LENS_DROP_REJECT:
                new_top = 'rejected'
                new_bucket = 'rejected/17_rain_lens_or_wet_dome'
                new_rel = '%s/%s/%s' % (new_bucket, src, bn)
                new_reason = CONFIRMED_LENS_DROP_REJECT[cur_rel]
                stats[('moved_rain_confirmed', cur_top, src)] += 1

            elif src == 'waterscenes_mini' and bn not in WATERSCENES_DRY_KEEP:
                new_top = 'rejected'
                new_bucket = 'rejected/17_rain_lens_or_wet_dome'
                new_rel = '%s/%s/%s' % (new_bucket, src, bn)
                tag = 'from_chosen' if cur_top == 'chosen' else 'from_clean'
                new_reason = 'v4_waterscenes_wet_dome_condensation_%s' % tag
                stats[('moved_waterscenes_wet', cur_top, src)] += 1

            # Precedence 5: Confirmed non-fog (smoke screens, fireboat spray, waterfall, B&W, heavy cast, modd2, dup, natural_test)
            elif cur_rel in CONFIRMED_NON_FOG_REJECT:
                new_top = 'rejected'
                new_bucket = 'rejected/18_non_fog_smoke_spray_bw_or_sunny'
                new_rel = '%s/%s/%s' % (new_bucket, src, bn)
                new_reason = CONFIRMED_NON_FOG_REJECT[cur_rel]
                stats[('moved_non_fog', cur_top, src)] += 1

            elif src == 'modd2_keyframes':
                new_top = 'rejected'
                new_bucket = 'rejected/18_non_fog_smoke_spray_bw_or_sunny'
                new_rel = '%s/%s/%s' % (new_bucket, src, bn)
                new_reason = 'v4_modd2_green_backlit_glare_not_fog'
                stats[('moved_non_fog', cur_top, src)] += 1

            # Precedence 6: Unscreened `d_suspect_watermark_or_cast` moved OUT of `clean/`
            elif cur_top == 'clean' and ob == '03_manual_review/d_suspect_watermark_or_cast':
                new_top = 'rejected'
                new_bucket = 'rejected/16_suspect_watermark_or_cast_pool'
                new_rel = '%s/%s/%s' % (new_bucket, src, bn)
                new_reason = 'v4_unscreened_d_suspect_watermark_or_cast'
                stats[('moved_d_suspect', cur_top, src)] += 1

            # Precedence 7: Unscreened `c_suspect_rain_lens_or_blur` moved OUT of `clean/`
            elif cur_top == 'clean' and ob == '03_manual_review/c_suspect_rain_lens_or_blur':
                new_top = 'rejected'
                new_bucket = 'rejected/17_rain_lens_or_wet_dome'
                new_rel = '%s/%s/%s' % (new_bucket, src, bn)
                new_reason = 'v4_unscreened_c_suspect_rain_lens_or_blur'
                stats[('moved_c_suspect', cur_top, src)] += 1

            # Precedence 8: Blatant crystal-clear sunny blue-sky zero-fog outliers in unscreened `clean/`
            elif cur_top == 'clean' and m_clr >= 0.040 and bsky >= 0.50:
                new_top = 'rejected'
                new_bucket = 'rejected/18_non_fog_smoke_spray_bw_or_sunny'
                new_rel = '%s/%s/%s' % (new_bucket, src, bn)
                new_reason = 'v4_clear_sunny_blue_sky_clr_%+.3f_bs_%.2f' % (m_clr, bsky)
                stats[('moved_sunny_clear', cur_top, src)] += 1

        # Materialize file in _reorg_v4 (unless newly written crop)
        if did_v4_crop == '0':
            dst_abs = os.path.join(reorg, new_rel)
            assert not os.path.lexists(dst_abs), 'Collision at %s' % dst_abs
            mtype = materialize_existing(cur_abs, dst_abs)
            if mtype == 'hardlink':
                existing_png_kept += 1

        r['final_top'] = new_top
        r['final_bucket'] = new_bucket
        r['final_dst_rel'] = new_rel
        r['final_reason'] = new_reason
        r['v4_cropped'] = did_v4_crop
        r['v4_crop_bot_frac'] = v4_crop_bot
        if cur_rel in v4_map:
            vr = v4_map[cur_rel]
            r['v4_g_p01'] = vr['g_p01']
            r['v4_sat254_all'] = vr['sat254_all']
            r['v4_m_cl_stock_wm'] = vr['m_cl_stock_wm']
            r['v4_m_bot_wm'] = vr['m_bot_wm']
            r['v4_m_c_smoke_nonfog'] = vr['m_c_smoke_nonfog']
            r['v4_m_c_clear_nofog'] = vr['m_c_clear_nofog']
        else:
            for k in ('v4_g_p01', 'v4_sat254_all', 'v4_m_cl_stock_wm', 'v4_m_bot_wm', 'v4_m_c_smoke_nonfog', 'v4_m_c_clear_nofog'):
                r[k] = ''
        updated_rows.append(r)
        reason_stats[new_bucket] += 1

    # Build BEFORE/AFTER crop proof sheet BEFORE swapping (while src_abs/dst_abs both exist)
    os.makedirs(AUDIT_DIR, exist_ok=True)
    build_crop_verify_sheet(crop_records, os.path.join(AUDIT_DIR, 'V4_CROP_VERIFY_ALL12.jpg'))

    # Strict pre-swap verification on _reorg_v4!
    found_total = 0
    broken = 0
    top_counts = Counter()
    for top in ('chosen', 'clean', 'rejected'):
        tp = os.path.join(reorg, top)
        os.makedirs(tp, exist_ok=True)
        for root, _, files in os.walk(tp):
            for fn in files:
                fp = os.path.join(root, fn)
                found_total += 1
                top_counts[top] += 1
                if os.path.islink(fp) and not os.path.exists(fp):
                    broken += 1
    assert found_total == 5837, 'Pre-swap count mismatch: %d != 5837' % found_total
    assert broken == 0, 'Pre-swap broken symlinks: %d' % broken
    print('[v4-apply] Pre-swap verified: total=%d, broken=%d, existing_png_hardlinked=%d, new_v4_crops=%d' % (
        found_total, broken, existing_png_kept, new_crops_ok), flush=True)
    print('[v4-apply] Counts: chosen=%d, clean=%d, rejected=%d' % (
        top_counts['chosen'], top_counts['clean'], top_counts['rejected']), flush=True)

    # Atomic-style swap: move old dirs to _old_v3, move _reorg_v4/{chosen,clean,rejected} in, then delete _old_v3
    old_tmp = os.path.join(STAGE, '_old_v3_tmp')
    if os.path.exists(old_tmp):
        shutil.rmtree(old_tmp)
    os.makedirs(old_tmp, exist_ok=True)
    for d in ('chosen', 'clean', 'rejected'):
        os.rename(os.path.join(STAGE, d), os.path.join(old_tmp, d))
    for d in ('chosen', 'clean', 'rejected'):
        os.rename(os.path.join(reorg, d), os.path.join(STAGE, d))
    os.rmdir(reorg)
    shutil.rmtree(old_tmp)
    print('[v4-apply] Swapped chosen/clean/rejected cleanly and removed _old_v3_tmp.', flush=True)

    # Write updated master CSV
    base_fields = list(all_rows[0].keys())
    extra_fields = ['v4_cropped', 'v4_crop_bot_frac', 'v4_g_p01', 'v4_sat254_all',
                    'v4_m_cl_stock_wm', 'v4_m_bot_wm', 'v4_m_c_smoke_nonfog', 'v4_m_c_clear_nofog']
    fnames = base_fields + [f for f in extra_fields if f not in base_fields]
    tmp_csv = IN_CSV + '.tmp'
    with open(tmp_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fnames)
        w.writeheader()
        w.writerows(updated_rows)
    os.replace(tmp_csv, IN_CSV)

    # Write list_{chosen,clean,rejected}.txt
    for top in ('chosen', 'clean', 'rejected'):
        rels = sorted(r['final_dst_rel'] for r in updated_rows if r['final_top'] == top)
        with open(os.path.join(STAGE, 'manifests/list_%s.txt' % top), 'w', encoding='utf-8') as f:
            f.write('\n'.join(rels) + '\n')

    # Save v4 crop plan CSV
    with open(os.path.join(STAGE, 'manifests/v4_new_crops_12.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['orig_rel', 'new_rel', 'orig_wh', 'new_wh', 'frac', 'note'])
        w.writeheader()
        for rec in crop_records:
            w.writerow({k: rec[k] for k in ['orig_rel', 'new_rel', 'orig_wh', 'new_wh', 'frac', 'note']})

    # Sync manual_screening_decisions.json (mapping final_dst_rel -> keep for chosen, drop for rejected/00 + v4 drops from chosen)
    dec_out = {}
    for r in updated_rows:
        if r['final_top'] == 'chosen':
            dec_out[r['final_dst_rel']] = 'keep'
        elif r['orig_user_dec'] == 'drop' or r['final_bucket'].startswith('rejected/00_') or (
            r['orig_user_dec'] == 'keep' and r['final_top'] == 'rejected'
        ):
            dec_out[r['final_dst_rel']] = 'drop'
    for dp in (DEC_CUR, DEC_BAK_V4):
        with open(dp, 'w', encoding='utf-8') as f:
            json.dump(dec_out, f, indent=2, sort_keys=True)

    # Compute rich summary JSON
    ch_rows = [r for r in updated_rows if r['final_top'] == 'chosen']
    cl_rows = [r for r in updated_rows if r['final_top'] == 'clean']
    rej_rows = [r for r in updated_rows if r['final_top'] == 'rejected']
    summ = {
        'status': 'PASSED',
        'version': 'v4_forensic_clean',
        'elapsed_sec': round(time.time() - t0, 1),
        'total_images': len(updated_rows),
        'folder_counts': {
            'chosen': len(ch_rows),
            'clean': len(cl_rows),
            'rejected': len(rej_rows),
        },
        'usable_total_chosen_plus_clean': len(ch_rows) + len(cl_rows),
        'scene_clusters': {
            'chosen': len({r['v3_scene_cluster_id'] for r in ch_rows if r.get('v3_scene_cluster_id')}),
            'clean': len({r['v3_scene_cluster_id'] for r in cl_rows if r.get('v3_scene_cluster_id')}),
            'chosen_plus_clean': len({r['v3_scene_cluster_id'] for r in (ch_rows + cl_rows) if r.get('v3_scene_cluster_id')}),
        },
        'chosen_by_source': dict(Counter(r['source'] for r in ch_rows).most_common()),
        'clean_by_source': dict(Counter(r['source'] for r in cl_rows).most_common()),
        'rejected_by_reason': dict(sorted(Counter(r['final_bucket'] for r in rej_rows).items())),
        'v4_delta_from_chosen': {
            'before': 904,
            'after': len(ch_rows),
            'removed_total': 904 - len(ch_rows),
            'removed_by_bucket': dict(sorted(Counter(
                r['final_bucket'] for r in rej_rows if r['final_bucket'].startswith(('rejected/14_', 'rejected/15_', 'rejected/16_', 'rejected/17_', 'rejected/18_')) and r['orig_user_dec'] == 'keep'
            ).items())),
        },
        'v4_delta_from_clean': {
            'before': 3561,
            'after': len(cl_rows),
            'removed_total': 3561 - len(cl_rows),
            'cropped_and_kept': new_crops_ok,
            'removed_by_bucket': dict(sorted(Counter(
                r['final_bucket'] for r in rej_rows if r['final_bucket'].startswith(('rejected/14_', 'rejected/15_', 'rejected/16_', 'rejected/17_', 'rejected/18_')) and r['orig_user_dec'] != 'keep'
            ).items())),
        },
        'verify_broken_links': broken,
        'verify_existing_cropped_pngs_hardlinked': existing_png_kept,
        'verify_new_v4_cropped_pngs': new_crops_ok,
        'verify_total_cropped_pngs': existing_png_kept + new_crops_ok,
        'orig_manual_backup_untouched': 'manual_screening_decisions.json.bak_20261208_224608',
    }
    sp = os.path.join(STAGE, 'manifests/summary_final_3folders.json')
    with open(sp, 'w', encoding='utf-8') as f:
        json.dump(summ, f, indent=2)
    with open(os.path.join(STAGE, 'manifests/summary_v4_forensic.json'), 'w', encoding='utf-8') as f:
        json.dump(summ, f, indent=2)

    print('\n=== V4 CLEANUP SUMMARY ===', flush=True)
    print(json.dumps(summ, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
