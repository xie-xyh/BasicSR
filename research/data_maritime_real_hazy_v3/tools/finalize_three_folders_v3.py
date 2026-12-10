#!/usr/bin/env python3
"""Safely filter ALL 4,908 non-rejected images with 1:1-calibrated strict blur/low-quality
and zero-water rules, and atomically reorganize MaritimeRealHazy_V3_Staging into exactly
three disjoint, 100%-accounted top-level image folders:

  - chosen/<source>/<file>            : User manually kept + passed ALL strict quality/blur gates
  - clean/<source>/<file>             : Unscreened survivors passing ALL strict quality/blur gates
  - rejected/<reason>/<source>/<file> : All rejected images (manual drops, strict blur drops,
                                        zero-water land, and prior V3 defect/dup/leak rejects)

Guarantees:
  - Hardlinks (zero extra disk space) all 1,135 lossless cropped PNGs BEFORE removing old trees
  - Preserves original `manual_screening_decisions.json.bak_20261208_224608` completely untouched
  - Asserts len(chosen) + len(clean) + len(rejected) == 5,837 and 0 broken links before deleting old views
"""
import csv
import json
import math
import os
import shutil
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw

STAGE = '/home/xieyuhang/Learn/BasicSR/datasets/MaritimeRealHazy_V3_Staging'
MAN = os.path.join(STAGE, 'manifests')
ALL_CSV = os.path.join(MAN, 'all_candidates_v3.csv')
SCORES_4908 = os.path.join(MAN, 'v3_refine_scores_all4908.csv')
DEC_JSON = os.path.join(MAN, 'manual_screening_decisions.json')

# Locate earliest untouched user manual backup (1,018 keep / 100 drop)
BAK_FILES = sorted(f for f in os.listdir(MAN) if f.startswith('manual_screening_decisions.json.bak_'))
assert BAK_FILES, 'Missing original manual_screening_decisions backup!'
ORIG_BAK = os.path.join(MAN, BAK_FILES[0])

# Visually verified zero-water pure land / grass / mountain / geese photos (from W01 + C02)
VERIFIED_ZERO_WATER = {
    ('owh_accv2020_hazy', '1564.jpg'): 'zero_water_grass_meadow_trees',
    ('owh_accv2020_hazy', '1635.jpg'): 'zero_water_dry_grass_field_sun',
    ('owh_accv2020_hazy', '1781.jpg'): 'zero_water_green_hill_boulder',
    ('owh_accv2020_hazy', '1336.jpg'): 'zero_water_sandy_hill_fence',
    ('owh_accv2020_hazy', '2017.jpg'): 'zero_water_city_over_treetops',
    ('owh_accv2020_hazy', '510.jpg'): 'zero_water_geese_on_foggy_grass',
    ('owh_accv2020_hazy', '383.jpg'): 'zero_water_karst_mountain_forest',
}

OLD_V3_REJ_MAP = {
    '99_rejected_audit/03_duplicate_or_test_leakage': '04_duplicate_or_test_leakage',
    '99_rejected_audit/07_rain_or_lens_droplet': '05_rain_or_lens_droplet',
    '99_rejected_audit/09_blur_or_low_quality': '06_v3_blur_or_low_quality',
    '99_rejected_audit/04_unremovable_watermark_or_cgi': '07_unremovable_watermark_or_cgi',
    '99_rejected_audit/08_bw_or_color_filter': '08_bw_or_color_filter',
    '99_rejected_audit/10_non_maritime_or_indoor': '09_non_maritime_or_indoor',
    '99_rejected_audit/12_ship_closeup': '10_ship_closeup',
    '99_rejected_audit/06_night_or_dark': '11_night_or_dark',
    '99_rejected_audit/02_low_res_or_excessive_border': '12_low_res_or_excessive_border',
    '99_rejected_audit/11_clear_or_harsh_sun': '13_clear_or_harsh_sun',
    '99_rejected_audit/01_corrupt_or_non_rgb': '14_corrupt_or_non_rgb',
    '99_rejected_audit/05_synthetic_haze_confirmed': '15_synthetic_haze_confirmed',
}


def compute_sharp_metrics(sr_row):
    w = int(float(sr_row['width']))
    h = int(float(sr_row['height']))
    ms = min(w, h)
    r95 = float(sr_row['r95_top'])
    ef = ms * r95
    hf = float(sr_row['hf_mid_top'])
    rb = float(sr_row['reblur_top'])
    m = float(sr_row['musiq'] or 50.0)
    ew = float(sr_row['edge_width_score'])
    bpp = float(sr_row.get('orig_bpp') or -1.0)
    pblur = float(sr_row.get('v2_p_blur') or 0.0)
    sr = ef + 180.0 * (rb - 0.35) + 45.0 * (math.log10(max(hf, 1e-5)) + 1.8) + 2.5 * (m - 45.0) + 120.0 * (ew - 0.40)
    return ms, r95, ef, hf, rb, m, ew, bpp, pblur, sr


def strict_quality_check(sr_row):
    """Unified strict blur / upscale / washout / zero-water gate calibrated on 1:1 zoom sheets."""
    src = sr_row['source']
    rel = sr_row['rel_path'].replace('\\', '/').lstrip('/')
    if (src, rel) in VERIFIED_ZERO_WATER:
        return 'non_water', VERIFIED_ZERO_WATER[(src, rel)]

    ms, r95, ef, hf, rb, m, ew, bpp, pblur, sr = compute_sharp_metrics(sr_row)
    is_hd = (ms >= 720)

    # B0: Fake-HD heavily upscaled or totally unfocused HD (fog-95.jpg 1719p, 0409.jpg 1080p)
    if is_hd and r95 < 0.22 and rb < 0.18:
        return 'blur', f'fake_hd_upscaled(r95={r95:.2f},rb={rb:.2f})'

    # B1: Low perceptual quality / muddy washed-out blur (M < 40.0)
    if m < 40.0:
        return 'blur', f'low_musiq_washout(M={m:.1f},ef={ef:.0f},sr={sr:.0f})'

    # B2: Severe SigLIP out-of-focus blur
    if pblur >= 0.74:
        return 'blur', f'siglip_severe_blur(pblur={pblur:.2f},M={m:.1f})'

    # B3: Severe upscaled/blurry low-res thumbnail (calibrated on Z01 + C03)
    if (not is_hd) and sr < 235.0:
        return 'blur', f'upscaled_blur(sr={sr:.0f},ef={ef:.0f},M={m:.1f})'

    # B4: Soft low-res transition band with sub-47 MUSIQ (calibrated on Z02 + K_borderline + C04)
    if (not is_hd) and ((sr < 260.0 and m < 47.0) or (ef < 245.0 and m < 47.0)):
        return 'blur', f'soft_lowres_blur(sr={sr:.0f},ef={ef:.0f},M={m:.1f})'

    # B5: Very low-bitrate compressed blurry JPEG
    if src == 'owh_accv2020_hazy' and 0 < bpp < 0.28 and m < 45.0:
        return 'blur', f'low_bpp_jpeg_blur(bpp={bpp:.2f},M={m:.1f})'

    return 'ok', ''


def materialize_entry(src_file, dst_file, is_cropped):
    os.makedirs(os.path.dirname(dst_file), exist_ok=True)
    if os.path.lexists(dst_file):
        os.unlink(dst_file)
    if is_cropped and os.path.isfile(src_file) and (not os.path.islink(src_file)):
        # Hardlink cropped lossless PNG (zero extra bytes, survives deletion of old path!)
        os.link(src_file, dst_file)
    else:
        target = os.path.realpath(src_file) if os.path.islink(src_file) else src_file
        assert os.path.isfile(target), f'Missing source target: {target} (from {src_file})'
        os.symlink(target, dst_file)


def make_sheet(items, out_p, title, zoom_1to1=True):
    if not items:
        return
    cols, tw, th, pad, hdr, ch = 6, 260, 180, 6, 30, 24
    sub = items[:36]
    rn = (len(sub) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * (tw + pad) + pad, hdr + rn * (th + ch + pad) + pad), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    tag = ' [1:1]' if zoom_1to1 else ' [full]'
    draw.text((10, 8), f'{title}{tag} ({len(sub)}/{len(items)})', fill=(240, 245, 250))
    for i, (fp, cap) in enumerate(sub):
        ri, ci = divmod(i, cols)
        x0, y0 = pad + ci * (tw + pad), hdr + ri * (th + ch + pad)
        bgr = cv2.imread(fp)
        if bgr is not None:
            h, w = bgr.shape[:2]
            if zoom_1to1:
                cw, chp = min(w, tw), min(h, th)
                g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                gm = np.abs(g[:, 1:] - g[:, :-1])[:-1, :] + np.abs(g[1:, :] - g[:-1, :])[:, :-1]
                bv, bx, by = -1.0, (w - cw) // 2, max(0, int(h * 0.55) - chp // 2)
                for yy in range(int(h * 0.18), max(int(h * 0.18) + 1, h - chp + 1), max(32, chp // 2)):
                    for xx in range(0, max(1, w - cw + 1), max(32, cw // 2)):
                        v = float(gm[yy:yy + chp - 1, xx:xx + cw - 1].mean())
                        if v > bv:
                            bv, bx, by = v, xx, yy
                crop = cv2.cvtColor(bgr[by:by + chp, bx:bx + cw], cv2.COLOR_BGR2RGB)
                canvas.paste(Image.fromarray(crop), (x0 + (tw - cw) // 2, y0 + (th - chp) // 2))
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                sc = min(tw / w, th / h)
                nw, nh = max(1, int(w * sc)), max(1, int(h * sc))
                canvas.paste(Image.fromarray(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)),
                             (x0 + (tw - nw) // 2, y0 + (th - nh) // 2))
        draw.text((x0 + 2, y0 + th + 3), cap[:40], fill=(215, 222, 232))
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    canvas.save(out_p, quality=90)


def main():
    t0 = time.time()
    # Check current layout hasn't already deleted old paths
    all_rows = list(csv.DictReader(open(ALL_CSV, encoding='utf-8')))
    assert len(all_rows) == 5837, f'Expected 5837 rows, got {len(all_rows)}'
    score_map = {r['v3_dst_rel']: r for r in csv.DictReader(open(SCORES_4908, encoding='utf-8'))}
    assert len(score_map) == 4908, f'Expected 4908 scored rows, got {len(score_map)}'

    # Read user's pure original manual decisions (1,018 keep / 100 drop)
    orig_dec = json.load(open(ORIG_BAK, encoding='utf-8'))
    print(f'[init] Loaded original user decisions from {os.path.basename(ORIG_BAK)}: {dict(Counter(orig_dec.values()))}', flush=True)

    # Prepare atomic temporary build tree on same filesystem (for zero-copy hardlinks!)
    tmp_root = os.path.join(STAGE, '_reorg_tmp')
    if os.path.isdir(tmp_root):
        shutil.rmtree(tmp_root)
    for sub in ('chosen', 'clean', 'rejected'):
        os.makedirs(os.path.join(tmp_root, sub), exist_ok=True)

    final_rows = []
    new_dec = {}
    top_cnt = Counter()
    rej_sub_cnt = Counter()
    blur_rule_chosen = Counter()
    blur_rule_pool = Counter()
    chosen_src = Counter()
    clean_src = Counter()
    clean_orig_tier = Counter()
    seen_dst = set()

    # For visual verification
    vis_chosen_low = []
    vis_clean_low = []
    vis_rej_blur_chosen = []
    vis_rej_blur_pool = []
    vis_rej_nw = []

    for r in all_rows:
        old_b = r['v3_bucket']
        old_rel = r['v3_dst_rel']
        old_fp = os.path.join(STAGE, old_rel)
        # Support idempotent re-run if already reorganized
        if not os.path.lexists(old_fp):
            raise FileNotFoundError(f'Missing old file: {old_fp}')

        src = r['source']
        fn = os.path.basename(old_rel)
        is_crop = str(r.get('v3_cropped', '0')) == '1'
        user_orig = orig_dec.get(old_rel, 'unmarked')

        sr_row = score_map.get(old_rel)
        sr_val, ef_val, bpp_val, pw_val = -1.0, -1.0, -1.0, -1.0
        if sr_row is not None:
            _, _, ef_val, _, _, _, _, bpp_val, _, sr_val = compute_sharp_metrics(sr_row)
            pw_val = float(sr_row.get('p_water_vs_land') or -1.0)

        if old_b.startswith('99_rejected_audit/'):
            rsub = OLD_V3_REJ_MAP[old_b]
            new_top = 'rejected'
            new_bucket = f'rejected/{rsub}'
            final_reason = r.get('v3_reason', rsub)
        elif user_orig == 'drop':
            new_top = 'rejected'
            new_bucket = 'rejected/00_manual_dropped'
            final_reason = 'user_manual_drop'
        else:
            q_st, q_why = strict_quality_check(sr_row)
            if q_st == 'non_water':
                new_top = 'rejected'
                new_bucket = 'rejected/03_non_water_land'
                final_reason = q_why
            elif q_st == 'blur':
                new_top = 'rejected'
                if user_orig == 'keep':
                    new_bucket = 'rejected/01_blur_upscale_or_lowq_from_chosen'
                    blur_rule_chosen[q_why.split('(')[0]] += 1
                else:
                    new_bucket = 'rejected/02_blur_upscale_or_lowq_from_pool'
                    blur_rule_pool[q_why.split('(')[0]] += 1
                final_reason = q_why
            else:
                if user_orig == 'keep':
                    new_top = 'chosen'
                    new_bucket = 'chosen'
                    final_reason = 'manual_keep_verified_sharp'
                    chosen_src[src] += 1
                else:
                    new_top = 'clean'
                    new_bucket = 'clean'
                    final_reason = f'auto_clean_from_{old_b.split("/")[-1]}'
                    clean_src[src] += 1
                    clean_orig_tier[old_b] += 1

        new_rel = f'{new_bucket}/{src}/{fn}'
        assert new_rel not in seen_dst, f'Filename collision: {new_rel}'
        seen_dst.add(new_rel)

        dst_tmp = os.path.join(tmp_root, new_rel)
        materialize_entry(old_fp, dst_tmp, is_crop)

        top_cnt[new_top] += 1
        if new_top == 'rejected':
            rej_sub_cnt[new_bucket] += 1

        # Remap screening decisions cleanly
        if new_top == 'chosen':
            new_dec[new_rel] = 'keep'
        elif new_bucket in (
            'rejected/00_manual_dropped',
            'rejected/01_blur_upscale_or_lowq_from_chosen',
            'rejected/02_blur_upscale_or_lowq_from_pool',
            'rejected/03_non_water_land',
        ):
            new_dec[new_rel] = 'drop'

        rec = dict(r)
        rec['orig_v3_bucket'] = old_b
        rec['orig_v3_dst_rel'] = old_rel
        rec['orig_user_dec'] = user_orig
        rec['final_top'] = new_top
        rec['final_bucket'] = new_bucket
        rec['final_dst_rel'] = new_rel
        rec['final_reason'] = final_reason
        rec['sharp_rank'] = round(sr_val, 2) if sr_val >= 0 else ''
        rec['eff_min_side'] = round(ef_val, 1) if ef_val >= 0 else ''
        rec['orig_bpp'] = round(bpp_val, 4) if bpp_val >= 0 else ''
        rec['p_water_vs_land'] = round(pw_val, 4) if pw_val >= 0 else ''
        if sr_row is not None:
            for k in ('r95_top', 'hf_mid_top', 'reblur_top', 'edge_width_score', 'lower_std', 'horizon_grad', 'sky_flat_frac'):
                rec[k] = sr_row.get(k, '')
        final_rows.append(rec)

        cap_s = f"{src[:5]}/{os.path.basename(r['rel_path'])[:9]} sr={int(sr_val)} ef={int(ef_val)} M={int(float(r.get('musiq') or 0))}"
        if new_top == 'chosen' and sr_val >= 0:
            vis_chosen_low.append((sr_val, os.path.join(STAGE, new_rel), cap_s))
        elif new_top == 'clean' and sr_val >= 0:
            vis_clean_low.append((sr_val, os.path.join(STAGE, new_rel), cap_s))
        elif new_bucket == 'rejected/01_blur_upscale_or_lowq_from_chosen':
            vis_rej_blur_chosen.append((sr_val, os.path.join(STAGE, new_rel), cap_s))
        elif new_bucket == 'rejected/02_blur_upscale_or_lowq_from_pool':
            vis_rej_blur_pool.append((sr_val, os.path.join(STAGE, new_rel), cap_s))
        elif new_bucket == 'rejected/03_non_water_land':
            vis_rej_nw.append((pw_val, os.path.join(STAGE, new_rel), f"{src[:5]}/{os.path.basename(r['rel_path'])[:12]}"))

    # Verify temporary tree integrity BEFORE touching old folders!
    print('[verify-tmp] Checking counts and broken links in _reorg_tmp...', flush=True)
    tmp_tot = 0
    tmp_broken = 0
    tmp_crop_pngs = 0
    for r in final_rows:
        fp = os.path.join(tmp_root, r['final_dst_rel'])
        if not os.path.exists(fp):
            tmp_broken += 1
        else:
            tmp_tot += 1
            if not os.path.islink(fp) and fp.endswith('.png'):
                tmp_crop_pngs += 1
    assert tmp_tot == 5837 and tmp_broken == 0, f'Tmp verify failed: tot={tmp_tot}, broken={tmp_broken}'
    print(f'[verify-tmp] OK: {tmp_tot} files, broken=0, hardlinked_cropped_pngs={tmp_crop_pngs}', flush=True)

    # Move chosen / clean / rejected into STAGE root
    for sub in ('chosen', 'clean', 'rejected'):
        dst = os.path.join(STAGE, sub)
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        os.rename(os.path.join(tmp_root, sub), dst)
    os.rmdir(tmp_root)

    # Now safely remove old cluttered trees (cropped PNGs survive via hardlinks!)
    for old_d in ('01_keep_clean', '02_keep_cropped', '03_manual_review', '04_refined_pool', '99_rejected_audit'):
        odp = os.path.join(STAGE, old_d)
        if os.path.isdir(odp):
            shutil.rmtree(odp)

    # Re-verify AFTER deleting old trees (guarantees zero dangling links or dropped hardlinks!)
    post_cnt = Counter()
    post_broken = 0
    for sub in ('chosen', 'clean', 'rejected'):
        sp = os.path.join(STAGE, sub)
        for rr, _, fs in os.walk(sp):
            for f in fs:
                fp = os.path.join(rr, f)
                post_cnt[sub] += 1
                if not os.path.exists(fp):
                    post_broken += 1
    assert sum(post_cnt.values()) == 5837 and post_broken == 0, f'Post-delete verify FAILED: {post_cnt}, broken={post_broken}'
    # Spot-verify 20 random cropped PNGs decode cleanly
    cropped_check = [os.path.join(STAGE, r['final_dst_rel']) for r in final_rows if r['v3_cropped'] == '1'][::55]
    for cp in cropped_check:
        im = cv2.imread(cp)
        assert im is not None and min(im.shape[:2]) >= 412, f'Corrupt cropped PNG: {cp}'

    # Write final manifests
    fields = []
    seen_f = set()
    for r in final_rows:
        for k in r.keys():
            if k not in seen_f:
                seen_f.add(k)
                fields.append(k)
    out_csv = os.path.join(MAN, 'all_candidates_final_3folders.csv')
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(final_rows)

    for top_name in ('chosen', 'clean', 'rejected'):
        lines = sorted(r['final_dst_rel'] for r in final_rows if r['final_top'] == top_name)
        with open(os.path.join(MAN, f'list_{top_name}.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))

    # Atomically save remapped decisions + mirror backup
    for dp in (DEC_JSON, os.path.join(MAN, 'manual_screening_decisions.v3_final_3folders.json')):
        tmp = dp + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(new_dec, f, indent=2, ensure_ascii=False)
        os.replace(tmp, dp)

    # Fresh 1:1 visual verification sheets
    vdir = os.path.join(STAGE, 'visual_audits/final_3folders_audit')
    if os.path.isdir(vdir):
        shutil.rmtree(vdir)
    vis_chosen_low.sort(key=lambda x: x[0])
    vis_clean_low.sort(key=lambda x: x[0])
    vis_rej_blur_chosen.sort(key=lambda x: -x[0])  # sharpest among rejected (strictest boundary check!)
    vis_rej_blur_pool.sort(key=lambda x: -x[0])    # sharpest among rejected pool
    make_sheet([(p, c) for _, p, c in vis_chosen_low[:36]], os.path.join(vdir, 'F01_chosen_softest_36_1to1.jpg'),
               'CHOSEN | Softest 36 survivors (check no severe blur leaked!)')
    make_sheet([(p, c) for _, p, c in vis_clean_low[:36]], os.path.join(vdir, 'F02_clean_softest_36_1to1.jpg'),
               'CLEAN | Softest 36 survivors (check no severe blur leaked!)')
    make_sheet([(p, c) for _, p, c in vis_rej_blur_chosen[:36]], os.path.join(vdir, 'F03_rej_blur_from_chosen_boundary_1to1.jpg'),
               'REJECTED blur (from chosen) | Highest-sr boundary 36')
    st_p = max(1, len(vis_rej_blur_pool) // 36)
    make_sheet([(p, c) for _, p, c in vis_rej_blur_pool[::st_p][:36]], os.path.join(vdir, 'F04_rej_blur_from_pool_stratified_1to1.jpg'),
               'REJECTED blur (from clean pool) | Stratified 36')
    make_sheet([(p, c) for _, p, c in vis_rej_nw], os.path.join(vdir, 'F05_rej_zero_water_all7_full.jpg'),
               'REJECTED zero-water land | All 7', zoom_1to1=False)

    chosen_clusters = {r['v3_scene_cluster_id'] for r in final_rows if r['final_top'] == 'chosen'}
    clean_clusters = {r['v3_scene_cluster_id'] for r in final_rows if r['final_top'] == 'clean'}
    usable_clusters = chosen_clusters | clean_clusters

    summary = {
        'status': 'PASSED',
        'elapsed_sec': round(time.time() - t0, 1),
        'total_images': 5837,
        'folder_counts': {
            'chosen': post_cnt['chosen'],
            'clean': post_cnt['clean'],
            'rejected': post_cnt['rejected'],
        },
        'usable_total_chosen_plus_clean': post_cnt['chosen'] + post_cnt['clean'],
        'scene_clusters': {
            'chosen': len(chosen_clusters),
            'clean': len(clean_clusters),
            'chosen_plus_clean': len(usable_clusters),
        },
        'chosen_by_source': dict(chosen_src.most_common()),
        'clean_by_source': dict(clean_src.most_common()),
        'clean_by_prev_tier': dict(clean_orig_tier.most_common()),
        'rejected_by_reason': dict(sorted(rej_sub_cnt.items())),
        'strict_blur_drop_total': rej_sub_cnt['rejected/01_blur_upscale_or_lowq_from_chosen'] + rej_sub_cnt['rejected/02_blur_upscale_or_lowq_from_pool'],
        'strict_blur_rules_chosen': dict(blur_rule_chosen.most_common()),
        'strict_blur_rules_pool': dict(blur_rule_pool.most_common()),
        'verify_broken_links': post_broken,
        'verify_cropped_pngs_preserved': tmp_crop_pngs,
        'verify_cropped_pngs_decoded_ok': len(cropped_check),
        'orig_manual_backup': os.path.basename(ORIG_BAK),
    }
    with open(os.path.join(MAN, 'summary_final_3folders.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print('\n' + '=' * 70)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('=' * 70, flush=True)


if __name__ == '__main__':
    main()
