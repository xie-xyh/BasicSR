#!/usr/bin/env python3
"""Apply 1:1-calibrated blur/upscale & zero-water filtering on top of user's manual
screening decisions (1,018 keep + 100 drop), non-destructively preserving all backups
and materializing `04_refined_pool/` + full contact sheets of EVERY auto-dropped image.
"""
import csv
import json
import math
import os
import shutil
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

STAGE = '/home/xieyuhang/Learn/BasicSR/datasets/MaritimeRealHazy_V3_Staging'
SCORES_CSV = os.path.join(STAGE, 'manifests/v3_refine_scores_1133.csv')
ALL_CSV = os.path.join(STAGE, 'manifests/all_candidates_v3.csv')
DEC_JSON = os.path.join(STAGE, 'manifests/manual_screening_decisions.json')
DEC_ORIG_BAK = sorted(
    f for f in os.listdir(os.path.join(STAGE, 'manifests'))
    if f.startswith('manual_screening_decisions.json.bak_')
)[0]
DEC_ORIG_PATH = os.path.join(STAGE, 'manifests', DEC_ORIG_BAK)

# Visually verified zero-water pure land / grass meadow / hillside photos from W01
VERIFIED_ZERO_WATER = {
    ('owh_accv2020_hazy', '1564.jpg'): 'zero_water_grass_meadow_trees',
    ('owh_accv2020_hazy', '1635.jpg'): 'zero_water_dry_grass_field_sun',
    ('owh_accv2020_hazy', '1781.jpg'): 'zero_water_green_hill_boulder',
    ('owh_accv2020_hazy', '1336.jpg'): 'zero_water_sandy_hill_fence',
    ('owh_accv2020_hazy', '2017.jpg'): 'zero_water_city_over_treetops',
}


def compute_metrics(r):
    w = int(float(r['width']))
    h = int(float(r['height']))
    ms = min(w, h)
    r95 = float(r['r95_top'])
    ef = ms * r95
    hf = float(r['hf_mid_top'])
    rb = float(r['reblur_top'])
    m = float(r['musiq'] or 50.0)
    ew = float(r['edge_width_score'])
    sr = ef + 180.0 * (rb - 0.35) + 45.0 * (math.log10(max(hf, 1e-5)) + 1.8) + 2.5 * (m - 45.0) + 120.0 * (ew - 0.40)
    return ms, r95, ef, hf, rb, m, ew, sr


def judge_auto_drop(r):
    """Return (status, reason):
       - ('drop_non_water', why)
       - ('drop_blur', why)
       - ('keep_borderline_soft', why)  # kept in refined pool, also linked in borderline check
       - ('keep_crisp', '')
    """
    src = r['source']
    rel = r['rel_path'].replace('\\', '/').lstrip('/')
    if (src, rel) in VERIFIED_ZERO_WATER:
        return 'drop_non_water', VERIFIED_ZERO_WATER[(src, rel)]

    ms, r95, ef, hf, rb, m, ew, sr = compute_metrics(r)
    bpp = float(r.get('orig_bpp') or -1.0)
    is_hd = (ms >= 720)

    # Rule B0: Fake-HD heavily upscaled (like foggy_shipinsseg/fog-95.jpg: 3023x1719, r95=0.159, rb=0.122!)
    if is_hd and r95 < 0.22 and rb < 0.18:
        return 'drop_blur', f'fake_hd_upscaled(r95={r95:.2f},rb={rb:.2f},ef={ef:.0f})'

    # Rule B1: Severe low perceptual quality / muddy washout (MUSIQ < 36)
    if m < 36.0:
        return 'drop_blur', f'low_musiq_washout(M={m:.1f},ef={ef:.0f},sr={sr:.0f})'

    # Rule B2: Severe upscaled/blurry low-effective-res thumbnail (calibrated on Z01 #1-#60)
    if (not is_hd) and sr < 235.0:
        return 'drop_blur', f'upscaled_blur(sr={sr:.0f},ef={ef:.0f},M={m:.1f})'

    # Rule B3: Soft low-res ACCV2020 in Z02 band (#61-#120) with sub-46 MUSIQ
    if (not is_hd) and ef < 238.0 and m < 46.0:
        return 'drop_blur', f'soft_lowres(ef={ef:.0f},M={m:.1f},sr={sr:.0f})'

    # Rule B4: Extremely low-bitrate blurry JPEG thumbnail
    if src == 'owh_accv2020_hazy' and 0 < bpp < 0.28 and m < 42.0 and ef < 280.0:
        return 'drop_blur', f'low_bpp_blur(bpp={bpp:.2f},M={m:.1f},ef={ef:.0f})'

    # Borderline soft warning (still KEPT, flagged for optional quick glance)
    if ((not is_hd) and sr < 275.0 and m < 48.0) or ((not is_hd) and m < 41.0):
        return 'keep_borderline_soft', f'borderline_soft(sr={sr:.0f},ef={ef:.0f},M={m:.1f})'

    return 'keep_crisp', ''


def make_sheet(lst, out_p, title, zoom_1to1=False, page_sz=36):
    if not lst:
        return []
    paths = []
    n_pages = (len(lst) + page_sz - 1) // page_sz
    for pg in range(n_pages):
        sub = lst[pg * page_sz:(pg + 1) * page_sz]
        cols, tw, th, pad, hdr, ch = 6, 280, 190, 6, 32, 26
        rn = (len(sub) + cols - 1) // cols
        canvas = Image.new('RGB', (cols * (tw + pad) + pad, hdr + rn * (th + ch + pad) + pad), (20, 22, 26))
        draw = ImageDraw.Draw(canvas)
        tag = ' [1:1]' if zoom_1to1 else ' [full]'
        draw.text((10, 8), f'{title}{tag} — page {pg+1}/{n_pages} ({len(sub)}/{len(lst)})', fill=(240, 245, 250))
        for i, (r, why, sr, ef) in enumerate(sub):
            ri, ci = divmod(i, cols)
            x0 = pad + ci * (tw + pad)
            y0 = hdr + ri * (th + ch + pad)
            bgr = cv2.imread(os.path.join(STAGE, r['v3_dst_rel']))
            if bgr is not None:
                h, w = bgr.shape[:2]
                if zoom_1to1:
                    cw, chp = min(w, tw), min(h, th)
                    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    gm = np.abs(g[:, 1:] - g[:, :-1])[:-1, :] + np.abs(g[1:, :] - g[:-1, :])[:, :-1]
                    bv, bx, by = -1.0, (w - cw) // 2, max(0, int(h * 0.55) - chp // 2)
                    for yy in range(int(h * 0.18), max(int(h * 0.18) + 1, h - chp + 1), max(24, chp // 2)):
                        for xx in range(0, max(1, w - cw + 1), max(24, cw // 2)):
                            v = float(gm[yy:yy + chp - 1, xx:xx + cw - 1].mean())
                            if v > bv:
                                bv, bx, by = v, xx, yy
                    crop = cv2.cvtColor(bgr[by:by + chp, bx:bx + cw], cv2.COLOR_BGR2RGB)
                    canvas.paste(Image.fromarray(crop), (x0 + (tw - cw) // 2, y0 + (th - chp) // 2))
                else:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    sc = min(tw / w, th / h)
                    nw, nh = max(1, int(w * sc)), max(1, int(h * sc))
                    rs = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                    canvas.paste(Image.fromarray(rs), (x0 + (tw - nw) // 2, y0 + (th - nh) // 2))
            nm = os.path.basename(r['rel_path'])[:11]
            m = int(round(float(r['musiq'] or 0)))
            cap = f"{r['source'][:5]}/{nm} sr={int(sr)} ef={int(ef)} M={m}"
            draw.text((x0 + 2, y0 + th + 4), cap[:42], fill=(215, 222, 232))
        op = out_p if n_pages == 1 else out_p.replace('.jpg', f'_p{pg+1}.jpg')
        os.makedirs(os.path.dirname(op), exist_ok=True)
        canvas.save(op, quality=90)
        paths.append(op)
    return paths


def main():
    # Always read user's original backed-up manual labels so re-running is 100% idempotent!
    orig_dec = json.load(open(DEC_ORIG_PATH, encoding='utf-8'))
    # Merge any NEW manual clicks made AFTER the backup (if any)
    cur_dec = json.load(open(DEC_JSON, encoding='utf-8'))
    for k, v in cur_dec.items():
        if k not in orig_dec:
            orig_dec[k] = v

    score_rows = list(csv.DictReader(open(SCORES_CSV, encoding='utf-8')))
    all_map = {r['v3_dst_rel']: r for r in csv.DictReader(open(ALL_CSV, encoding='utf-8'))}

    ref_root = os.path.join(STAGE, '04_refined_pool')
    if os.path.isdir(ref_root):
        shutil.rmtree(ref_root)

    def link_into(subdir, rel):
        src_fp = os.path.join(STAGE, rel)
        parts = rel.split('/')
        src_name = parts[2] if parts[0] in ('03_manual_review', '99_rejected_audit') else parts[1]
        fn = parts[-1]
        dst = os.path.join(ref_root, subdir, src_name, fn)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.islink(dst) or os.path.exists(dst):
            os.unlink(dst)
        os.symlink(os.path.realpath(src_fp) if os.path.islink(src_fp) else src_fp, dst)

    new_dec = dict(orig_dec)
    drop_blur_list = []
    drop_nw_list = []
    border_list = []
    keep_final_list = []
    unmarked_list = []
    manual_drop_list = []
    audit_recs = []

    for r in score_rows:
        rel = r['v3_dst_rel']
        ud = orig_dec.get(rel, 'unmarked')
        ms, r95, ef, hf, rb, m, ew, sr = compute_metrics(r)
        if ud == 'drop':
            link_into('91_manual_dropped', rel)
            manual_drop_list.append(r)
            audit_recs.append({'rel': rel, 'source': r['source'], 'orig_user_dec': ud, 'final_status': 'manual_drop', 'reason': 'user_manual_drop', 'sr': round(sr, 1), 'eff': round(ef, 1), 'musiq': round(m, 1)})
            continue
        if ud == 'unmarked':
            st, why = judge_auto_drop(r)
            unmarked_list.append((r, st, why, sr, ef))
            if st in ('drop_blur', 'drop_non_water'):
                new_dec[rel] = 'drop'
                link_into('92_unmarked_auto_dropped', rel)
            else:
                link_into('02_unmarked_01keep_clean', rel)
            audit_recs.append({'rel': rel, 'source': r['source'], 'orig_user_dec': ud, 'final_status': 'unmarked_' + st, 'reason': why, 'sr': round(sr, 1), 'eff': round(ef, 1), 'musiq': round(m, 1)})
            continue

        # ud == 'keep' (user's 1,018 kept images)
        st, why = judge_auto_drop(r)
        if st == 'drop_blur':
            new_dec[rel] = 'drop'
            link_into('90_auto_dropped_blur', rel)
            drop_blur_list.append((r, why, sr, ef))
        elif st == 'drop_non_water':
            new_dec[rel] = 'drop'
            link_into('90_auto_dropped_non_water', rel)
            drop_nw_list.append((r, why, sr, ef))
        elif st == 'keep_borderline_soft':
            link_into('01_keep_final', rel)
            link_into('03_borderline_soft_copy', rel)
            keep_final_list.append((r, why, sr, ef))
            border_list.append((r, why, sr, ef))
        else:
            link_into('01_keep_final', rel)
            keep_final_list.append((r, why, sr, ef))
        audit_recs.append({'rel': rel, 'source': r['source'], 'orig_user_dec': ud, 'final_status': st, 'reason': why, 'sr': round(sr, 1), 'eff': round(ef, 1), 'musiq': round(m, 1)})

    # Also catch any manual drop outside score_rows (should be 0, defensive)
    scored_rels = {r['v3_dst_rel'] for r in score_rows}
    for rel, v in orig_dec.items():
        if rel not in scored_rels and v == 'drop':
            link_into('91_manual_dropped', rel)

    # Atomically save updated manual_screening_decisions.json + safe mirror copy
    for target_p in (
        DEC_JSON,
        os.path.join(STAGE, 'manifests/manual_screening_decisions.after_blur_clean.json'),
    ):
        tmp = target_p + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(new_dec, f, indent=2, ensure_ascii=False)
        os.replace(tmp, target_p)

    # Save audit CSV & JSON
    with open(os.path.join(STAGE, 'manifests/auto_blur_refine_audit.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['rel', 'source', 'orig_user_dec', 'final_status', 'reason', 'sr', 'eff', 'musiq'])
        w.writeheader()
        w.writerows(audit_recs)

    # Sort lists for visual audit sheets
    drop_blur_list.sort(key=lambda x: x[2])
    border_list.sort(key=lambda x: x[2])
    vdir = os.path.join(STAGE, 'visual_audits/blur_drops_final')
    if os.path.isdir(vdir):
        shutil.rmtree(vdir)
    make_sheet(drop_blur_list, os.path.join(vdir, 'D_auto_dropped_blur_1to1.jpg'),
               'AUTO-DROPPED BLUR (from 1,018 keep)', zoom_1to1=True, page_sz=36)
    make_sheet(drop_nw_list, os.path.join(vdir, 'D_auto_dropped_non_water_full.jpg'),
               'AUTO-DROPPED ZERO-WATER (from 1,018 keep)', zoom_1to1=False, page_sz=36)
    make_sheet(border_list, os.path.join(vdir, 'K_borderline_soft_kept_1to1.jpg'),
               'KEPT BORDERLINE SOFT (optional check)', zoom_1to1=True, page_sz=36)

    # Unique scene clusters in keep_final
    kf_clusters = {all_map[r['v3_dst_rel']]['v3_scene_cluster_id'] for r, _, _, _ in keep_final_list if r['v3_dst_rel'] in all_map}
    kf_src = Counter(r['source'] for r, _, _, _ in keep_final_list)
    db_src = Counter(r['source'] for r, _, _, _ in drop_blur_list)
    db_rule = Counter(why.split('(')[0] for _, why, _, _ in drop_blur_list)

    # Save final keep relative path list
    with open(os.path.join(STAGE, 'manifests/list_04_keep_final.txt'), 'w', encoding='utf-8') as f:
        for r, _, _, _ in sorted(keep_final_list, key=lambda x: x[0]['v3_dst_rel']):
            f.write(r['v3_dst_rel'] + '\n')

    summary = {
        'orig_backup': DEC_ORIG_BAK,
        'orig_manual_keep': sum(1 for v in orig_dec.values() if v == 'keep'),
        'orig_manual_drop': sum(1 for v in orig_dec.values() if v == 'drop'),
        'auto_dropped_blur_from_keep': len(drop_blur_list),
        'auto_dropped_blur_by_source': dict(db_src.most_common()),
        'auto_dropped_blur_by_rule': dict(db_rule.most_common()),
        'auto_dropped_non_water_from_keep': len(drop_nw_list),
        'keep_final_total': len(keep_final_list),
        'keep_final_crisp': len(keep_final_list) - len(border_list),
        'keep_final_borderline_soft': len(border_list),
        'keep_final_scene_clusters': len(kf_clusters),
        'keep_final_by_source': dict(kf_src.most_common()),
        'unmarked_in_01_total': len(unmarked_list),
        'unmarked_auto_dropped': sum(1 for _, st, _, _, _ in unmarked_list if st.startswith('drop_')),
        'unmarked_remaining_ok': sum(1 for _, st, _, _, _ in unmarked_list if not st.startswith('drop_')),
        'updated_decisions_counts': dict(Counter(new_dec.values())),
    }
    with open(os.path.join(STAGE, 'manifests/auto_blur_refine_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
