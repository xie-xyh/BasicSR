#!/usr/bin/env python3
"""Step 2: Print full secondary audit report + build numbered high-res multimodal contact sheets."""
import csv
import json
import math
import os
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = '/home/xieyuhang/Learn/BasicSR'
POOL_V2 = os.path.join(ROOT, 'datasets/MaritimeSourcePool_V2')
OUT = os.path.join(ROOT, 'research/data_maritime_haze_v2_clear')
SHEETS = os.path.join(OUT, 'audit_sheets')
os.makedirs(SHEETS, exist_ok=True)


def fval(r, k, d=0.0):
    v = r.get(k, '')
    if v in ('', None, 'nan', 'NaN', 'None'):
        return d
    try:
        return float(v)
    except Exception:
        return d


def load_font(sz=13):
    for fp in [
        '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    ]:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_TITLE = load_font(22)
FONT_SM = load_font(12)
FONT_XS = load_font(11)


def read_rgb(path, max_w=420, max_h=280, draw_boxes=None):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return Image.new('RGB', (max_w, max_h), (40, 40, 40))
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    if draw_boxes:
        for b, color, thick in draw_boxes:
            bx1, by1, bx2, by2 = b
            if bx2 <= 1.5 and by2 <= 1.5:
                px1, py1, px2, py2 = int(bx1 * w), int(by1 * h), int(bx2 * w), int(by2 * h)
            else:
                px1, py1, px2, py2 = int(bx1), int(by1), int(bx2), int(by2)
            t = max(thick, int(round(max(h, w) / 280.0)))
            cv2.rectangle(im, (px1, py1), (px2, py2), color, t)
    sc = min(max_w / w, max_h / h)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    canvas = Image.new('RGB', (max_w, max_h), (242, 242, 242))
    pil = Image.fromarray(resized)
    canvas.paste(pil, ((max_w - nw) // 2, (max_h - nh) // 2))
    return canvas


def make_grid(title, items, out_path, cols=5, tile_w=380, tile_h=245, cap_h=46, quality=88):
    """items: list of (img_path, line1, line2, draw_boxes)"""
    if not items:
        return
    n = len(items)
    rows_n = math.ceil(n / cols)
    pad = 8
    hdr = 44
    W = cols * (tile_w + pad) + pad
    H = hdr + rows_n * (tile_h + cap_h + pad) + pad
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 4, 10), f'{title}  (n={n})', fill=(15, 15, 15), font=FONT_TITLE)
    for i, (path, l1, l2, boxes) in enumerate(items):
        r, c = divmod(i, cols)
        x = pad + c * (tile_w + pad)
        y = hdr + r * (tile_h + cap_h + pad)
        tile = read_rgb(path, tile_w, tile_h, boxes)
        canvas.paste(tile, (x, y))
        draw.rectangle([x, y, x + tile_w - 1, y + tile_h - 1], outline=(190, 190, 190), width=1)
        draw.text((x + 2, y + tile_h + 3), l1[:58], fill=(10, 10, 10), font=FONT_SM)
        draw.text((x + 2, y + tile_h + 21), l2[:62], fill=(60, 60, 100), font=FONT_XS)
    canvas.save(out_path, quality=quality, optimize=True)
    print(f'  saved {os.path.basename(out_path)} ({W}x{H}, {n} tiles)', flush=True)


def make_pair_grid(title, pairs, out_path, cols=3, img_w=275, img_h=190, cap_h=44, quality=88):
    """pairs: list of (path_a, path_b, l1, l2, boxes_a, boxes_b)"""
    if not pairs:
        return
    n = len(pairs)
    rows_n = math.ceil(n / cols)
    pair_w = img_w * 2 + 4
    pad = 10
    hdr = 44
    W = cols * (pair_w + pad) + pad
    H = hdr + rows_n * (img_h + cap_h + pad) + pad
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 4, 10), f'{title}  (n={n} pairs)', fill=(15, 15, 15), font=FONT_TITLE)
    for i, (pa, pb, l1, l2, ba, bb) in enumerate(pairs):
        r, c = divmod(i, cols)
        x = pad + c * (pair_w + pad)
        y = hdr + r * (img_h + cap_h + pad)
        ta = read_rgb(pa, img_w, img_h, ba)
        tb = read_rgb(pb, img_w, img_h, bb)
        canvas.paste(ta, (x, y))
        canvas.paste(tb, (x + img_w + 4, y))
        draw.rectangle([x, y, x + pair_w - 1, y + img_h - 1], outline=(120, 120, 160), width=1)
        draw.text((x + 2, y + img_h + 3), l1[:84], fill=(10, 10, 10), font=FONT_SM)
        draw.text((x + 2, y + img_h + 20), l2[:88], fill=(60, 60, 110), font=FONT_XS)
    canvas.save(out_path, quality=quality, optimize=True)
    print(f'  saved {os.path.basename(out_path)} ({W}x{H}, {n} pairs)', flush=True)


def ncc64(pa, pb, flip_b=False):
    ia = cv2.imread(pa, cv2.IMREAD_GRAYSCALE)
    ib = cv2.imread(pb, cv2.IMREAD_GRAYSCALE)
    if ia is None or ib is None:
        return -1.0
    if flip_b:
        ib = cv2.flip(ib, 1)
    a = cv2.resize(ia, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(ib, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / max(denom, 1e-6))


def main():
    with open(f'{OUT}/secondary_audit_6421.csv', 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    by_idx = {int(r['cand_idx']): r for r in rows}

    # Also read original all_images_audit_v2 for leak_tag, center boxes, holdout/real abs paths
    with open(f'{POOL_V2}/manifests/all_images_audit_v2.csv', 'r', encoding='utf-8') as f:
        orig_rows = list(csv.DictReader(f))
    orig_by_key = {f"{r['source']}/{r['rel_path']}": r for r in orig_rows}

    with open(f'{OUT}/unified_crop_plan.csv', 'r', encoding='utf-8') as f:
        crop_plan = list(csv.DictReader(f))
    crop_by_idx = {int(r['cand_idx']): r for r in crop_plan}

    print('=== 1. ALL 13 CROPPED images with residual hr_ocr > 0 ===')
    crop_res = [r for r in rows if int(r['cropped']) == 1 and int(r['hr_ocr_count']) > 0]
    for r in crop_res:
        print(f"  [#{r['cand_idx']:>4s}] {r['v2_final_bucket'].split('/')[-1][:6]} {r['source']}/{r['rel_path']} kw={r['hr_ocr_kw']} -> {r['hr_ocr_texts']}")

    print('\n=== 2. ALL 17 UNCROPPED images with hr_ocr_kw > 0 ===')
    u_kw = [r for r in rows if int(r['cropped']) == 0 and int(r['hr_ocr_kw']) > 0]
    for r in u_kw:
        print(f"  [#{r['cand_idx']:>4s}] {r['v2_final_bucket'].split('/')[-1][:6]} {r['source']}/{r['rel_path']} -> {r['hr_ocr_texts']}")

    print('\n=== 3. UNCROPPED images with hr_ocr_count > 0 & kw==0 (65 total) ===')
    u_nokw = [r for r in rows if int(r['cropped']) == 0 and int(r['hr_ocr_count']) > 0 and int(r['hr_ocr_kw']) == 0]
    print('  by source:', Counter(r['source'] for r in u_nokw).most_common())
    for r in u_nokw:
        print(f"  [#{r['cand_idx']:>4s}] {r['source']}/{r['rel_path']} -> {r['hr_ocr_texts']}")

    print('\n=== 4. post_bar_max > 0.005 ===')
    pb_rows = [r for r in rows if fval(r, 'post_bar_max') > 0.005]
    for r in pb_rows:
        print(f"  [#{r['cand_idx']:>4s}] crop={r['cropped']} {r['source']}/{r['rel_path']} bar={r['post_bar_max']} ({r['post_bar_tb_lr']})")

    print('\n=== 5. Check wutdet_partA/0023520.jpg ===')
    wut_clean = [r for r in rows if r['source'] in ('wutdet_partA', 'seaships7000') and int(r['cropped']) == 0]
    for r in wut_clean:
        print(f"  [#{r['cand_idx']}] {r['source']}/{r['rel_path']} hr_ocr={r['hr_ocr_count']} txt={r['hr_ocr_texts']}")

    print('\n=== 6. Same-source SigLIP pair histogram ===')
    with open(f'{OUT}/sim_pairs_same.json') as f:
        ps = json.load(f)
    for lo, hi in [(0.94, 1.0), (0.93, 0.94), (0.92, 0.93), (0.91, 0.92), (0.90, 0.91), (0.89, 0.90), (0.88, 0.89), (0.87, 0.88)]:
        sub = [p for p in ps if lo <= p['sim'] < hi]
        sc = Counter(p['a_key'].split('/')[0] for p in sub).most_common(5)
        print(f'  [{lo:.2f}, {hi:.2f}): {len(sub):4d}  top_src={sc}')

    print('\n=== 7. Cross-source SigLIP >= 0.800 (ALL 25) ===')
    with open(f'{OUT}/sim_pairs_cross.json') as f:
        pc = json.load(f)
    for p in pc:
        print(f"  sim={p['sim']:.4f}  #{p['a_idx']} {p['a_key']}  <->  #{p['b_idx']} {p['b_key']}")

    print('\n=== 8. Top 10 vs holdout_downstream_eval (26) ===')
    for r in sorted(rows, key=lambda x: -fval(x, 'sec_ho_max_sim'))[:10]:
        print(f"  sim={fval(r,'sec_ho_max_sim'):.4f} [#{r['cand_idx']}] {r['source']}/{r['rel_path']} <-> {r['sec_ho_nn_key']}")

    print('\n=== 9. Top 10 vs real_hazy verified (499) ===')
    for r in sorted(rows, key=lambda x: -fval(x, 'sec_real_max_sim'))[:10]:
        print(f"  sim={fval(r,'sec_real_max_sim'):.4f} [#{r['cand_idx']}] {r['source']}/{r['rel_path']} <-> {r['sec_real_nn_key']} (F={fval(r,'fade_384'):.2f}, fog={fval(r,'v2_p_real_fog'):.2f})")

    print('\n=== 10. Check dhash_flip & dhash_same top NCC ===')
    with open(f'{OUT}/dhash_flip_pairs.json') as f:
        dfp = json.load(f)
    dfp_ncc = []
    for p in dfp:
        c = ncc64(p['a_abs'], p['b_abs'], flip_b=True)
        dfp_ncc.append((c, p))
    dfp_ncc.sort(key=lambda x: -x[0])
    print(f'  flip_dhash<=3 total={len(dfp)}, NCC>=0.85: {sum(1 for c,_ in dfp_ncc if c>=0.85)}, top5:')
    for c, p in dfp_ncc[:8]:
        print(f"    ncc={c:.3f} ham={p['ham']} #{p['a_idx']} {p['a_key']} <-> #{p['b_idx']} {p['b_key']}")

    with open(f'{OUT}/dhash_same_pairs.json') as f:
        dsp = json.load(f)
    dsp_ncc = []
    for p in dsp:
        c = ncc64(p['a_abs'], p['b_abs'], flip_b=False)
        dsp_ncc.append((c, p))
    dsp_ncc.sort(key=lambda x: -x[0])
    print(f'  same_dhash<=4 total={len(dsp)}, NCC>=0.90: {sum(1 for c,_ in dsp_ncc if c>=0.90)}, top5:')
    for c, p in dsp_ncc[:8]:
        print(f"    ncc={c:.3f} ham={p['ham']} #{p['a_idx']} {p['a_key']} <-> #{p['b_idx']} {p['b_key']}")

    print('\n=== 11. Haze & quality tail counts across 6421 ===')
    print('  fade>1.70:', sum(1 for r in rows if fval(r, 'fade_384') > 1.70))
    print('  v2_p_real_fog>0.70:', sum(1 for r in rows if fval(r, 'v2_p_real_fog') > 0.70), '>0.75:', sum(1 for r in rows if fval(r, 'v2_p_real_fog') > 0.75))
    print('  v2_p_real_fog>0.65 & fade>1.20:', sum(1 for r in rows if fval(r, 'v2_p_real_fog') > 0.65 and fval(r, 'fade_384') > 1.20))
    print('  p_hazy_zs>0.55:', sum(1 for r in rows if fval(r, 'p_hazy_zs') > 0.55))
    print('  dc_low_mean>0.52:', sum(1 for r in rows if fval(r, 'dc_low_mean') > 0.52))
    print('  dc_low_mean>0.45 & low_luma_std<0.08:', sum(1 for r in rows if fval(r, 'dc_low_mean') > 0.45 and fval(r, 'low_luma_std') < 0.08))
    print('  p_wm>=0.52:', sum(1 for r in rows if fval(r, 'v2_p_center_watermark') >= 0.52), '>=0.58:', sum(1 for r in rows if fval(r, 'v2_p_center_watermark') >= 0.58))
    print('  p_cgi>=0.50:', sum(1 for r in rows if fval(r, 'v2_p_synthetic_cgi_art') >= 0.50), '>=0.56:', sum(1 for r in rows if fval(r, 'v2_p_synthetic_cgi_art') >= 0.56))
    print('  p_lens>=0.52:', sum(1 for r in rows if fval(r, 'v2_p_lens_dirty_rain') >= 0.52), '>=0.55:', sum(1 for r in rows if fval(r, 'v2_p_lens_dirty_rain') >= 0.55))
    print('  p_filt>=0.68:', sum(1 for r in rows if fval(r, 'v2_p_color_filter_cast') >= 0.68), '>=0.72:', sum(1 for r in rows if fval(r, 'v2_p_color_filter_cast') >= 0.72))
    print('  rgb_ch_diff_mean<6.0:', sum(1 for r in rows if fval(r, 'rgb_ch_diff_mean') < 6.0))
    print('  lab_a<=-7.0:', sum(1 for r in rows if fval(r, 'lab_a_mean') <= -7.0))
    print('  green_cast>=0.045:', sum(1 for r in rows if fval(r, 'green_cast_idx') >= 0.045))

    print('\n=== 12. Building contact sheets ===', flush=True)

    def _hr_boxes(r):
        out = []
        try:
            for h in json.loads(r.get('hr_ocr_json', '[]') or '[]'):
                b = h.get('box', [0, 0, 0, 0])
                if b[2] > b[0] and b[3] > b[1]:
                    col = (255, 20, 20) if h.get('is_kw') else (255, 140, 0)
                    out.append((b, col, 3))
        except Exception:
            pass
        return out

    def _ctr_boxes(r):
        out = []
        o = orig_by_key.get(f"{r['source']}/{r['rel_path']}", {})
        try:
            for b in json.loads(o.get('ocr_center_boxes_json', '[]') or '[]'):
                xy = b.get('box', b.get('xyxy', b)) if isinstance(b, dict) else b[:4]
                out.append((xy, (255, 0, 0), 3))
        except Exception:
            pass
        return out

    # S01: All 13 cropped residual OCR
    make_grid(
        'S01: ALL 13 CROPPED images with residual high-res edge OCR',
        [(r['work_path'], f"#{r['cand_idx']} [{r['source']}] {os.path.basename(r['rel_path'])}",
          f"kw={r['hr_ocr_kw']} {r['hr_ocr_texts']}", _hr_boxes(r)) for r in crop_res],
        f'{SHEETS}/S01_cropped_residual_ocr_all13.jpg', cols=4, tile_w=460, tile_h=300,
    )

    # S02: All 17 uncropped keyword OCR
    make_grid(
        'S02: ALL 17 UNCROPPED images with NEW keyword high-res edge OCR',
        [(r['work_path'], f"#{r['cand_idx']} [{r['source']}] {os.path.basename(r['rel_path'])}",
          f"{r['v2_final_bucket'].split('/')[-1][:5]} {r['hr_ocr_texts']}", _hr_boxes(r)) for r in u_kw],
        f'{SHEETS}/S02_uncropped_hr_ocr_kw_all17.jpg', cols=4, tile_w=460, tile_h=300,
    )

    # S03 & S04: All 65 uncropped non-keyword OCR
    for pi, chunk in enumerate([u_nokw[:35], u_nokw[35:]], 1):
        make_grid(
            f'S0{2+pi}: UNCROPPED non-kw high-res edge OCR (part {pi}/2)',
            [(r['work_path'], f"#{r['cand_idx']} [{r['source']}] {os.path.basename(r['rel_path'])}",
              f"{r['hr_ocr_texts']}", _hr_boxes(r)) for r in chunk],
            f'{SHEETS}/S0{2+pi}_uncropped_hr_ocr_nokw_p{pi}.jpg', cols=5, tile_w=380, tile_h=245,
        )

    # S05: All 40 center_unremovable OCR
    ctr_rows = [r for r in rows if r['wm_zone_status'] == 'center_unremovable']
    make_grid(
        'S05: ALL 40 center_unremovable OCR images in manual_review_borderline',
        [(r['work_path'], f"#{r['cand_idx']} [{r['source']}] {os.path.basename(r['rel_path'])}",
          f"pwm={fval(r,'v2_p_center_watermark'):.2f} {r['ocr_wm_center_texts']}", _ctr_boxes(r)) for r in ctr_rows],
        f'{SHEETS}/S05_center_unremovable_all40.jpg', cols=5, tile_w=380, tile_h=245,
    )

    # S06: Special small buckets (post_bars, wutdet uncropped, all modd2, all multiaqua, all ots_sea_clean, all 7 OWI_train tags)
    s06_items = []
    seen_s06 = set()
    def _add_s06(r, tag):
        ci = int(r['cand_idx'])
        if ci in seen_s06:
            return
        seen_s06.add(ci)
        s06_items.append((r['work_path'], f"[{tag}] #{ci} {r['source']}/{os.path.basename(r['rel_path'])}",
                          f"F={fval(r,'fade_384'):.2f} fog={fval(r,'v2_p_real_fog'):.2f} fl={fval(r,'v2_p_color_filter_cast'):.2f} la={fval(r,'lab_a_mean'):.1f} bar={r['post_bar_max']}", None))
    for r in pb_rows:
        _add_s06(r, 'BAR')
    for r in wut_clean:
        _add_s06(r, 'WUT_UNC')
    for r in rows:
        if r['source'] == 'modd2_keyframes':
            _add_s06(r, 'MODD2')
    for r in rows:
        if r['source'] == 'multiaqua_sample':
            _add_s06(r, 'MULTIAQ')
    for r in rows:
        if r['source'] == 'ots_sea_clean':
            _add_s06(r, 'OTS_SEA')
    for r in rows:
        o = orig_by_key.get(f"{r['source']}/{r['rel_path']}", {})
        if o.get('v2_leak_tag', ''):
            _add_s06(r, f"OWI:{fval(o,'v2_leak_sim'):.2f}")
    make_grid('S06: Post-bars, uncropped WUTDet, MODD2(7), MultiAqua(2), OTS_SEA(10), OWI_train(7)',
              s06_items, f'{SHEETS}/S06_special_small_buckets.jpg', cols=5, tile_w=380, tile_h=245)

    # S07: Border crop before/after verification (largest crops + 5 clean_ready + mrb web sources)
    cr5 = [cp for cp in crop_plan if cp['bucket'] == 'clean_ready']
    mrb_web = [cp for cp in crop_plan if cp['bucket'] == 'manual_review_borderline' and cp['source'] in ('marine_obj_insseg', 'marishipinsseg', 'mcships_lite', 'small_shipinsseg')]
    big_cp = sorted(crop_plan, key=lambda x: -(fval(x, 'ct') + fval(x, 'cb') + fval(x, 'cl') + fval(x, 'cr')))[:10]
    pick_cp = []
    seen_cp = set()
    for cp in cr5 + mrb_web[:7] + big_cp[:8]:
        ci = int(cp['cand_idx'])
        if ci not in seen_cp and len(pick_cp) < 18:
            seen_cp.add(ci)
            pick_cp.append(cp)
    s07_pairs = []
    for cp in pick_cp:
        ci = int(cp['cand_idx'])
        r = by_idx[ci]
        box = [int(cp['x1']), int(cp['y1']), int(cp['x2']), int(cp['y2'])]
        s07_pairs.append((
            r['abs_path'], r['work_path'],
            f"#{ci} [{cp['bucket'][:5]}] {cp['source']}/{os.path.basename(cp['rel_path'])}",
            f"crop t={cp['ct']} b={cp['cb']} l={cp['cl']} r={cp['cr']} ({cp['reasons']}) {cp['ocr_wm_border_texts'][:30]}",
            [(box, (0, 210, 0), 4)], None,
        ))
    make_pair_grid('S07: Border Crop BEFORE (green box) -> AFTER (lossless PNG)',
                   s07_pairs, f'{SHEETS}/S07_border_crop_before_after.jpg', cols=3, img_w=290, img_h=195)

    # S08: Top 40 v2_p_center_watermark
    top_wm = sorted(rows, key=lambda x: -fval(x, 'v2_p_center_watermark'))[:40]
    make_grid(
        'S08: Top 40 v2_p_center_watermark across ALL 6,421 (check semi-transparent WM)',
        [(r['work_path'], f"#{r['cand_idx']} pwm={fval(r,'v2_p_center_watermark'):.3f} [{r['source']}]",
          f"{r['v2_final_bucket'].split('/')[-1][:5]} {os.path.basename(r['rel_path'])} {r['work_w']}x{r['work_h']}", None) for r in top_wm],
        f'{SHEETS}/S08_top_watermark_siglip_40.jpg', cols=5, tile_w=380, tile_h=245,
    )

    # S09: Top 35 v2_p_synthetic_cgi_art
    top_cgi = sorted(rows, key=lambda x: -fval(x, 'v2_p_synthetic_cgi_art'))[:35]
    make_grid(
        'S09: Top 35 v2_p_synthetic_cgi_art across ALL 6,421',
        [(r['work_path'], f"#{r['cand_idx']} cgi={fval(r,'v2_p_synthetic_cgi_art'):.3f} [{r['source']}]",
          f"{r['v2_final_bucket'].split('/')[-1][:5]} {os.path.basename(r['rel_path'])}", None) for r in top_cgi],
        f'{SHEETS}/S09_top_cgi_art_35.jpg', cols=5, tile_w=380, tile_h=245,
    )

    # S10: Top 35 v2_p_lens_dirty_rain
    top_lens = sorted(rows, key=lambda x: -fval(x, 'v2_p_lens_dirty_rain'))[:35]
    make_grid(
        'S10: Top 35 v2_p_lens_dirty_rain across ALL 6,421',
        [(r['work_path'], f"#{r['cand_idx']} lens={fval(r,'v2_p_lens_dirty_rain'):.3f} [{r['source']}]",
          f"F={fval(r,'fade_384'):.2f} {os.path.basename(r['rel_path'])}", None) for r in top_lens],
        f'{SHEETS}/S10_top_lens_dirty_rain_35.jpg', cols=5, tile_w=380, tile_h=245,
    )

    # S11: Top 40 color filter / sepia / low ch_diff / green cast
    top_filt = sorted(rows, key=lambda x: -fval(x, 'v2_p_color_filter_cast'))[:25]
    low_ch = sorted(rows, key=lambda x: fval(x, 'rgb_ch_diff_mean'))[:10]
    hi_grn = sorted(rows, key=lambda x: -fval(x, 'green_cast_idx'))[:10]
    s11, seen11 = [], set()
    for tag, grp in [('FILT', top_filt), ('LOWC', low_ch), ('GRN', hi_grn)]:
        for r in grp:
            ci = int(r['cand_idx'])
            if ci not in seen11 and len(s11) < 40:
                seen11.add(ci)
                s11.append((r['work_path'], f"[{tag}] #{ci} fl={fval(r,'v2_p_color_filter_cast'):.2f} ch={fval(r,'rgb_ch_diff_mean'):.1f} [{r['source']}]",
                            f"grn={fval(r,'green_cast_idx'):.3f} la={fval(r,'lab_a_mean'):.1f} lb={fval(r,'lab_b_mean'):.1f} {os.path.basename(r['rel_path'])}", None))
    make_grid('S11: Top color_filter_cast(25) + lowest rgb_ch_diff(10) + worst green_cast(5)',
              s11, f'{SHEETS}/S11_top_color_filter_bw_40.jpg', cols=5, tile_w=380, tile_h=245)

    # S12: Top 40 v2_p_real_fog across ALL 6,421
    top_fog = sorted(rows, key=lambda x: -fval(x, 'v2_p_real_fog'))[:40]
    make_grid(
        'S12: Top 40 v2_p_real_fog across ALL 6,421 (check real mist/haze leakage)',
        [(r['work_path'], f"#{r['cand_idx']} fog={fval(r,'v2_p_real_fog'):.3f} F={fval(r,'fade_384'):.2f} [{r['source']}]",
          f"hz={fval(r,'p_hazy_zs'):.2f} dcl={fval(r,'dc_low_mean'):.2f} std={fval(r,'low_luma_std'):.2f} {r['v2_final_bucket'].split('/')[-1][:5]}", None) for r in top_fog],
        f'{SHEETS}/S12_top_haze_fog_v2_40.jpg', cols=5, tile_w=380, tile_h=245,
    )

    # S13: Top 40 composite haze score (fade_384 + v2_p_real_fog + p_hazy_zs + dc_low_mean - low_luma_std)
    def _haze_score(r):
        return (fval(r, 'fade_384') / 1.85) + 1.2 * fval(r, 'v2_p_real_fog') + 0.8 * fval(r, 'p_hazy_zs') + 0.9 * fval(r, 'dc_low_mean') - 1.2 * fval(r, 'low_luma_std')
    top_hz = sorted(rows, key=lambda x: -_haze_score(x))[:40]
    make_grid(
        'S13: Top 40 composite HAZE score (FADE + fog + p_hazy_zs + dc_low - std)',
        [(r['work_path'], f"#{r['cand_idx']} S={_haze_score(r):.2f} F={fval(r,'fade_384'):.2f} fog={fval(r,'v2_p_real_fog'):.2f} [{r['source']}]",
          f"hz={fval(r,'p_hazy_zs'):.2f} dcl={fval(r,'dc_low_mean'):.2f} std={fval(r,'low_luma_std'):.2f} {os.path.basename(r['rel_path'])}", None) for r in top_hz],
        f'{SHEETS}/S13_top_haze_composite_40.jpg', cols=5, tile_w=380, tile_h=245,
    )

    # S14: Next tier haze (ranks 41-80 by composite haze) + top fade_384 > 1.78
    top_fade = sorted(rows, key=lambda x: -fval(x, 'fade_384'))[:35]
    make_grid(
        'S14: Top 35 raw FADE_384 across ALL 6,421 (overcast vs actual haze)',
        [(r['work_path'], f"#{r['cand_idx']} F={fval(r,'fade_384'):.3f} fog={fval(r,'v2_p_real_fog'):.2f} [{r['source']}]",
          f"hz={fval(r,'p_hazy_zs'):.2f} dcl={fval(r,'dc_low_mean'):.2f} std={fval(r,'low_luma_std'):.2f} {r['v2_final_bucket'].split('/')[-1][:5]}", None) for r in top_fade],
        f'{SHEETS}/S14_top_haze_raw_fade_35.jpg', cols=5, tile_w=380, tile_h=245,
    )

    # S15: Same-source similarity pairs stratified from 0.948 down to 0.880 (24 pairs)
    pick_ps = []
    # Top 12 highest + 4 from [0.92,0.93) + 4 from [0.90,0.915) + 4 from [0.885,0.90)
    pick_ps.extend(ps[:12])
    for lo, hi, k in [(0.915, 0.930, 4), (0.900, 0.915, 4), (0.885, 0.900, 4)]:
        band = [p for p in ps if lo <= p['sim'] < hi]
        step = max(1, len(band) // k)
        pick_ps.extend(band[::step][:k])
    s15 = [(by_idx[p['a_idx']]['work_path'], by_idx[p['b_idx']]['work_path'],
            f"sim={p['sim']:.4f}  #{p['a_idx']} vs #{p['b_idx']}  [{p['a_key'].split('/')[0]}]",
            f"{os.path.basename(p['a_key'])}  <->  {os.path.basename(p['b_key'])}", None, None) for p in pick_ps[:24]]
    make_pair_grid('S15: Same-source SigLIP top & stratified pairs (0.948 -> 0.885)',
                   s15, f'{SHEETS}/S15_sim_pairs_same_24.jpg', cols=3, img_w=285, img_h=185)

    # S16: ALL 25 cross-source SigLIP pairs >= 0.800
    s16 = [(by_idx[p['a_idx']]['work_path'], by_idx[p['b_idx']]['work_path'],
            f"sim={p['sim']:.4f}  #{p['a_idx']} {p['a_key'].split('/')[0]} <-> #{p['b_idx']} {p['b_key'].split('/')[0]}",
            f"{os.path.basename(p['a_key'])}  <->  {os.path.basename(p['b_key'])}", None, None) for p in pc]
    make_pair_grid('S16: ALL 25 Cross-source SigLIP pairs >= 0.800',
                   s16, f'{SHEETS}/S16_sim_pairs_cross_all25.jpg', cols=3, img_w=285, img_h=185)

    # S17: Holdout top 6 + Real_hazy top 6 + Flip_dhash top 6 + Same_dhash top 6
    s17 = []
    for r in sorted(rows, key=lambda x: -fval(x, 'sec_ho_max_sim'))[:6]:
        ho_abs = orig_by_key[r['sec_ho_nn_key']]['abs_path']
        s17.append((r['work_path'], ho_abs, f"[HO] sim={fval(r,'sec_ho_max_sim'):.4f} #{r['cand_idx']} vs holdout",
                    f"{os.path.basename(r['rel_path'])} <-> {os.path.basename(r['sec_ho_nn_key'])}", None, None))
    for r in sorted(rows, key=lambda x: -fval(x, 'sec_real_max_sim'))[:6]:
        re_abs = orig_by_key[r['sec_real_nn_key']]['abs_path']
        s17.append((r['work_path'], re_abs, f"[REAL] sim={fval(r,'sec_real_max_sim'):.4f} #{r['cand_idx']} vs real_hazy",
                    f"{os.path.basename(r['rel_path'])} <-> {os.path.basename(r['sec_real_nn_key'])}", None, None))
    for c, p in dfp_ncc[:6]:
        s17.append((p['a_abs'], p['b_abs'], f"[FLIP] ncc={c:.3f} ham={p['ham']} #{p['a_idx']} vs #{p['b_idx']}",
                    f"{p['a_key'].split('/')[0]}/{os.path.basename(p['a_key'])} <-> {p['b_key'].split('/')[0]}/{os.path.basename(p['b_key'])}", None, None))
    for c, p in dsp_ncc[:6]:
        s17.append((p['a_abs'], p['b_abs'], f"[DHASH] ncc={c:.3f} ham={p['ham']} #{p['a_idx']} vs #{p['b_idx']}",
                    f"{p['a_key'].split('/')[0]}/{os.path.basename(p['a_key'])} <-> {p['b_key'].split('/')[0]}/{os.path.basename(p['b_key'])}", None, None))
    make_pair_grid('S17: Holdout(6) + RealHazy(6) + MirrorFlip(6) + PostDHash(6) top pairs',
                   s17, f'{SHEETS}/S17_holdout_real_flip_dhash_24.jpg', cols=3, img_w=285, img_h=185)

    # S18: Daylight/glare extremes + medium ship extremes
    top_sun = sorted(rows, key=lambda x: -fval(x, 'v2_p_harsh_sun_glare'))[:12]
    top_sat = sorted(rows, key=lambda x: -fval(x, 'sky_sat_mean'))[:12]
    top_shp = sorted(rows, key=lambda x: -fval(x, 'ship_max_ratio'))[:11]
    s18, seen18 = [], set()
    for tag, grp in [('SUN', top_sun), ('SAT', top_sat), ('SHIP', top_shp)]:
        for r in grp:
            ci = int(r['cand_idx'])
            if ci not in seen18:
                seen18.add(ci)
                s18.append((r['work_path'], f"[{tag}] #{ci} sun={fval(r,'v2_p_harsh_sun_glare'):.2f} sat={fval(r,'sky_sat_mean'):.2f} sh={fval(r,'ship_max_ratio'):.2f}",
                            f"gl={fval(r,'water_glint_frac'):.3f} [{r['source']}] {os.path.basename(r['rel_path'])}", None))
    make_grid('S18: Extremes of mild_daylight (sun/sky_sat) & medium_ship (0.31-0.32)',
              s18, f'{SHEETS}/S18_daylight_glare_ship_extremes.jpg', cols=5, tile_w=380, tile_h=245)

    print('=== ALL 18 SHEETS DONE ===', flush=True)


if __name__ == '__main__':
    main()
