#!/usr/bin/env python3
"""Step 3: 4 targeted calibration sheets (S19-S22) to pin down exact haze cutoff,
stock-agency faint tiled watermarks, flagged lars_v1 video siblings, and web-source pwm/color tails."""
import csv
import json
import math
import os
import re
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = '/home/xieyuhang/Learn/BasicSR'
OUT = os.path.join(ROOT, 'research/data_maritime_haze_v2_clear')
SHEETS = os.path.join(OUT, 'audit_sheets')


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
    ]:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


FT = load_font(22)
FS = load_font(12)
FX = load_font(11)


def read_rgb(path, max_w=380, max_h=245, enhance_wm=False):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return Image.new('RGB', (max_w, max_h), (40, 40, 40))
    if enhance_wm:
        # Mild CLAHE on L channel to pop faint tiled stock watermarks in skies!
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        im = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    sc = min(max_w / w, max_h / h)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = Image.new('RGB', (max_w, max_h), (242, 242, 242))
    canvas.paste(Image.fromarray(resized), ((max_w - nw) // 2, (max_h - nh) // 2))
    return canvas


def make_grid(title, items, out_path, cols=5, tile_w=380, tile_h=245, enhance_wm=False):
    if not items:
        print(f'  skip empty {out_path}')
        return
    n = len(items)
    rows_n = math.ceil(n / cols)
    pad, hdr, cap_h = 8, 44, 44
    W = cols * (tile_w + pad) + pad
    H = hdr + rows_n * (tile_h + cap_h + pad) + pad
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 4, 10), f'{title}  (n={n})', fill=(15, 15, 15), font=FT)
    for i, (path, l1, l2) in enumerate(items):
        r, c = divmod(i, cols)
        x = pad + c * (tile_w + pad)
        y = hdr + r * (tile_h + cap_h + pad)
        canvas.paste(read_rgb(path, tile_w, tile_h, enhance_wm=enhance_wm), (x, y))
        draw.rectangle([x, y, x + tile_w - 1, y + tile_h - 1], outline=(185, 185, 185), width=1)
        draw.text((x + 2, y + tile_h + 3), l1[:58], fill=(10, 10, 10), font=FS)
        draw.text((x + 2, y + tile_h + 20), l2[:62], fill=(60, 60, 100), font=FX)
    canvas.save(out_path, quality=88, optimize=True)
    print(f'  saved {os.path.basename(out_path)} ({W}x{H}, {n} tiles)', flush=True)


def haze_score(r):
    return (
        fval(r, 'fade_384') / 1.85
        + 1.2 * fval(r, 'v2_p_real_fog')
        + 0.8 * fval(r, 'p_hazy_zs')
        + 0.9 * fval(r, 'dc_low_mean')
        - 1.2 * fval(r, 'low_luma_std')
    )


def main():
    with open(f'{OUT}/secondary_audit_6421.csv', 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    # Print haze band counts
    print('=== Haze band counts ===')
    for th in [0.74, 0.72, 0.70, 0.68, 0.65]:
        print(f'  v2_p_real_fog >= {th:.2f}: {sum(1 for r in rows if fval(r, "v2_p_real_fog") >= th)}')
    for th in [2.15, 2.05, 2.00, 1.95, 1.90, 1.85, 1.80]:
        print(f'  composite S >= {th:.2f}: {sum(1 for r in rows if haze_score(r) >= th)}')
    for th in [0.60, 0.55, 0.52, 0.50]:
        print(f'  p_hazy_zs >= {th:.2f}: {sum(1 for r in rows if fval(r, "p_hazy_zs") >= th)}')

    # S19: Haze calibration boundary: 15 from fog in [0.66, 0.74] + 20 from S in [1.85, 2.10]
    fog_band = sorted([r for r in rows if 0.66 <= fval(r, 'v2_p_real_fog') < 0.74], key=lambda x: -fval(x, 'v2_p_real_fog'))
    s_band = sorted([r for r in rows if 1.85 <= haze_score(r) < 2.10], key=lambda x: -haze_score(x))
    step_f = max(1, len(fog_band) // 15)
    step_s = max(1, len(s_band) // 20)
    s19 = []
    seen = set()
    for r in fog_band[::step_f][:15]:
        seen.add(r['cand_idx'])
        s19.append((r['work_path'], f"[FOG] #{r['cand_idx']} fog={fval(r,'v2_p_real_fog'):.3f} F={fval(r,'fade_384'):.2f} S={haze_score(r):.2f}",
                    f"hz={fval(r,'p_hazy_zs'):.2f} dcl={fval(r,'dc_low_mean'):.2f} [{r['source']}]"))
    for r in s_band[::step_s]:
        if r['cand_idx'] not in seen and len(s19) < 35:
            seen.add(r['cand_idx'])
            s19.append((r['work_path'], f"[S] #{r['cand_idx']} S={haze_score(r):.2f} fog={fval(r,'v2_p_real_fog'):.2f} F={fval(r,'fade_384'):.2f}",
                        f"hz={fval(r,'p_hazy_zs'):.2f} dcl={fval(r,'dc_low_mean'):.2f} [{r['source']}]"))
    make_grid('S19: Haze boundary calibration — fog[0.66-0.74] & S[1.85-2.10]', s19, f'{SHEETS}/S19_haze_boundary_35.jpg')

    # S20: ALL cropped/border stock-agency images with CLAHE contrast boost to spot faint sky tiled watermarks!
    stock_re = re.compile(r'(汇图|huitu|图虫|tuchong|tuehong|视觉中国|vcg|全景|quanjing|红动|hongdong|千图|摄图|包图|图行天下|photophoto|昵图|nipic|dreamstime|shutterstock)', re.IGNORECASE)
    stock_rows = [r for r in rows if stock_re.search((r.get('ocr_wm_border_texts', '') or '') + ' ' + (r.get('hr_ocr_texts', '') or ''))]
    print(f'\n=== Stock-agency OCR border rows (post-crop check): {len(stock_rows)} ===')
    # Prioritize huitu/tuchong/vcg/quanjing/hongdong first (most likely to have faint sky tile!)
    hi_risk_re = re.compile(r'(汇图|huitu|图虫|tuchong|tuehong|视觉中国|vcg|全景|quanjing|红动|hongdong|千图|摄图|包图)', re.IGNORECASE)
    hi_stock = [r for r in stock_rows if hi_risk_re.search((r.get('ocr_wm_border_texts', '') or '') + ' ' + (r.get('hr_ocr_texts', '') or ''))]
    print(f'  High-risk tiled agencies (huitu/tuchong/vcg/quanjing/hongdong): {len(hi_stock)}')
    for r in hi_stock:
        print(f"    #{r['cand_idx']} [{r['source']}] {os.path.basename(r['rel_path'])} -> {r['ocr_wm_border_texts'][:50]} | {r['hr_ocr_texts'][:40]}")
    # Also add web-source images with pwm >= 0.48
    web_srcs = {'marine_obj_insseg', 'marishipinsseg', 'small_shipinsseg', 'mcships_lite'}
    web_wm = sorted([r for r in rows if r['source'] in web_srcs and fval(r, 'v2_p_center_watermark') >= 0.48],
                    key=lambda x: -fval(x, 'v2_p_center_watermark'))
    print(f'  Web sources with pwm >= 0.48: {len(web_wm)}')
    s20_items = []
    seen20 = set()
    for r in hi_stock:
        seen20.add(r['cand_idx'])
        s20_items.append((r['work_path'], f"[STK] #{r['cand_idx']} [{r['source']}] {os.path.basename(r['rel_path'])}",
                          f"pwm={fval(r,'v2_p_center_watermark'):.2f} {(r['ocr_wm_border_texts'] or r['hr_ocr_texts'])[:45]}"))
    for r in web_wm:
        if r['cand_idx'] not in seen20 and len(s20_items) < 40:
            seen20.add(r['cand_idx'])
            s20_items.append((r['work_path'], f"[WWM] #{r['cand_idx']} pwm={fval(r,'v2_p_center_watermark'):.2f} [{r['source']}]",
                              f"{os.path.basename(r['rel_path'])} {r['work_w']}x{r['work_h']}"))
    make_grid('S20: CLAHE-enhanced stock-agency cropped + web pwm>=0.48 (spot faint tiled WM!)',
              s20_items, f'{SHEETS}/S20_clahe_stock_and_web_wm.jpg', enhance_wm=True)

    # S21: Flagged lars_v1 video siblings (yt019, yt073, inhouse_seq_113, yt090, yt052) + ALL low-ch_diff [3.0, 5.2]
    sib_re = re.compile(r'(yt019_|yt073_|yt052_|yt090_|inhouse_seq_113_)')
    sibs = [r for r in rows if r['source'] == 'lars_v1' and sib_re.search(r['rel_path'])]
    print(f'\n=== Flagged lars_v1 sequence siblings: {len(sibs)} ===')
    for r in sibs:
        print(f"    #{r['cand_idx']} crop={r['cropped']} {r['rel_path']}")
    s21 = [(r['work_path'], f"[SIB] #{r['cand_idx']} c={r['cropped']} {os.path.basename(r['rel_path'])}",
            f"F={fval(r,'fade_384'):.2f} ch={fval(r,'rgb_ch_diff_mean'):.1f} ln={fval(r,'v2_p_lens_dirty_rain'):.2f}") for r in sibs]
    make_grid('S21: ALL sibling frames of flagged lars_v1 sequences (yt019/yt073/yt052/yt090/seq113)',
              s21, f'{SHEETS}/S21_lars_flagged_siblings.jpg', cols=5, tile_w=380, tile_h=245)

    # S22: Color filter boundary [0.66, 0.74] + low ch_diff [3.8, 5.0] + check rotated/sideways candidate ships?
    # Also simulate greedy dedup counts at several thresholds!
    fl_band = sorted([r for r in rows if 0.66 <= fval(r, 'v2_p_color_filter_cast') < 0.74], key=lambda x: -fval(x, 'v2_p_color_filter_cast'))
    ch_band = sorted([r for r in rows if 3.8 <= fval(r, 'rgb_ch_diff_mean') <= 5.0], key=lambda x: fval(x, 'rgb_ch_diff_mean'))
    s22 = []
    for r in fl_band[::max(1, len(fl_band)//20)][:20]:
        s22.append((r['work_path'], f"[FL] #{r['cand_idx']} fl={fval(r,'v2_p_color_filter_cast'):.3f} ch={fval(r,'rgb_ch_diff_mean'):.1f}",
                    f"la={fval(r,'lab_a_mean'):.1f} lb={fval(r,'lab_b_mean'):.1f} [{r['source']}] {os.path.basename(r['rel_path'])}"))
    for r in ch_band[:15]:
        s22.append((r['work_path'], f"[CH] #{r['cand_idx']} ch={fval(r,'rgb_ch_diff_mean'):.2f} fl={fval(r,'v2_p_color_filter_cast'):.2f}",
                    f"fog={fval(r,'v2_p_real_fog'):.2f} [{r['source']}] {os.path.basename(r['rel_path'])}"))
    make_grid('S22: Color filter boundary [0.66-0.74] (20) + low ch_diff [3.8-5.0] (15)',
              s22, f'{SHEETS}/S22_color_filter_ch_boundary.jpg')

    # Print greedy dedup simulation on sim_pairs_same.json
    with open(f'{OUT}/sim_pairs_same.json') as f:
        ps = json.load(f)
    fixed_srcs = {'wutdet_partA', 'wsodd', 'seaships7000', 'waterscenes_mini', 'shore_livecams', 'modd2_keyframes', 'mvtd_keyframes', 'lars_v1'}
    print('\n=== Greedy same-source dedup drop counts (approximate, from pairs >= 0.870) ===')
    for tf, tg in [(0.915, 0.948), (0.910, 0.930), (0.905, 0.920), (0.900, 0.915), (0.895, 0.910), (0.890, 0.905)]:
        dropped = set()
        for p in ps:
            src = p['a_key'].split('/')[0]
            th = tf if src in fixed_srcs else tg
            if p['sim'] < th:
                continue
            a, b = p['a_idx'], p['b_idx']
            if a in dropped or b in dropped:
                continue
            # Prefer clean_ready > border_crop > manual_review, higher musiq
            ra, rb = rows[a], rows[b]
            ka = (0 if ra['v2_final_bucket'].endswith('clean_ready') else (1 if ra['v2_final_bucket'].endswith('border_crop_needed') else 2), -fval(ra, 'musiq'))
            kb = (0 if rb['v2_final_bucket'].endswith('clean_ready') else (1 if rb['v2_final_bucket'].endswith('border_crop_needed') else 2), -fval(rb, 'musiq'))
            dropped.add(b if ka <= kb else a)
        by_s = Counter(rows[i]['source'] for i in dropped).most_common(6)
        print(f'  fixed>={tf:.3f}, gen>={tg:.3f} -> drop {len(dropped):4d}  top={by_s}')


if __name__ == '__main__':
    main()
