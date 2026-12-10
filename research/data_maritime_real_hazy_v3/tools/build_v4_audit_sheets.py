#!/usr/bin/env python3
"""Build crisp, labeled visual audit contact sheets for V4 forensic review."""
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(0)

STAGE = '/home/xieyuhang/Learn/BasicSR/datasets/MaritimeRealHazy_V3_Staging'
CSV_P = os.path.join(STAGE, 'manifests/v4_forensic_wm_synth_4465.csv')
OUT_DIR = os.path.join(STAGE, 'visual_audits/v4_forensic')
os.makedirs(OUT_DIR, exist_ok=True)


def _rank_norm(vals):
    arr = np.asarray(vals, dtype=np.float64)
    order = np.argsort(arr)
    rnk = np.empty_like(arr)
    rnk[order] = np.linspace(0.0, 1.0, len(arr))
    return rnk


def make_sheet(out_name, items, cols=6, tw=270, th=180, mode='normal', title=''):
    """items: list of (row_dict, label_line1, label_line2)"""
    if not items:
        return None
    lh = 30
    extra_h = 54 if mode in ('bot_zoom', 'top_zoom') else 0
    cell_w = tw + 6
    cell_h = th + extra_h + lh + 6
    nrows = (len(items) + cols - 1) // cols
    hdr = 28 if title else 4
    canvas = Image.new('RGB', (cols * cell_w + 6, nrows * cell_h + hdr + 6), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((10, 7), '%s  (n=%d)' % (title, len(items)), fill=(255, 230, 110))

    def load_tile(item):
        r, l1, l2 = item
        p = os.path.join(STAGE, r['final_dst_rel'])
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            return Image.new('RGB', (tw, th + extra_h), (80, 20, 20)), l1, l2, r['final_top']
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if mode == 'clahe':
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            cl = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
            lab[:, :, 0] = (0.35 * lab[:, :, 0] + 0.65 * cl.apply(lab[:, :, 0])).astype(np.uint8)
            rgb = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)
        # Letterbox/fit inside tw x th preserving aspect
        sc = min(tw / float(w), th / float(h))
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        rs = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        box = np.full((th + extra_h, tw, 3), 32, dtype=np.uint8)
        ox = (tw - nw) // 2
        oy = (th - nh) // 2
        box[oy:oy + nh, ox:ox + nw] = rs
        if mode == 'bot_zoom':
            by0 = max(0, int(round(h * 0.84)))
            hx = max(1, w // 2)
            bl = cv2.resize(rgb[by0:h, 0:hx], (tw // 2 - 2, extra_h - 4), interpolation=cv2.INTER_AREA)
            br = cv2.resize(rgb[by0:h, w - hx:w], (tw // 2 - 2, extra_h - 4), interpolation=cv2.INTER_AREA)
            box[th + 2:th + extra_h - 2, 1:tw // 2 - 1] = bl
            box[th + 2:th + extra_h - 2, tw // 2 + 1:tw - 1] = br
            # Thin yellow divider line
            box[th:th + 2, :] = (230, 190, 40)
        elif mode == 'top_zoom':
            ty1 = min(h, max(4, int(round(h * 0.16))))
            hx = max(1, w // 2)
            tl = cv2.resize(rgb[0:ty1, 0:hx], (tw // 2 - 2, extra_h - 4), interpolation=cv2.INTER_AREA)
            tr = cv2.resize(rgb[0:ty1, w - hx:w], (tw // 2 - 2, extra_h - 4), interpolation=cv2.INTER_AREA)
            box[th + 2:th + extra_h - 2, 1:tw // 2 - 1] = tl
            box[th + 2:th + extra_h - 2, tw // 2 + 1:tw - 1] = tr
            box[th:th + 2, :] = (90, 210, 245)
        return Image.fromarray(box), l1, l2, r['final_top']

    with ThreadPoolExecutor(max_workers=8) as ex:
        tiles = list(ex.map(load_tile, items))

    for k, (im, l1, l2, ftop) in enumerate(tiles):
        rr = k // cols
        cc = k % cols
        x = 6 + cc * cell_w
        y = hdr + rr * cell_h
        # Border color: green for chosen, slate for clean
        bc = (60, 195, 110) if ftop == 'chosen' else (80, 100, 130)
        draw.rectangle([x - 1, y - 1, x + tw, y + th + extra_h + lh], outline=bc, width=1)
        canvas.paste(im, (x, y))
        c1 = (160, 255, 190) if ftop == 'chosen' else (225, 232, 242)
        draw.text((x + 3, y + th + extra_h + 2), l1[:42], fill=c1)
        draw.text((x + 3, y + th + extra_h + 15), l2[:42], fill=(255, 195, 120))

    op = os.path.join(OUT_DIR, out_name)
    canvas.save(op, quality=88)
    print('  wrote %-38s  %3d tiles  (%dx%d)' % (out_name, len(items), canvas.width, canvas.height), flush=True)
    return op


def short_bn(r):
    bn = os.path.basename(r['final_dst_rel'])
    bn = bn.replace('2022trainboat__JPEGImages__', 'tr_')
    bn = bn.replace('2022testboat__JPEGImages__', 'te_')
    bn = bn.replace('Boat-Train__pic__', 'BT_')
    bn = bn.replace('Boat-Test__JPEGImages__', 'BTe_')
    bn = bn.replace('trainboat__train__', 'tb_')
    bn = bn.replace('testboat__train__', 'teb_')
    bn = bn.replace('192.168.0.64_01_', 'cam64_')
    bn = bn.replace('train__', '')
    return bn[:28]


def main():
    t0 = time.time()
    rows = list(csv.DictReader(open(CSV_P, encoding='utf-8')))
    for r in rows:
        r['_fake_pref'] = 1 if any(p in os.path.basename(r['final_dst_rel']).lower() for p in ('fog-dsc', 'fog-img', 'fog-vl', 'shenghai168')) else 0
        for k in ('m_c_stock_wm', 'm_cl_stock_wm', 'm_cl_corner_sig', 'm_bot_wm', 'm_top_wm',
                  'm_c_overexp_veil', 'm_c_synth_fog', 'm_c_clear_nofog', 'm_c_smoke_nonfog',
                  'm_c_art_cgi', 'm_c_rain_lens', 'm_c_no_water_land', 'v2_p_center_watermark',
                  'g_p01', 'sat254_all', 'blue_sky_frac', 'rgb_diff_p95', 'rgb_cast_max',
                  'fade_384', 'v4_ocr_ctr_max_sc', 'v4_ocr_bot_crop_need', 'min_all', 'p_water_vs_land'):
            r['_' + k] = float(r.get(k) or 0.0)

    nf = [r for r in rows if r['_fake_pref'] == 0]
    r_v2 = _rank_norm([r['_v2_p_center_watermark'] for r in nf])
    r_cw = _rank_norm([r['_m_c_stock_wm'] for r in nf])
    r_cl = _rank_norm([r['_m_cl_stock_wm'] for r in nf])
    for i, r in enumerate(nf):
        r['_wm_combo'] = 0.35 * r_v2[i] + 0.25 * r_cw[i] + 0.40 * r_cl[i]
        r['_wm_max'] = max(r_v2[i], r_cw[i], r_cl[i])

    # Clear previous sheets
    for fn in os.listdir(OUT_DIR):
        if fn.endswith('.jpg'):
            os.remove(os.path.join(OUT_DIR, fn))

    # S01: ALL center OCR hits
    ctr = sorted([r for r in nf if int(r['v4_ocr_ctr_cnt'] or 0) > 0],
                 key=lambda x: (-int(x['v4_ocr_ctr_kw'] or 0), -x['_v4_ocr_ctr_max_sc']))
    make_sheet('S01_ocr_ctr_1.jpg',
               [(r, '[%s%s] %s/%s' % (r['final_top'][0].upper(), '*' if r['v4_ocr_ctr_kw']=='1' else '', r['source'][:8], short_bn(r)),
                 r['v4_ocr_ctr_texts'][:42]) for r in ctr[:54]],
               cols=6, mode='clahe', title='S01a OCR Center Hits (CLAHE view, top 54)')
    if len(ctr) > 54:
        make_sheet('S01b_ocr_ctr_2.jpg',
                   [(r, '[%s%s] %s/%s' % (r['final_top'][0].upper(), '*' if r['v4_ocr_ctr_kw']=='1' else '', r['source'][:8], short_bn(r)),
                     r['v4_ocr_ctr_texts'][:42]) for r in ctr[54:120]],
                   cols=6, mode='clahe', title='S01b OCR Center Hits (CLAHE view, 55..)')

    # S02: ALL bottom/top OCR + color stamp hits (with zoomed corner strips!)
    bt = sorted([r for r in nf if int(r['v4_ocr_bot_cnt'] or 0) > 0 or int(r['stamp_score'] or 0) >= 4],
                key=lambda x: (-int(x['v4_ocr_bot_kw'] or 0), -int(x['v4_ocr_bot_cnt'] or 0), -int(x['stamp_score'] or 0)))
    make_sheet('S02_ocr_bot_stamp_1.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:7], short_bn(r)),
                 ('st=%s ' % r['stamp_score'] if int(r['stamp_score'] or 0)>=4 else '') + r['v4_ocr_bot_texts'][:38]) for r in bt[:48]],
               cols=6, th=155, mode='bot_zoom', title='S02a OCR Bottom + Color Stamp Hits (with bottom corners zoomed)')
    if len(bt) > 48:
        make_sheet('S02b_ocr_bot_stamp_2.jpg',
                   [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:7], short_bn(r)),
                     r['v4_ocr_bot_texts'][:42]) for r in bt[48:96]],
                   cols=6, th=155, mode='bot_zoom', title='S02b OCR Bottom Hits (49..96)')

    # S03/S04: Chosen top watermark risk (CLAHE view!)
    ch = [r for r in nf if r['final_top'] == 'chosen']
    ch_wm = sorted(ch, key=lambda x: -x['_wm_combo'])
    make_sheet('S03_chosen_top_wm_1_48.jpg',
               [(r, '#%d %s/%s' % (i+1, r['source'][:8], short_bn(r)),
                 'v2=%.2f c=%+.3f cl=%+.3f' % (r['_v2_p_center_watermark'], r['_m_c_stock_wm'], r['_m_cl_stock_wm'])) for i, r in enumerate(ch_wm[:48])],
               cols=6, mode='clahe', title='S03 CHOSEN top 1-48 stock watermark risk (CLAHE)')
    make_sheet('S04_chosen_top_wm_49_96.jpg',
               [(r, '#%d %s/%s' % (i+49, r['source'][:8], short_bn(r)),
                 'v2=%.2f c=%+.3f cl=%+.3f' % (r['_v2_p_center_watermark'], r['_m_c_stock_wm'], r['_m_cl_stock_wm'])) for i, r in enumerate(ch_wm[48:96])],
               cols=6, mode='clahe', title='S04 CHOSEN top 49-96 stock watermark risk (CLAHE)')

    # S05/S06: Clean (non-d_suspect) top watermark risk (CLAHE view!)
    cl_nd = [r for r in nf if r['final_top'] == 'clean' and r['orig_v3_bucket'] != '03_manual_review/d_suspect_watermark_or_cast']
    cl_wm = sorted(cl_nd, key=lambda x: -x['_wm_combo'])
    make_sheet('S05_clean_top_wm_1_48.jpg',
               [(r, '#%d %s/%s' % (i+1, r['source'][:8], short_bn(r)),
                 'v2=%.2f c=%+.3f cl=%+.3f' % (r['_v2_p_center_watermark'], r['_m_c_stock_wm'], r['_m_cl_stock_wm'])) for i, r in enumerate(cl_wm[:48])],
               cols=6, mode='clahe', title='S05 CLEAN (non-d) top 1-48 stock watermark risk (CLAHE)')
    make_sheet('S06_clean_top_wm_49_96.jpg',
               [(r, '#%d %s/%s' % (i+49, r['source'][:8], short_bn(r)),
                 'v2=%.2f c=%+.3f cl=%+.3f' % (r['_v2_p_center_watermark'], r['_m_c_stock_wm'], r['_m_cl_stock_wm'])) for i, r in enumerate(cl_wm[48:96])],
               cols=6, mode='clahe', title='S06 CLEAN (non-d) top 49-96 stock watermark risk (CLAHE)')

    # S07/S08: Top bottom-corner watermark score (chosen & clean) with zoomed corners!
    ch_bot = sorted(ch, key=lambda x: -x['_m_bot_wm'])
    make_sheet('S07_chosen_top_botcorner.jpg',
               [(r, '#%d %s/%s' % (i+1, r['source'][:7], short_bn(r)),
                 'bot=%+.3f csig=%+.3f cr=%s' % (r['_m_bot_wm'], r['_m_cl_corner_sig'], r['v3_cropped'])) for i, r in enumerate(ch_bot[:42])],
               cols=6, th=150, mode='bot_zoom', title='S07 CHOSEN top 42 bottom-corner SigLIP wm')
    cl_bot = sorted(cl_nd, key=lambda x: -x['_m_bot_wm'])
    make_sheet('S08_clean_top_botcorner.jpg',
               [(r, '#%d %s/%s' % (i+1, r['source'][:7], short_bn(r)),
                 'bot=%+.3f csig=%+.3f cr=%s' % (r['_m_bot_wm'], r['_m_cl_corner_sig'], r['v3_cropped'])) for i, r in enumerate(cl_bot[:48])],
               cols=6, th=150, mode='bot_zoom', title='S08 CLEAN (non-d) top 48 bottom-corner SigLIP wm')

    # S09: Top top-corner watermark + all top OCR
    top_all = sorted(nf, key=lambda x: (-int(x['v4_ocr_top_cnt'] or 0), -x['_m_top_wm']))
    make_sheet('S09_top_topcorner.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:7], short_bn(r)),
                 'top=%+.3f %s' % (r['_m_top_wm'], r['v4_ocr_top_texts'][:24])) for r in top_all[:36]],
               cols=6, th=150, mode='top_zoom', title='S09 Top 36 top-corner OCR + SigLIP wm')

    # S10: ALL small_shipinsseg (sorted by g_p01 desc — catches re-indexed fake fog-DSC/IMG/VL!)
    ss = sorted([r for r in rows if r['source'] == 'small_shipinsseg'], key=lambda x: -x['_g_p01'])
    make_sheet('S10a_small_shipinsseg_1_66.jpg',
               [(r, '[%s] %s' % (r['final_top'][0].upper(), short_bn(r)),
                 'p01=%.0f min=%.0f sat=%.3f ov=%+.2f' % (r['_g_p01'], r['_min_all'], r['_sat254_all'], r['_m_c_overexp_veil'])) for r in ss[:66]],
               cols=6, title='S10a ALL small_shipinsseg #1-66 sorted by g_p01 desc')
    make_sheet('S10b_small_shipinsseg_67_128.jpg',
               [(r, '[%s] %s' % (r['final_top'][0].upper(), short_bn(r)),
                 'p01=%.0f min=%.0f sat=%.3f ov=%+.2f' % (r['_g_p01'], r['_min_all'], r['_sat254_all'], r['_m_c_overexp_veil'])) for r in ss[66:]],
               cols=6, title='S10b ALL small_shipinsseg #67-128 sorted by g_p01 desc')

    # S11: ALL marine_obj_insseg (50) — CLAHE view to see EVERY hollow dreamstime!
    mo = sorted([r for r in nf if r['source'] == 'marine_obj_insseg'], key=lambda x: -x['_m_cl_stock_wm'])
    make_sheet('S11_marine_obj_all50_clahe.jpg',
               [(r, '[%s] %s' % (r['final_top'][0].upper(), short_bn(r)),
                 'cl=%+.3f v2=%.2f %s' % (r['_m_cl_stock_wm'], r['_v2_p_center_watermark'], r['v4_ocr_ctr_texts'][:16])) for r in mo],
               cols=5, tw=300, th=200, mode='clahe', title='S11 ALL 50 marine_obj_insseg (CLAHE)')

    # S12: ALL marishipinsseg (65)
    ms = sorted([r for r in nf if r['source'] == 'marishipinsseg'], key=lambda x: (x['_rgb_diff_p95'], -x['_g_p01']))
    make_sheet('S12_marishipinsseg_all65.jpg',
               [(r, '[%s] %s' % (r['final_top'][0].upper(), short_bn(r)),
                 'df=%.0f p01=%.0f fd=%.2f cl=%+.2f' % (r['_rgb_diff_p95'], r['_g_p01'], r['_fade_384'], r['_m_cl_stock_wm'])) for r in ms],
               cols=6, title='S12 ALL 65 marishipinsseg (sorted by rgb_diff_p95 asc)')

    # S13: ALL tiny sources + 18 surviving <num> foggy_shipinsseg
    tiny_srcs = {'ots_sea_clean', 'ots_sea_real', 'owh_accv2020_natural_test', 'mcships_lite', 'modd2_keyframes', 'seaships7000'}
    ts_rows = sorted([r for r in nf if r['source'] in tiny_srcs], key=lambda x: (x['source'], x['final_top']))
    make_sheet('S13a_tiny_sources_all37.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:9], short_bn(r)),
                 'p01=%.0f fd=%.2f cl=%+.2f' % (r['_g_p01'], r['_fade_384'], r['_m_cl_stock_wm'])) for r in ts_rows],
               cols=6, title='S13a ALL tiny sources (OTS, natural_test, mcships, modd2, seaships)')
    fg_real = sorted([r for r in nf if r['source'] == 'foggy_shipinsseg_realfog'], key=lambda x: (x['final_top'], x['final_dst_rel']))
    make_sheet('S13b_foggy_real50.jpg',
               [(r, '[%s] %s' % (r['final_top'][0].upper(), short_bn(r)),
                 'p01=%.0f sat=%.2f sm=%+.2f cl=%+.2f' % (r['_g_p01'], r['_sat254_all'], r['_m_c_smoke_nonfog'], r['_m_cl_stock_wm'])) for r in fg_real],
               cols=6, title='S13b ALL 50 surviving real foggy_shipinsseg (<num> + fog-<num>)')

    # S14: Non-foggy/non-small_shipinsseg high black-level floor + overexp/blue sky!
    hf = [r for r in nf if r['source'] not in ('foggy_shipinsseg_realfog', 'small_shipinsseg')
          and ((r['_g_p01'] >= 105 and (r['_sat254_all'] >= 0.03 or r['_blue_sky_frac'] >= 0.05))
               or (r['_min_all'] >= 95 and r['_g_p01'] >= 115))]
    hf.sort(key=lambda x: -(x['_g_p01'] + 180.0 * x['_sat254_all'] + 90.0 * x['_blue_sky_frac']))
    make_sheet('S14a_highfloor_other_1.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:8], short_bn(r)),
                 'p01=%.0f mn=%.0f sat=%.2f bs=%.2f' % (r['_g_p01'], r['_min_all'], r['_sat254_all'], r['_blue_sky_frac'])) for r in hf[:54]],
               cols=6, title='S14a Other sources high black-floor (1-54 of %d)' % len(hf))
    if len(hf) > 54:
        make_sheet('S14b_highfloor_other_2.jpg',
                   [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:8], short_bn(r)),
                     'p01=%.0f mn=%.0f sat=%.2f bs=%.2f' % (r['_g_p01'], r['_min_all'], r['_sat254_all'], r['_blue_sky_frac'])) for r in hf[54:114]],
                   cols=6, title='S14b Other sources high black-floor (55-114 of %d)' % len(hf))

    # S15: Top overexp_veil (non-fake)
    ov = sorted(nf, key=lambda x: -x['_m_c_overexp_veil'])
    make_sheet('S15_top_overexp_veil.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:8], short_bn(r)),
                 'ov=%+.3f p01=%.0f sat=%.2f bs=%.2f' % (r['_m_c_overexp_veil'], r['_g_p01'], r['_sat254_all'], r['_blue_sky_frac'])) for r in ov[:48]],
               cols=6, title='S15 Top 48 overexposed white-veil (SigLIP, non-fake-prefix)')

    # S16: Top synth_fog (non-fake)
    sf = sorted(nf, key=lambda x: -x['_m_c_synth_fog'])
    make_sheet('S16_top_synth_fog.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:8], short_bn(r)),
                 'sf=%+.3f p01=%.0f fd=%.2f' % (r['_m_c_synth_fog'], r['_g_p01'], r['_fade_384'])) for r in sf[:48]],
               cols=6, title='S16 Top 48 synthetic-fog (SigLIP, non-fake-prefix)')

    # S17: Top smoke_nonfog
    sm = sorted(nf, key=lambda x: -x['_m_c_smoke_nonfog'])
    make_sheet('S17_top_smoke_nonfog.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:8], short_bn(r)),
                 'smoke=%+.3f fd=%.2f' % (r['_m_c_smoke_nonfog'], r['_fade_384'])) for r in sm[:42]],
               cols=6, title='S17 Top 42 smoke-screen / non-fog plume')

    # S18: Top art_cgi
    ac = sorted(nf, key=lambda x: -x['_m_c_art_cgi'])
    make_sheet('S18_top_art_cgi.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:8], short_bn(r)),
                 'art=%+.3f p016=%s' % (r['_m_c_art_cgi'], r['p_art_016d'][:5])) for r in ac[:42]],
               cols=6, title='S18 Top 42 painting / CGI / collage')

    # S19: Top no_water_land
    nw = sorted(nf, key=lambda x: -x['_m_c_no_water_land'])
    make_sheet('S19_top_no_water_land.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:8], short_bn(r)),
                 'nw=%+.3f pwat=%.2f' % (r['_m_c_no_water_land'], r['_p_water_vs_land'])) for r in nw[:48]],
               cols=6, title='S19 Top 48 no-water / pure land')

    # S20: Top clear_nofog
    cn = sorted(nf, key=lambda x: -x['_m_c_clear_nofog'])
    make_sheet('S20_top_clear_nofog.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:8], short_bn(r)),
                 'clr=%+.3f fd=%.2f bs=%.2f' % (r['_m_c_clear_nofog'], r['_fade_384'], r['_blue_sky_frac'])) for r in cn[:48]],
               cols=6, title='S20 Top 48 clear sunny no-fog')

    # S21: Top rain_lens (excluding c_suspect)
    rn_pool = [r for r in nf if r['orig_v3_bucket'] != '03_manual_review/c_suspect_rain_lens_or_blur']
    rn = sorted(rn_pool, key=lambda x: -x['_m_c_rain_lens'])
    make_sheet('S21_top_rain_lens_non_c.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:8], short_bn(r)),
                 'rn=%+.3f v2r=%s' % (r['_m_c_rain_lens'], r['v2_p_lens_dirty_rain'][:4])) for r in rn[:42]],
               cols=6, title='S21 Top 42 rain/lens droplet (excl c_suspect)')

    # S22: Top color cast + residual non-fake borders
    cst = sorted(nf, key=lambda x: -x['_rgb_cast_max'])[:24]
    bws = sorted(nf, key=lambda x: x['_rgb_diff_p95'])[:18]
    make_sheet('S22_bw_and_cast.jpg',
               [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:7], short_bn(r)),
                 'BW diff=%.1f cast=%.1f' % (r['_rgb_diff_p95'], r['_rgb_cast_max'])) for r in bws]
               + [(r, '[%s] %s/%s' % (r['final_top'][0].upper(), r['source'][:7], short_bn(r)),
                   'CAST=%.1f bs=%.2f' % (r['_rgb_cast_max'], r['_blue_sky_frac'])) for r in cst],
               cols=6, title='S22 Lowest RGB-diff (1-18) + Highest color cast (19-42)')

    # S23: d_suspect_watermark_or_cast sample (top 36 by wm_combo) + S24: c_suspect sample
    ds = sorted([r for r in nf if r['orig_v3_bucket'] == '03_manual_review/d_suspect_watermark_or_cast'],
                key=lambda x: -x['_wm_combo'])
    make_sheet('S23_d_suspect_sample.jpg',
               [(r, '%s/%s' % (r['source'][:8], short_bn(r)),
                 'v2=%.2f cl=%+.2f cast=%.0f' % (r['_v2_p_center_watermark'], r['_m_cl_stock_wm'], r['_rgb_cast_max'])) for r in ds[:36]],
               cols=6, mode='clahe', title='S23 d_suspect_watermark_or_cast top 36 of %d (CLAHE)' % len(ds))

    print('[sheets] Done in %.1fs -> %s' % (time.time() - t0, OUT_DIR), flush=True)


if __name__ == '__main__':
    main()
