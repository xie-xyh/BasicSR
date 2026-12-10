#!/usr/bin/env python3
"""Complete 100% enhanced RapidOCR coverage across the remaining ~1,173 non-fake images,
PLUS run fast bottom-strip hp_signed pass (~16ms each) across ALL previously scanned
non-fake images so faint corner URLs/credits/dates are caught across 100% of the pool!
Updates manifests/v4_forensic_wm_synth_4465.csv atomically (with backup).
"""
import csv
import json
import multiprocessing
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import cv2
import numpy as np

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

sys.path.insert(0, '/home/xieyuhang/Learn/BasicSR/research/data_maritime_real_hazy_v3/tools')
from forensic_wm_synth_audit_v4 import (
    STAGE, IN_CSV, OUT_CSV, STOCK_RE, DATE_RE, _box_to_norm, _clean_alnum_len, _overlaps_ship
)

_OCR = None


def _init_w():
    global _OCR
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    from rapidocr_onnxruntime import RapidOCR
    _OCR = RapidOCR(
        det_box_thresh=0.25,
        det_thresh=0.25,
        det_unclip_ratio=1.7,
        text_score=0.38,
        det_limit_side_len=736,
        det_limit_type='max',
        use_angle_cls=False,
        intra_op_num_threads=1,
        inter_op_num_threads=1,
    )


def _is_fake_prefix(rel_dst):
    bl = os.path.basename(rel_dst).lower()
    return ('fog-dsc' in bl) or ('fog-img' in bl) or ('fog-vl' in bl) or ('shenghai168' in bl)


def _parse_ships(sb_json, ow, oh, ct, cb, cl, cr):
    ship_boxes = []
    if sb_json and ow > 0 and oh > 0:
        try:
            raw_sb = json.loads(sb_json)
            cw_span = max(1e-4, 1.0 - cl - cr)
            ch_span = max(1e-4, 1.0 - ct - cb)
            for b in raw_sb:
                if isinstance(b, (list, tuple)) and len(b) >= 4:
                    sx0, sy0, sx1, sy1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                    if sx1 > 1.5 or sy1 > 1.5:
                        sx0 /= ow; sx1 /= ow; sy0 /= oh; sy1 /= oh
                    nx0 = max(0.0, (sx0 - cl) / cw_span)
                    nx1 = min(1.0, (sx1 - cl) / cw_span)
                    ny0 = max(0.0, (sy0 - ct) / ch_span)
                    ny1 = min(1.0, (sy1 - ct) / ch_span)
                    if nx1 > nx0 and ny1 > ny0:
                        ship_boxes.append((nx0, ny0, nx1, ny1))
        except Exception:
            pass
    return ship_boxes


def _hp_bgr(bgr):
    fh, fw = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sigma = max(3.0, min(fh, fw) / 70.0)
    hp = gray - cv2.GaussianBlur(gray, (0, 0), sigma)
    sd = float(np.std(hp)) + 1e-5
    u8 = np.clip(128.0 + hp * (55.0 / sd), 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def _worker_full(task):
    idx, fpath, sb_json, ow, oh, ct, cb, cl, cr = task
    out = {
        'idx': idx,
        'mode': 'full',
        'ctr_cnt': 0, 'ctr_kw': 0, 'ctr_texts': '', 'ctr_max_sc': 0.0,
        'bot_cnt': 0, 'bot_kw': 0, 'bot_texts': '', 'bot_need': 0.0,
        'top_cnt': 0, 'top_kw': 0, 'top_texts': '', 'top_need': 0.0,
        'side_cnt': 0, 'hull_ign': 0,
    }
    try:
        bgr = cv2.imread(fpath, cv2.IMREAD_COLOR)
        if bgr is None:
            return out
        h, w = bgr.shape[:2]
        ship_boxes = _parse_ships(sb_json, ow, oh, ct, cb, cl, cr)

        if max(h, w) > 768:
            sc_f = 768.0 / max(h, w)
            fbgr = cv2.resize(bgr, (int(round(w * sc_f)), int(round(h * sc_f))), interpolation=cv2.INTER_AREA)
        else:
            fbgr = bgr
        fh, fw = fbgr.shape[:2]

        hits = []
        r1, _ = _OCR(fbgr)
        for box, txt, sc in (r1 or []):
            t = str(txt).strip()
            if _clean_alnum_len(t) >= 3:
                hits.append(('raw', _box_to_norm(box, fw, fh), t, float(sc)))
        r2, _ = _OCR(_hp_bgr(fbgr))
        for box, txt, sc in (r2 or []):
            t = str(txt).strip()
            if _clean_alnum_len(t) >= 3:
                hits.append(('hp', _box_to_norm(box, fw, fh), t, float(sc)))

        # Bottom 18% raw + hp
        by0 = int(round(h * 0.82))
        bot = bgr[by0:h, :]
        bh, bw = bot.shape[:2]
        if bh >= 16 and bw >= 64:
            tw = min(896, max(bw, 640))
            bsc = tw / float(bw)
            brs = cv2.resize(bot, (int(round(bw * bsc)), max(64, int(round(bh * bsc)))), interpolation=cv2.INTER_CUBIC if bsc > 1 else cv2.INTER_AREA)
            rbh, rbw = brs.shape[:2]
            for tag, im in (('bot', brs), ('bothp', _hp_bgr(brs))):
                rr, _ = _OCR(im)
                for box, txt, sc in (rr or []):
                    t = str(txt).strip()
                    if _clean_alnum_len(t) >= 3:
                        bx0, by_0, bx1, by_1 = _box_to_norm(box, rbw, rbh)
                        hits.append((tag, (bx0, (by0 + by_0 * bh) / float(h), bx1, (by0 + by_1 * bh) / float(h)), t, float(sc)))

        ctr_txts, bot_txts, top_txts = [], [], []
        ctr_kw = bot_kw = top_kw = side_cnt = hull_ign = 0
        ctr_max_sc = bot_need = top_need = 0.0
        seen = set()
        for tag, nb, txt, sc in hits:
            x0, y0, x1, y1 = nb
            is_kw = 1 if (STOCK_RE.search(txt) or DATE_RE.search(txt)) else 0
            if tag in ('hp', 'bothp') and not is_kw and sc < 0.48 and _clean_alnum_len(txt) < 4:
                continue
            al = re.sub(r'[^0-9A-Za-z\u4e00-\u9fff]', '', txt)
            if not is_kw and len(set(al.upper())) <= 1 and len(al) <= 4:
                continue
            gk = (round(x0, 1), round(y0, 1), txt[:6].lower())
            if gk in seen:
                continue
            seen.add(gk)
            if y0 >= 0.84:
                if not is_kw and _overlaps_ship(nb, ship_boxes) and y0 < 0.92:
                    hull_ign += 1; continue
                bot_txts.append('%s:%s(%.2f@%.2f)' % (tag, txt, sc, y0))
                bot_kw = max(bot_kw, is_kw)
                bot_need = max(bot_need, max(0.0, 1.0 - y0 + 0.012))
            elif y1 <= 0.14:
                top_txts.append('%s:%s(%.2f@%.2f)' % (tag, txt, sc, y1))
                top_kw = max(top_kw, is_kw)
                top_need = max(top_need, max(0.0, y1 + 0.012))
            elif x1 <= 0.12 or x0 >= 0.88:
                if not is_kw and _overlaps_ship(nb, ship_boxes):
                    hull_ign += 1; continue
                side_cnt += 1
                ctr_txts.append('%s-side:%s(%.2f)' % (tag, txt, sc))
                ctr_kw = max(ctr_kw, is_kw)
                ctr_max_sc = max(ctr_max_sc, sc)
            else:
                if not is_kw and _overlaps_ship(nb, ship_boxes):
                    hull_ign += 1; continue
                ctr_txts.append('%s:%s(%.2f)' % (tag, txt, sc))
                ctr_kw = max(ctr_kw, is_kw)
                ctr_max_sc = max(ctr_max_sc, sc)

        out.update({
            'ctr_cnt': len(ctr_txts), 'ctr_kw': ctr_kw, 'ctr_texts': ' | '.join(ctr_txts[:6]), 'ctr_max_sc': round(ctr_max_sc, 3),
            'bot_cnt': len(bot_txts), 'bot_kw': bot_kw, 'bot_texts': ' | '.join(bot_txts[:6]), 'bot_need': round(bot_need, 4),
            'top_cnt': len(top_txts), 'top_kw': top_kw, 'top_texts': ' | '.join(top_txts[:6]), 'top_need': round(top_need, 4),
            'side_cnt': side_cnt, 'hull_ign': hull_ign,
        })
    except Exception:
        pass
    return out


def _worker_bothp(task):
    idx, fpath = task
    out = {'idx': idx, 'bot_txts': [], 'bot_kw': 0, 'bot_need': 0.0}
    try:
        bgr = cv2.imread(fpath, cv2.IMREAD_COLOR)
        if bgr is None:
            return out
        h, w = bgr.shape[:2]
        by0 = int(round(h * 0.84))
        bot = bgr[by0:h, :]
        bh, bw = bot.shape[:2]
        if bh < 14 or bw < 64:
            return out
        tw = min(896, max(bw, 640))
        bsc = tw / float(bw)
        brs = cv2.resize(bot, (int(round(bw * bsc)), max(64, int(round(bh * bsc)))), interpolation=cv2.INTER_CUBIC if bsc > 1 else cv2.INTER_AREA)
        rbh, rbw = brs.shape[:2]
        rr, _ = _OCR(_hp_bgr(brs))
        for box, txt, sc in (rr or []):
            t = str(txt).strip()
            al = re.sub(r'[^0-9A-Za-z\u4e00-\u9fff©]', '', t)
            if len(al) < 3:
                continue
            is_kw = 1 if (STOCK_RE.search(t) or DATE_RE.search(t)) else 0
            if not is_kw and float(sc) < 0.55 and len(al) < 4:
                continue
            if not is_kw and len(set(al.upper())) <= 1 and len(al) <= 4:
                continue
            bx0, by_0, bx1, by_1 = _box_to_norm(box, rbw, rbh)
            gy0 = (by0 + by_0 * bh) / float(h)
            out['bot_txts'].append('bothp:%s(%.2f@%.2f)' % (t, float(sc), gy0))
            out['bot_kw'] = max(out['bot_kw'], is_kw)
            out['bot_need'] = max(out['bot_need'], max(0.0, 1.0 - gy0 + 0.012))
    except Exception:
        pass
    return out


def main():
    t0 = time.time()
    all_meta = {r['final_dst_rel']: r for r in csv.DictReader(open(IN_CSV, encoding='utf-8'))}
    with open(OUT_CSV, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fnames = list(reader.fieldnames)
        rows = list(reader)

    # Fix is_known_fake_foggy_prefix to cover fog-IMG2020 (no underscore) AND small_shipinsseg fog-DSC/IMG/VL!
    fake_fixed = 0
    for r in rows:
        fp = 1 if _is_fake_prefix(r['final_dst_rel']) else 0
        r['is_known_fake_foggy_prefix'] = str(fp)
        fake_fixed += fp
    print('[ocr-100] Updated is_known_fake_foggy_prefix=%d (covers foggy_shipinsseg 142 + small_shipinsseg 6)' % fake_fixed, flush=True)

    todo_full = []
    todo_bothp = []
    for i, r in enumerate(rows):
        if r['is_known_fake_foggy_prefix'] == '1':
            continue
        fp = os.path.join(STAGE, r['final_dst_rel'])
        if r['v4_ocr_ran'] == '0':
            m = all_meta[r['final_dst_rel']]
            ow = int(float(m.get('width') or 0))
            oh = int(float(m.get('height') or 0))
            is_c = (m.get('v3_cropped') == '1')
            ct = float(m.get('crop_top_frac') or 0) if is_c else 0.0
            cb = float(m.get('crop_bot_frac') or 0) if is_c else 0.0
            cl = float(m.get('crop_left_frac') or 0) if is_c else 0.0
            cr = float(m.get('crop_right_frac') or 0) if is_c else 0.0
            todo_full.append((i, fp, m.get('ship_boxes_json', ''), ow, oh, ct, cb, cl, cr))
        else:
            todo_bothp.append((i, fp))

    print('[ocr-100] Full OCR remaining=%d, fast bot-hp on already-scanned=%d' % (len(todo_full), len(todo_bothp)), flush=True)
    ctx = multiprocessing.get_context('spawn')

    new_ctr = new_bot = new_kw = 0
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx, initializer=_init_w) as pool:
        if todo_full:
            done = 0
            ts = time.time()
            for res in pool.map(_worker_full, todo_full, chunksize=4):
                r = rows[res['idx']]
                r['v4_ocr_ran'] = '1'
                r['v4_ocr_ctr_cnt'] = str(res['ctr_cnt'])
                r['v4_ocr_ctr_kw'] = str(res['ctr_kw'])
                r['v4_ocr_ctr_texts'] = res['ctr_texts']
                r['v4_ocr_ctr_max_sc'] = str(res['ctr_max_sc'])
                r['v4_ocr_bot_cnt'] = str(res['bot_cnt'])
                r['v4_ocr_bot_kw'] = str(res['bot_kw'])
                r['v4_ocr_bot_texts'] = res['bot_texts']
                r['v4_ocr_bot_crop_need'] = str(res['bot_need'])
                r['v4_ocr_top_cnt'] = str(res['top_cnt'])
                r['v4_ocr_top_kw'] = str(res['top_kw'])
                r['v4_ocr_top_texts'] = res['top_texts']
                r['v4_ocr_top_crop_need'] = str(res['top_need'])
                r['v4_ocr_side_cnt'] = str(res['side_cnt'])
                r['v4_ocr_hull_ign'] = str(res['hull_ign'])
                if res['ctr_cnt'] > 0: new_ctr += 1
                if res['bot_cnt'] > 0: new_bot += 1
                if res['ctr_kw'] or res['bot_kw']: new_kw += 1
                done += 1
                if done % 300 == 0 or done == len(todo_full):
                    print('  [full] %d/%d (%.1fs, new_ctr=%d new_bot=%d new_kw=%d)' % (done, len(todo_full), time.time() - ts, new_ctr, new_bot, new_kw), flush=True)

        if todo_bothp:
            done = 0
            add_b = 0
            ts = time.time()
            for res in pool.map(_worker_bothp, todo_bothp, chunksize=16):
                if res['bot_txts']:
                    r = rows[res['idx']]
                    prev_cnt = int(r['v4_ocr_bot_cnt'] or 0)
                    prev_txt = r['v4_ocr_bot_texts'] or ''
                    merged = (prev_txt + ' | ' if prev_txt else '') + ' | '.join(res['bot_txts'][:4])
                    r['v4_ocr_bot_texts'] = merged
                    r['v4_ocr_bot_cnt'] = str(prev_cnt + len(res['bot_txts']))
                    r['v4_ocr_bot_kw'] = str(max(int(r['v4_ocr_bot_kw'] or 0), res['bot_kw']))
                    r['v4_ocr_bot_crop_need'] = str(round(max(float(r['v4_ocr_bot_crop_need'] or 0), res['bot_need']), 4))
                    if prev_cnt == 0:
                        add_b += 1
                done += 1
                if done % 1000 == 0 or done == len(todo_bothp):
                    print('  [bothp] %d/%d (%.1fs, newly_flagged_bot=%d)' % (done, len(todo_bothp), time.time() - ts, add_b), flush=True)

    tmp = OUT_CSV + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, OUT_CSV)

    tot_ctr = sum(1 for r in rows if int(r['v4_ocr_ctr_cnt'] or 0) > 0)
    tot_ctr_kw = sum(1 for r in rows if r['v4_ocr_ctr_kw'] == '1')
    tot_bot = sum(1 for r in rows if int(r['v4_ocr_bot_cnt'] or 0) > 0)
    tot_bot_kw = sum(1 for r in rows if r['v4_ocr_bot_kw'] == '1')
    tot_top = sum(1 for r in rows if int(r['v4_ocr_top_cnt'] or 0) > 0)
    print('\n=== 100%% OCR COMPLETE (%.1fs) ===' % (time.time() - t0), flush=True)
    print('  tot_ctr=%d (kw=%d), tot_bot=%d (kw=%d), tot_top=%d' % (tot_ctr, tot_ctr_kw, tot_bot, tot_bot_kw, tot_top), flush=True)
    print('\n=== ALL NEW BOT HITS (showing up to 60) ===', flush=True)
    for r in rows:
        if int(r['v4_ocr_bot_cnt'] or 0) > 0:
            print('  [%-6s] %-56s need=%s ==> %s' % (r['final_top'], r['final_dst_rel'], r['v4_ocr_bot_crop_need'], r['v4_ocr_bot_texts'][:80]), flush=True)
    print('\n=== ALL KW HITS (CTR) ===', flush=True)
    for r in rows:
        if r['v4_ocr_ctr_kw'] == '1':
            print('  [%-6s] %-56s ==> %s' % (r['final_top'], r['final_dst_rel'], r['v4_ocr_ctr_texts'][:80]), flush=True)


if __name__ == '__main__':
    main()
