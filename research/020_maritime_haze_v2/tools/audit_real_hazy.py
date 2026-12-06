#!/usr/bin/env python3
"""Audit, lossless border-crop, 1440px edge OCR, SigLIP similarity/leakage check,
and multimodal contact sheets (R01-R05) for MaritimeSourcePool_V2/real_hazy."""
import csv
import glob
import json
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = '/home/xieyuhang/Learn/BasicSR'
POOL_V2 = os.path.join(ROOT, 'datasets/MaritimeSourcePool_V2')
OUT = os.path.join(ROOT, 'research/020_maritime_haze_v2/real_hazy_audit')
STAGE = os.path.join(OUT, 'staging_crops')
SHEETS = os.path.join(OUT, 'sheets')
os.makedirs(STAGE, exist_ok=True)
os.makedirs(SHEETS, exist_ok=True)

WM_KW_RE = re.compile(
    r'(dreamstime|shutterstock|getty|alamy|istock|123rf|depositphotos|vecteezy|adobe\s*stock|'
    r'nipic|昵图|vcg|视觉中国|全景|quanjing|红动|hongdong|千图|摄图|包图|图虫|图行天下|photophoto|'
    r'watermark|copyright|©|\(c\)|photo|foto|shipspotting|marinetraffic|www\.|http|\.com|\.net|\.org|\.cn|'
    r'ptz|ip\s*camera|ipc|cam\d|球机|可见光|红外|俯仰|左摆|右摆|左弦|右弦|船舶\d|星期[一二三四五六日天]|'
    r'20\d{2}[-/.年]\d{1,2}[-/.月]\d{1,2}|\d{1,2}:\d{2}(:\d{2})?|\d+\.\d+°|no\.\d{5,})',
    re.IGNORECASE,
)
CJK_RE = re.compile(r'[\u4e00-\u9fff]')
REPEAT_RE = re.compile(r'(.)\1{3,}')


def fval(r, k, d=0.0):
    v = r.get(k, '')
    if v in ('', None, 'nan', 'NaN', 'None'):
        return d
    try:
        return float(v)
    except Exception:
        return d


def safe_stem(src, rel):
    stem, _ = os.path.splitext(rel.replace('/', '__'))
    return f'{src}__{stem}'


_OCR = None


def _init_ocr():
    global _OCR
    cv2.setNumThreads(1)
    os.environ['OMP_NUM_THREADS'] = '1'
    from rapidocr_onnxruntime import RapidOCR
    _OCR = RapidOCR(use_det=True, use_cls=False, use_rec=True,
                    intra_op_num_threads=1, inter_op_num_threads=1,
                    det_limit_side_len=1440, det_limit_type='max',
                    det_thresh=0.25, det_box_thresh=0.42)


def _scan(strip, name, y_off, fw, fh):
    sh, sw = strip.shape[:2]
    if sh < 16 or sw < 32:
        return []
    sc = min(2.0, 96.0 / sh) if sh < 80 else 1.0
    inp = cv2.resize(strip, (int(sw * sc), int(sh * sc)), interpolation=cv2.INTER_CUBIC) if sc > 1 else strip
    res, _ = _OCR(inp)
    hits = []
    for item in (res or []):
        pts, txt, score = item[0], str(item[1]).strip(), float(item[2])
        if score < 0.56 or len(txt) < 2:
            continue
        is_kw = bool(WM_KW_RE.search(txt))
        is_cjk = bool(CJK_RE.search(txt))
        if not is_kw and not is_cjk and len(txt) <= 2 and score < 0.88:
            continue
        if not is_kw and REPEAT_RE.search(txt):
            continue
        xs = [p[0] / sc for p in pts]
        ys = [p[1] / sc + y_off for p in pts]
        hits.append({
            'strip': name, 'text': txt, 'score': round(score, 3), 'is_kw': int(is_kw),
            'box': [round(max(0, min(xs)) / fw, 4), round(max(0, min(ys)) / fh, 4),
                    round(min(fw, max(xs)) / fw, 4), round(min(fh, max(ys)) / fh, 4)],
        })
    return hits


def compute_crop(r, bcp_row):
    w, h = int(fval(r, 'width')), int(fval(r, 'height'))
    ct = cb = cl = cr = 0.0
    pad = 0.010
    if bcp_row is not None:
        # Use border boxes if present, else bcp coords
        bjson = r.get('ocr_border_boxes_json', '') or ''
        boxes = json.loads(bjson) if bjson and bjson not in ('[]', 'nan') else []
        for b in boxes:
            xy = b.get('box', b.get('xyxy', b)) if isinstance(b, dict) else b[:4]
            side = b.get('side', '') if isinstance(b, dict) else ''
            bx1, by1, bx2, by2 = xy
            if bx2 > 1.5 or by2 > 1.5:
                bx1, bx2, by1, by2 = bx1 / w, bx2 / w, by1 / h, by2 / h
            if not side:
                side = 'top' if by2 <= 0.16 else ('bot' if by1 >= 0.84 else ('left' if bx2 <= 0.12 else 'right'))
            if side == 'top':
                ct = max(ct, by2 + pad)
            elif side == 'bot':
                cb = max(cb, (1.0 - by1) + pad)
            elif side == 'left':
                cl = max(cl, bx2 + pad)
            elif side == 'right':
                cr = max(cr, (1.0 - bx1) + pad)
        if ct + cb + cl + cr == 0.0:
            x1, y1, x2, y2 = int(bcp_row['x1']), int(bcp_row['y1']), int(bcp_row['x2']), int(bcp_row['y2'])
            cl, ct, cr, cb = x1 / w, y1 / h, (w - x2) / w, (h - y2) / h
    # Solid bars
    for col, nm in [('top_bar_frac', 't'), ('bot_bar_frac', 'b'), ('left_bar_frac', 'l'), ('right_bar_frac', 'r')]:
        v = fval(r, col)
        if v > 0.002:
            if nm == 't': ct = max(ct, v + 0.005)
            elif nm == 'b': cb = max(cb, v + 0.005)
            elif nm == 'l': cl = max(cl, v + 0.005)
            elif nm == 'r': cr = max(cr, v + 0.005)
    do_crop = (ct + cb + cl + cr) > 0.0
    x1, y1 = int(round(w * cl)), int(round(h * ct))
    x2, y2 = int(round(w * (1.0 - cr))), int(round(h * (1.0 - cb)))
    return do_crop, (ct, cb, cl, cr), (x1, y1, x2, y2)


def _worker(task):
    idx, r, do_crop, xyxy = task
    im = cv2.imread(r['abs_path'], cv2.IMREAD_COLOR)
    if im is None:
        return idx, {'ok': 0}
    oh, ow = im.shape[:2]
    if do_crop:
        x1, y1, x2, y2 = xyxy
        work = im[max(0, y1):min(oh, y2), max(0, x1):min(ow, x2)]
        dst_dir = os.path.join(STAGE, r['source'])
        os.makedirs(dst_dir, exist_ok=True)
        wp = os.path.join(dst_dir, f"{safe_stem(r['source'], r['rel_path'])}.png")
        cv2.imwrite(wp, work, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    else:
        work = im
        wp = r['abs_path']
    ch, cw = work.shape[:2]
    th = max(32, int(round(ch * 0.13)))
    by = max(0, ch - th)
    hits = _scan(work[:th, :], 'top', 0, cw, ch) + _scan(work[by:, :], 'bot', by, cw, ch)
    return idx, {
        'ok': 1, 'cropped': int(do_crop), 'work_path': wp,
        'work_w': cw, 'work_h': ch, 'work_min_side': min(cw, ch),
        'hr_ocr_count': len(hits), 'hr_ocr_kw': sum(h['is_kw'] for h in hits),
        'hr_ocr_texts': ' | '.join(f"{h['strip']}:{h['text']}({h['score']})" for h in hits[:8]),
        'hr_ocr_json': json.dumps(hits, ensure_ascii=False),
    }


def load_font(sz=12):
    for fp in ['/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def read_tile(path, tw, th, boxes=None, clahe=False):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return Image.new('RGB', (tw, th), (40, 40, 40))
    if clahe:
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        im = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    if boxes:
        for b, col in boxes:
            x1, y1, x2, y2 = b
            if x2 <= 1.5 and y2 <= 1.5:
                x1, y1, x2, y2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
            cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, max(3, max(h, w) // 260))
    sc = min(tw / w, th / h)
    rs = cv2.resize(im, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    cv = Image.new('RGB', (tw, th), (242, 242, 242))
    cv.paste(Image.fromarray(rs), ((tw - rs.shape[1]) // 2, (th - rs.shape[0]) // 2))
    return cv


def make_grid(title, items, out_p, cols=5, tw=380, th=240, clahe=False):
    if not items:
        return
    FT, FS, FX = load_font(20), load_font(12), load_font(10)
    rn = math.ceil(len(items) / cols)
    pad, hdr, cap = 7, 40, 40
    c = Image.new('RGB', (cols * (tw + pad) + pad, hdr + rn * (th + cap + pad) + pad), (255, 255, 255))
    d = ImageDraw.Draw(c)
    d.text((10, 8), f'{title} (n={len(items)})', fill=(15, 15, 15), font=FT)
    for i, (p, l1, l2, bx) in enumerate(items):
        r, cl = divmod(i, cols)
        x, y = pad + cl * (tw + pad), hdr + r * (th + cap + pad)
        c.paste(read_tile(p, tw, th, bx, clahe=clahe), (x, y))
        d.rectangle([x, y, x + tw - 1, y + th - 1], outline=(185, 185, 185))
        d.text((x + 2, y + th + 2), l1[:58], fill=(10, 10, 10), font=FS)
        d.text((x + 2, y + th + 19), l2[:64], fill=(60, 60, 105), font=FX)
    c.save(out_p, quality=87, optimize=True)
    print(f'  saved {os.path.basename(out_p)} ({len(items)} tiles)', flush=True)


def make_pairs(title, pairs, out_p, cols=3, iw=280, ih=180):
    if not pairs:
        return
    FT, FS = load_font(20), load_font(11)
    rn = math.ceil(len(pairs) / cols)
    pw, pad, hdr, cap = iw * 2 + 4, 8, 40, 30
    c = Image.new('RGB', (cols * (pw + pad) + pad, hdr + rn * (ih + cap + pad) + pad), (255, 255, 255))
    d = ImageDraw.Draw(c)
    d.text((10, 8), f'{title} (n={len(pairs)} pairs)', fill=(15, 15, 15), font=FT)
    for i, (pa, pb, ba, l1) in enumerate(pairs):
        r, cl = divmod(i, cols)
        x, y = pad + cl * (pw + pad), hdr + r * (ih + cap + pad)
        c.paste(read_tile(pa, iw, ih, ba), (x, y))
        c.paste(read_tile(pb, iw, ih), (x + iw + 4, y))
        d.rectangle([x, y, x + pw - 1, y + ih - 1], outline=(130, 130, 165))
        d.text((x + 2, y + ih + 6), l1[:84], fill=(15, 15, 15), font=FS)
    c.save(out_p, quality=86, optimize=True)
    print(f'  saved {os.path.basename(out_p)} ({len(pairs)} pairs)', flush=True)


def main():
    t0 = time.time()
    with open(f'{POOL_V2}/manifests/all_images_audit_v2.csv', 'r', encoding='utf-8') as f:
        all_rows = list(csv.DictReader(f))
    with open(f'{POOL_V2}/manifests/border_crop_plan.csv', 'r', encoding='utf-8') as f:
        bcp_map = {r['abs_path']: r for r in csv.DictReader(f)}

    ver = [r for r in all_rows if r['v2_final_bucket'] in ('real_hazy/verified_clean', 'real_hazy/verified_border_crop')]
    print(f'[REAL] Verified real_hazy: {len(ver)}', flush=True)

    # 1. Crop + 1440px OCR (CPU 10 workers so DAv2 GPU shards stay uncontended)
    tasks, crop_info = [], {}
    for i, r in enumerate(ver):
        do_c, fr, xy = compute_crop(r, bcp_map.get(r['abs_path']))
        if do_c:
            crop_info[i] = (fr, xy)
        tasks.append((i, r, do_c, xy))
    print(f'[REAL] Will crop {len(crop_info)} / {len(ver)} images and run 1440px edge OCR...', flush=True)
    results = [None] * len(ver)
    with ProcessPoolExecutor(max_workers=10, initializer=_init_ocr) as pool:
        for i, res in pool.map(_worker, tasks, chunksize=4):
            results[i] = res

    # 2. Exact CPU SigLIP-384 similarity (499x499 is tiny!)
    key_to_emb = {}
    for scsv in sorted(glob.glob(f'{POOL_V2}/manifests/siglip_shards/siglip_s*.csv')):
        embs = np.load(scsv.replace('.csv', '_emb.npy'))
        with open(scsv, 'r', encoding='utf-8') as f:
            for r, e in zip(csv.DictReader(f), embs):
                key_to_emb[(r['source'], r['rel_path'])] = e
    all_e = np.stack(list(key_to_emb.values()), axis=0).astype(np.float32)
    mu = all_e.mean(axis=0, keepdims=True)
    del all_e

    ve = np.stack([key_to_emb[(r['source'], r['rel_path'])].astype(np.float32) for r in ver], axis=0)
    ve -= mu
    ve /= np.clip(np.linalg.norm(ve, axis=1, keepdims=True), 1e-8, None)
    sim = ve @ ve.T
    np.fill_diagonal(sim, -1.0)
    iu, ju = np.where(np.triu(sim, k=1) >= 0.80)
    psame, pcross = [], []
    for a, b in zip(iu.tolist(), ju.tolist()):
        v = float(sim[a, b])
        if ver[a]['source'] == ver[b]['source']:
            if v >= 0.88:
                psame.append((v, a, b))
        else:
            pcross.append((v, a, b))
    psame.sort(reverse=True)
    pcross.sort(reverse=True)
    print(f'[REAL-SIM] same>=0.88: {len(psame)} (max={psame[0][0] if psame else 0:.4f}); cross>=0.80: {len(pcross)} (max={pcross[0][0] if pcross else 0:.4f})', flush=True)
    for v, a, b in pcross[:15]:
        print(f"  CROSS {v:.4f}: #{a} {ver[a]['source']}/{os.path.basename(ver[a]['rel_path'])} <-> #{b} {ver[b]['source']}/{os.path.basename(ver[b]['rel_path'])}")

    # Print OCR hits
    ocr_hits = [(i, ver[i], results[i]) for i in range(len(ver)) if results[i]['hr_ocr_count'] > 0]
    print(f'\n[REAL-OCR] High-res 1440px edge OCR hits: {len(ocr_hits)} (kw={sum(1 for _,_,x in ocr_hits if x["hr_ocr_kw"]>0)})', flush=True)
    for i, r, res in ocr_hits:
        print(f"  [#{i:>3d}] crop={res['cropped']} {r['source']}/{os.path.basename(r['rel_path'])} kw={res['hr_ocr_kw']} -> {res['hr_ocr_texts']}")

    # Check rgb_ch_diff_mean low (near B&W HUD frames)
    low_ch = [(i, ver[i], fval(ver[i], 'rgb_ch_diff_mean')) for i in range(len(ver)) if fval(ver[i], 'rgb_ch_diff_mean') < 4.5]
    print(f'\n[REAL-BW] rgb_ch_diff_mean < 4.5: {len(low_ch)}')
    for i, r, ch in sorted(low_ch, key=lambda x: x[2])[:15]:
        print(f"  [#{i:>3d}] ch={ch:.2f} F={fval(r,'fade_384'):.2f} {r['source']}/{os.path.basename(r['rel_path'])}")

    # Save audit CSV
    out_csv = f'{OUT}/real_verified_audit_499.csv'
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        cols = ['idx', 'source', 'rel_path', 'abs_path', 'v2_final_bucket', 'v2_scene_cluster_id',
                'width', 'height', 'fade_384', 'v2_p_real_fog', 'p_hazy_zs', 'v2_p_center_watermark',
                'v2_p_lens_dirty_rain', 'v2_p_synth_fog_fake', 'musiq', 'rgb_ch_diff_mean',
                'cropped', 'work_path', 'work_w', 'work_h', 'crop_xyxy',
                'hr_ocr_count', 'hr_ocr_kw', 'hr_ocr_texts', 'hr_ocr_json']
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, r in enumerate(ver):
            res = results[i]
            xy = crop_info[i][1] if i in crop_info else None
            w.writerow({
                'idx': i, 'source': r['source'], 'rel_path': r['rel_path'], 'abs_path': r['abs_path'],
                'v2_final_bucket': r['v2_final_bucket'].split('/')[-1],
                'v2_scene_cluster_id': r['v2_scene_cluster_id'],
                'width': r['width'], 'height': r['height'], 'fade_384': r['fade_384'],
                'v2_p_real_fog': r['v2_p_real_fog'], 'p_hazy_zs': r['p_hazy_zs'],
                'v2_p_center_watermark': r['v2_p_center_watermark'],
                'v2_p_lens_dirty_rain': r['v2_p_lens_dirty_rain'],
                'v2_p_synth_fog_fake': r['v2_p_synth_fog_fake'],
                'musiq': r['musiq'], 'rgb_ch_diff_mean': r['rgb_ch_diff_mean'],
                'cropped': res['cropped'], 'work_path': res['work_path'],
                'work_w': res['work_w'], 'work_h': res['work_h'],
                'crop_xyxy': f'{xy[0]},{xy[1]},{xy[2]},{xy[3]}' if xy else '',
                'hr_ocr_count': res['hr_ocr_count'], 'hr_ocr_kw': res['hr_ocr_kw'],
                'hr_ocr_texts': res['hr_ocr_texts'], 'hr_ocr_json': res['hr_ocr_json'],
            })

    with open(f'{OUT}/real_sim_pairs.json', 'w') as f:
        json.dump({'same': psame[:300], 'cross': pcross[:100]}, f)

    # Build sheets R01-R05
    def _bx(res):
        out = []
        for h in json.loads(res['hr_ocr_json']):
            out.append((h['box'], (255, 20, 20) if h['is_kw'] else (255, 140, 0)))
        return out

    make_grid('R01: ALL real_hazy verified high-res 1440px edge OCR hits',
              [(res['work_path'], f"#{i} c={res['cropped']} [{r['source'][:12]}] {os.path.basename(r['rel_path'])[:20]}",
                f"kw={res['hr_ocr_kw']} {res['hr_ocr_texts']}", _bx(res)) for i, r, res in ocr_hits],
              f'{SHEETS}/R01_real_hr_ocr_hits.jpg', cols=4, tw=440, th=280)

    # R02: Representative non-wutdet + wutdet crops before->after
    non_wut = [i for i in crop_info if ver[i]['source'] != 'wutdet_partA'][:14]
    wut_c = [i for i in crop_info if ver[i]['source'] == 'wutdet_partA'][::40][:4]
    r02 = [(ver[i]['abs_path'], results[i]['work_path'], [(crop_info[i][1], (0, 220, 0))],
            f"#{i} {ver[i]['source'][:14]}/{os.path.basename(ver[i]['rel_path'])[:20]} ({results[i]['work_w']}x{results[i]['work_h']})")
           for i in non_wut + wut_c]
    make_pairs('R02: real_hazy Border Crop BEFORE -> AFTER', r02, f'{SHEETS}/R02_real_crop_before_after.jpg', cols=3)

    # R03: CLAHE check of ALL web sources (marine_obj 4, mariship 2, small_ship 20) + top-14 foggy_shipinsseg by pwm
    web_i = [i for i, r in enumerate(ver) if r['source'] in ('marine_obj_insseg', 'marishipinsseg', 'small_shipinsseg')]
    fog_i = sorted([i for i, r in enumerate(ver) if r['source'] == 'foggy_shipinsseg_realfog'],
                   key=lambda i: -fval(ver[i], 'v2_p_center_watermark'))[:14]
    make_grid('R03: CLAHE web real_hazy (all 26) + top-14 foggy_shipinsseg by pwm',
              [(results[i]['work_path'], f"#{i} pwm={fval(ver[i],'v2_p_center_watermark'):.2f} [{ver[i]['source'][:11]}]",
                f"F={fval(ver[i],'fade_384'):.2f} ch={fval(ver[i],'rgb_ch_diff_mean'):.1f} {os.path.basename(ver[i]['rel_path'])[:22]}", None)
               for i in web_i + fog_i],
              f'{SHEETS}/R03_real_web_and_foggy_clahe.jpg', cols=5, clahe=True)

    # R04: ALL cross-source + top same-source similarity pairs
    r04 = [(results[a]['work_path'], results[b]['work_path'], None,
            f"[X] {v:.4f} #{a} {ver[a]['source'][:10]}/{os.path.basename(ver[a]['rel_path'])[:14]} <-> #{b} {ver[b]['source'][:10]}/{os.path.basename(ver[b]['rel_path'])[:14]}")
           for v, a, b in pcross[:12]]
    r04 += [(results[a]['work_path'], results[b]['work_path'], None,
             f"[S] {v:.4f} #{a} {ver[a]['source'][:10]}/{os.path.basename(ver[a]['rel_path'])[:14]} <-> #{b} {os.path.basename(ver[b]['rel_path'])[:14]}")
            for v, a, b in psame[:12]]
    make_pairs('R04: real_hazy Top Cross-src & Same-src SigLIP pairs', r04, f'{SHEETS}/R04_real_sim_pairs.jpg', cols=3)

    # R05: suspect_overcast top high-fog (fade>=2.0 & pfog>=0.58 & phz>=0.40) sample 25 + suspect_lens sample 10
    ov_hi = sorted([r for r in all_rows if r['v2_final_bucket'] == 'real_hazy/manual_review_suspicious/suspect_overcast_or_low_haze'
                    and fval(r, 'fade_384') >= 2.0 and fval(r, 'v2_p_real_fog') >= 0.58 and fval(r, 'p_hazy_zs') >= 0.40],
                   key=lambda x: -fval(x, 'v2_p_real_fog'))
    ln_hi = sorted([r for r in all_rows if r['v2_final_bucket'] == 'real_hazy/manual_review_suspicious/suspect_lens_smudge_or_blur'
                    and fval(r, 'fade_384') >= 2.2 and fval(r, 'v2_p_real_fog') >= 0.65 and fval(r, 'v2_p_lens_dirty_rain') < 0.62],
                   key=lambda x: -fval(x, 'v2_p_real_fog'))
    r05 = [(r['abs_path'], f"[OV] F={fval(r,'fade_384'):.2f} fog={fval(r,'v2_p_real_fog'):.2f} [{r['source'][:10]}]",
            f"hz={fval(r,'p_hazy_zs'):.2f} {os.path.basename(r['rel_path'])[:24]}", None)
           for r in ov_hi[::max(1, len(ov_hi) // 25)][:25]]
    r05 += [(r['abs_path'], f"[LN] F={fval(r,'fade_384'):.2f} ln={fval(r,'v2_p_lens_dirty_rain'):.2f} [{r['source'][:10]}]",
             f"fog={fval(r,'v2_p_real_fog'):.2f} {os.path.basename(r['rel_path'])[:24]}", None)
            for r in ln_hi[::max(1, len(ln_hi) // 10)][:10]]
    make_grid('R05: Candidate recovery — suspect_overcast(25) + suspect_lens(10)', r05,
              f'{SHEETS}/R05_real_recovery_candidates.jpg', cols=5)

    print(f'[REAL] DONE in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
