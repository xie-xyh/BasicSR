#!/usr/bin/env python3
"""Step 1: Unified lossless border cropping + secondary high-res edge OCR,
post-crop residual OCR, post-crop dark-channel/contrast/bar checks,
and exact global SigLIP-SO400M-384 similarity & leakage audit across all 6,421 clear candidates.
"""
import csv
import glob
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch

ROOT = '/home/xieyuhang/Learn/BasicSR'
POOL_V2 = os.path.join(ROOT, 'datasets/MaritimeSourcePool_V2')
OUT_DIR = os.path.join(ROOT, 'research/data_maritime_haze_v2_clear')
STAGE_CROP = os.path.join(OUT_DIR, 'staging_crops')

TARGET_BUCKETS = {
    'clear_for_synthesis/clean_ready',
    'clear_for_synthesis/border_crop_needed',
    'clear_for_synthesis/manual_review_borderline',
}

STOCK_TILED_RE = re.compile(
    r'(dreamstime|shutterstock|getty|alamy|istock|123rf|depositphotos|vecteezy|adobe\s*stock|watermark)',
    re.IGNORECASE,
)
WM_KW_RE = re.compile(
    r'(dreamstime|shutterstock|getty|alamy|istock|123rf|depositphotos|vecteezy|adobe\s*stock|'
    r'nipic|昵图|vcg|视觉中国|全景|quanjing|红动|hongdong|千图|摄图|包图|图虫|fine\s*art|fineart|'
    r'watermark|stock\s*photo|copyright|©|\(c\)|all\s*rights|photo\s*by|foto\s*by|download\s*from|'
    r'shipspotting|marinetraffic|vesseltracker|flickr|www\.|http|\.com|\.net|\.org|\.cn|\.ru|\.de|\.nl|\.uk|'
    r'ptz|ip\s*camera|ipc|cam\d|球机|可见光|红外|俯仰|左摆|右摆|左弦|右弦|船舶\d|双目|星期[一二三四五六日天]|'
    r'海事|航道|码头|北侧|南侧|东侧|西侧|20\d{2}[-/.年]\d{1,2}[-/.月]\d{1,2}|19\d{2}[-/.]\d{1,2}|'
    r'\d{1,2}:\d{2}(:\d{2})?|\d+\.\d+°|no\.\d{5,})',
    re.IGNORECASE,
)
CJK_RE = re.compile(r'[\u4e00-\u9fff]')
DATE_OR_COPY_RE = re.compile(
    r'(©|\(c\)|20\d{2}[-/.\s]\d{1,2}[-/.\s]\d{1,2}|\d{2}[-/.]\d{2}[-/.]\d{4}|foto|photo)',
    re.IGNORECASE,
)
REPEAT_CHAR_RE = re.compile(r'(.)\1{3,}')

CROP_PAD = 0.010  # generous pad so zero 1-2px text halo survives cropping


def fval(row, k, default=0.0):
    v = row.get(k, '')
    if v in ('', None, 'nan', 'NaN', 'None'):
        return default
    try:
        return float(v)
    except Exception:
        return default


def safe_stem(src, rel):
    base = rel.replace('/', '__')
    stem, ext = os.path.splitext(base)
    return f'{src}__{stem}', ext.lower()


def compute_true_crop(row):
    """Compute clean border crop box (x1, y1, x2, y2) strictly from actual OCR border boxes,
    solid bars, and modd2_keyframes white rectification wedges (ignoring Round-1 bright sky cw)."""
    w = int(fval(row, 'width', 0))
    h = int(fval(row, 'height', 0))
    src = row['source']
    ct = cb = cl = cr = 0.0
    reasons = []

    # 1. OCR border boxes
    bjson = row.get('ocr_border_boxes_json', '') or ''
    boxes = []
    if bjson and bjson not in ('[]', 'nan'):
        try:
            boxes = json.loads(bjson)
        except Exception:
            boxes = []
    for b in boxes:
        if isinstance(b, dict):
            bx1, by1, bx2, by2 = b.get('box', b.get('xyxy', [0, 0, 0, 0]))
            side = b.get('side', '')
        elif isinstance(b, (list, tuple)) and len(b) >= 4:
            bx1, by1, bx2, by2 = b[0], b[1], b[2], b[3]
            side = ''
        else:
            continue
        if bx2 > 1.5 or by2 > 1.5:
            bx1, bx2 = bx1 / max(w, 1), bx2 / max(w, 1)
            by1, by2 = by1 / max(h, 1), by2 / max(h, 1)
        if not side:
            if by2 <= 0.15:
                side = 'top'
            elif by1 >= 0.85:
                side = 'bot'
            elif bx2 <= 0.11:
                side = 'left'
            elif bx1 >= 0.89:
                side = 'right'
        if side == 'top':
            ct = max(ct, by2 + CROP_PAD)
            reasons.append('ocr_top')
        elif side == 'bot':
            cb = max(cb, (1.0 - by1) + CROP_PAD)
            reasons.append('ocr_bot')
        elif side == 'left':
            cl = max(cl, bx2 + CROP_PAD)
            reasons.append('ocr_left')
        elif side == 'right':
            cr = max(cr, (1.0 - bx1) + CROP_PAD)
            reasons.append('ocr_right')

    if int(fval(row, 'ocr_wm_border_count', 0)) > 0 and not reasons:
        ct = max(ct, fval(row, 'crop_top_frac', 0.0))
        cb = max(cb, fval(row, 'crop_bot_frac', 0.0))
        cl = max(cl, fval(row, 'crop_left_frac', 0.0))
        cr = max(cr, fval(row, 'crop_right_frac', 0.0))
        reasons.append('ocr_fallback_frac')

    # 2. Solid bars
    tb = fval(row, 'top_bar_frac', 0.0)
    bb = fval(row, 'bot_bar_frac', 0.0)
    lb = fval(row, 'left_bar_frac', 0.0)
    rb = fval(row, 'right_bar_frac', 0.0)
    if tb > 0.002:
        ct = max(ct, tb + 0.005)
        reasons.append('top_bar')
    if bb > 0.002:
        cb = max(cb, bb + 0.005)
        reasons.append('bot_bar')
    if lb > 0.002:
        cl = max(cl, lb + 0.005)
        reasons.append('left_bar')
    if rb > 0.002:
        cr = max(cr, rb + 0.005)
        reasons.append('right_bar')

    # 3. MODD2 stereo rectification corner white wedges
    cw = fval(row, 'corner_white_frac', 0.0)
    if src == 'modd2_keyframes' and cw > 0.08:
        ct = max(ct, 0.04)
        cb = max(cb, 0.04)
        reasons.append('modd2_cw')

    # 4. Also honor official border_crop_needed if all were 0
    if row['v2_final_bucket'] == 'clear_for_synthesis/border_crop_needed' and (ct + cb + cl + cr) == 0.0:
        ct = fval(row, 'crop_top_frac', 0.0)
        cb = fval(row, 'crop_bot_frac', 0.0)
        cl = fval(row, 'crop_left_frac', 0.0)
        cr = fval(row, 'crop_right_frac', 0.0)
        if ct + cb + cl + cr > 0:
            reasons.append('v2_plan_frac')

    # Guard against over-aggressive fractions
    needs_crop = (ct + cb + cl + cr) > 0.0
    x1 = int(round(w * cl))
    y1 = int(round(h * ct))
    x2 = int(round(w * (1.0 - cr)))
    y2 = int(round(h * (1.0 - cb)))
    return needs_crop, (ct, cb, cl, cr), (x1, y1, x2, y2), sorted(set(reasons))


_OCR_STRIP = None


def _init_ocr():
    global _OCR_STRIP
    cv2.setNumThreads(1)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    from rapidocr_onnxruntime import RapidOCR
    _OCR_STRIP = RapidOCR(
        use_det=True,
        use_cls=False,
        use_rec=True,
        intra_op_num_threads=1,
        inter_op_num_threads=1,
        det_limit_side_len=1440,
        det_limit_type='max',
        det_thresh=0.25,
        det_box_thresh=0.42,
    )


def _dhash64(gray):
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f'{val:016x}'


def _box_ioa(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    a1 = max(1e-8, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    return ((ix2 - ix1) * (iy2 - iy1)) / a1


def _scan_strip(im_strip, strip_name, y_off_px, full_w, full_h, boat_boxes_norm):
    sh, sw = im_strip.shape[:2]
    if sh < 16 or sw < 32:
        return []
    scale = 1.0
    if sh < 80:
        scale = min(2.0, 96.0 / sh)
        im_in = cv2.resize(im_strip, (int(sw * scale), int(sh * scale)), interpolation=cv2.INTER_CUBIC)
    else:
        im_in = im_strip
    res, _ = _OCR_STRIP(im_in)
    if not res:
        return []
    hits = []
    for item in res:
        pts, txt, score = item[0], str(item[1]).strip(), float(item[2])
        if score < 0.58 or len(txt) < 2:
            continue
        xs = [p[0] / scale for p in pts]
        ys = [p[1] / scale + y_off_px for p in pts]
        bx1 = max(0.0, min(xs) / full_w)
        bx2 = min(1.0, max(xs) / full_w)
        by1 = max(0.0, min(ys) / full_h)
        by2 = min(1.0, max(ys) / full_h)
        is_kw = bool(WM_KW_RE.search(txt) or STOCK_TILED_RE.search(txt) or DATE_OR_COPY_RE.search(txt))
        is_tiled = bool(STOCK_TILED_RE.search(txt))
        is_cjk = bool(CJK_RE.search(txt))
        if not is_kw and not is_cjk and len(txt) <= 2 and score < 0.88:
            continue
        if not is_kw and REPEAT_CHAR_RE.search(txt):
            continue
        max_ioa = 0.0
        for bb in boat_boxes_norm:
            max_ioa = max(max_ioa, _box_ioa((bx1, by1, bx2, by2), bb))
        if max_ioa >= 0.50 and not is_kw:
            continue
        hits.append({
            'strip': strip_name,
            'text': txt,
            'score': round(score, 3),
            'box': [round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)],
            'is_kw': int(is_kw),
            'is_tiled': int(is_tiled),
            'is_cjk': int(is_cjk),
            'hull_ioa': round(max_ioa, 3),
        })
    return hits


def _worker_crop_and_ocr(task):
    idx, row, do_crop, crop_xyxy, scan_sides = task
    abs_p = row['abs_path']
    im = cv2.imread(abs_p, cv2.IMREAD_COLOR)
    if im is None:
        return idx, {'ok': 0, 'err': 'imread_fail'}
    oh, ow = im.shape[:2]

    boats_orig = []
    sjson = row.get('ship_boxes_json', '') or ''
    if sjson and sjson not in ('[]', 'nan'):
        try:
            raw_b = json.loads(sjson)
            for b in raw_b:
                if isinstance(b, (list, tuple)) and len(b) >= 4:
                    bx1, by1, bx2, by2 = b[:4]
                    if bx2 > 1.5 or by2 > 1.5:
                        bx1, bx2 = bx1 / ow, bx2 / ow
                        by1, by2 = by1 / oh, by2 / oh
                    boats_orig.append([bx1, by1, bx2, by2])
        except Exception:
            pass

    out_path = abs_p
    if do_crop:
        x1, y1, x2, y2 = crop_xyxy
        x1 = max(0, min(ow - 1, x1))
        y1 = max(0, min(oh - 1, y1))
        x2 = max(x1 + 1, min(ow, x2))
        y2 = max(y1 + 1, min(oh, y2))
        work = im[y1:y2, x1:x2]
        ch, cw = work.shape[:2]
        boats = []
        for bx1, by1, bx2, by2 in boats_orig:
            nx1 = max(0.0, (bx1 * ow - x1) / max(cw, 1))
            ny1 = max(0.0, (by1 * oh - y1) / max(ch, 1))
            nx2 = min(1.0, (bx2 * ow - x1) / max(cw, 1))
            ny2 = min(1.0, (by2 * oh - y1) / max(ch, 1))
            if nx2 > nx1 and ny2 > ny1:
                boats.append([nx1, ny1, nx2, ny2])
        stem, _ = safe_stem(row['source'], row['rel_path'])
        dst_dir = os.path.join(STAGE_CROP, row['source'])
        os.makedirs(dst_dir, exist_ok=True)
        out_path = os.path.join(dst_dir, f'{stem}.png')
        cv2.imwrite(out_path, work, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    else:
        work = im
        ch, cw = oh, ow
        boats = boats_orig

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    dh = _dhash64(gray)
    dh_flip = _dhash64(cv2.flip(gray, 1))
    pix_sha = hashlib.sha256(cv2.resize(work, (128, 128), interpolation=cv2.INTER_AREA).tobytes()).hexdigest()[:16]

    def _bar_frac_1d(arr_std, arr_mean):
        n = len(arr_std)
        cnt = 0
        for s, m in zip(arr_std, arr_mean):
            if s < 2.2 and (m < 14 or m > 251):
                cnt += 1
            else:
                break
        return cnt / max(n, 1)

    r_std = work.std(axis=(1, 2))
    r_mean = work.mean(axis=(1, 2))
    c_std = work.std(axis=(0, 2))
    c_mean = work.mean(axis=(0, 2))
    pb_t = _bar_frac_1d(r_std, r_mean)
    pb_b = _bar_frac_1d(r_std[::-1], r_mean[::-1])
    pb_l = _bar_frac_1d(c_std, c_mean)
    pb_r = _bar_frac_1d(c_std[::-1], c_mean[::-1])
    post_bar_max = max(pb_t, pb_b, pb_l, pb_r)

    # Lower-60% dark channel & contrast/sat haze physics check
    sc = 384.0 / max(ch, cw)
    s_im = cv2.resize(work, (max(32, int(cw * sc)), max(32, int(ch * sc))), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    min_c = s_im.min(axis=2)
    dc = cv2.erode(min_c, np.ones((11, 11), np.uint8))
    y_mid = int(dc.shape[0] * 0.4)
    dc_low = float(dc[y_mid:, :].mean())
    dc_low_p50 = float(np.median(dc[y_mid:, :]))
    luma_s = 0.114 * s_im[:, :, 0] + 0.587 * s_im[:, :, 1] + 0.299 * s_im[:, :, 2]
    low_std = float(luma_s[y_mid:, :].std())
    sat_s = (s_im.max(axis=2) - s_im.min(axis=2)) / (s_im.max(axis=2) + 1e-6)
    low_sat = float(sat_s[y_mid:, :].mean())

    # High-res top 12% and bottom 12% outer strips
    top_h = max(32, int(round(ch * 0.12)))
    bot_y = max(0, ch - max(32, int(round(ch * 0.12))))
    hits = []
    hits.extend(_scan_strip(work[:top_h, :], 'top', 0, cw, ch, boats))
    hits.extend(_scan_strip(work[bot_y:, :], 'bot', bot_y, cw, ch, boats))

    if scan_sides:
        lw = max(32, int(round(cw * 0.09)))
        rw_x = max(0, cw - lw)
        left_rot = cv2.rotate(work[:, :lw], cv2.ROTATE_90_CLOCKWISE)
        right_rot = cv2.rotate(work[:, rw_x:], cv2.ROTATE_90_COUNTERCLOCKWISE)
        for nm, rot_im in [('left_rot', left_rot), ('right_rot', right_rot)]:
            res, _ = _OCR_STRIP(rot_im)
            if res:
                for item in res:
                    txt, score = str(item[1]).strip(), float(item[2])
                    if score >= 0.72 and len(txt) >= 4 and (WM_KW_RE.search(txt) or CJK_RE.search(txt)):
                        hits.append({
                            'strip': nm, 'text': txt, 'score': round(score, 3),
                            'box': [0.0, 0.0, 0.0, 0.0], 'is_kw': 1,
                            'is_tiled': int(bool(STOCK_TILED_RE.search(txt))),
                            'is_cjk': int(bool(CJK_RE.search(txt))), 'hull_ioa': 0.0,
                        })

    return idx, {
        'ok': 1,
        'work_path': out_path,
        'cropped': int(do_crop),
        'work_w': cw,
        'work_h': ch,
        'work_min_side': min(cw, ch),
        'work_ar': round(cw / max(ch, 1), 4),
        'post_dhash': dh,
        'post_dhash_flip': dh_flip,
        'thumb_sha': pix_sha,
        'post_bar_max': round(post_bar_max, 4),
        'post_bar_tb_lr': f'{pb_t:.3f},{pb_b:.3f},{pb_l:.3f},{pb_r:.3f}',
        'dc_low_mean': round(dc_low, 4),
        'dc_low_p50': round(dc_low_p50, 4),
        'low_luma_std': round(low_std, 4),
        'low_sat_mean': round(low_sat, 4),
        'hr_ocr_count': len(hits),
        'hr_ocr_kw': sum(h['is_kw'] for h in hits),
        'hr_ocr_tiled': sum(h['is_tiled'] for h in hits),
        'hr_ocr_cjk': sum(h['is_cjk'] for h in hits),
        'hr_ocr_texts': ' | '.join(f"{h['strip']}:{h['text']}({h['score']})" for h in hits[:8]),
        'hr_ocr_json': json.dumps(hits, ensure_ascii=False),
    }


def run_gpu_similarity(all_rows, cand_indices, holdout_indices, real_indices):
    t0 = time.time()
    print('[SIM] Loading SigLIP-SO400M-384 shards...', flush=True)
    key_to_emb = {}
    shards = sorted(glob.glob(os.path.join(POOL_V2, 'manifests/siglip_shards/siglip_s*.csv')))
    for scsv in shards:
        enpy = scsv.replace('.csv', '_emb.npy')
        embs = np.load(enpy)
        with open(scsv, 'r', encoding='utf-8') as f:
            srows = list(csv.DictReader(f))
        assert len(srows) == len(embs), f'Mismatch {scsv}: {len(srows)} vs {len(embs)}'
        for r, e in zip(srows, embs):
            key_to_emb[(r['source'], r['rel_path'])] = e

    all_e = np.stack(list(key_to_emb.values()), axis=0).astype(np.float32)
    mu = all_e.mean(axis=0, keepdims=True)
    del all_e

    def _gather_centered(idxs):
        arr = np.zeros((len(idxs), 1152), dtype=np.float32)
        miss = 0
        for i, ri in enumerate(idxs):
            r = all_rows[ri]
            e = key_to_emb.get((r['source'], r['rel_path']))
            if e is None:
                miss += 1
            else:
                arr[i] = e.astype(np.float32)
        arr = arr - mu
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.clip(norms, 1e-8, None)
        return arr, miss

    cand_e, miss_c = _gather_centered(cand_indices)
    ho_e, _ = _gather_centered(holdout_indices)
    real_e, _ = _gather_centered(real_indices)
    print(f'[SIM] Centered SigLIP: cand={cand_e.shape} (miss={miss_c}), ho={ho_e.shape}, real={real_e.shape}', flush=True)

    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    tc = torch.from_numpy(cand_e).to(dev)
    sim = tc @ tc.T
    sim.fill_diagonal_(-1.0)
    max_sim, max_j = sim.max(dim=1)
    max_sim_np = max_sim.cpu().numpy()
    max_j_np = max_j.cpu().numpy()

    sim_cpu = sim.cpu().numpy()
    srcs = [all_rows[ri]['source'] for ri in cand_indices]
    pairs_same = []
    pairs_cross = []
    iu, ju = np.where(np.triu(sim_cpu, k=1) >= 0.80)
    vals = sim_cpu[iu, ju]
    for a, b, v in zip(iu.tolist(), ju.tolist(), vals.tolist()):
        if srcs[a] == srcs[b]:
            if v >= 0.870:
                pairs_same.append((v, a, b))
        else:
            pairs_cross.append((v, a, b))
    pairs_same.sort(reverse=True)
    pairs_cross.sort(reverse=True)
    print(
        f'[SIM] Same-src >=0.870: {len(pairs_same)} (max={pairs_same[0][0] if pairs_same else 0:.4f}); '
        f'Cross-src >=0.800: {len(pairs_cross)} (max={pairs_cross[0][0] if pairs_cross else 0:.4f})',
        flush=True,
    )

    tho = torch.from_numpy(ho_e).to(dev)
    sho = (tc @ tho.T).max(dim=1)
    ho_max_sim = sho.values.cpu().numpy()
    ho_max_j = sho.indices.cpu().numpy()

    tre = torch.from_numpy(real_e).to(dev)
    sre = (tc @ tre.T).max(dim=1)
    re_max_sim = sre.values.cpu().numpy()
    re_max_j = sre.indices.cpu().numpy()

    ref_p = os.path.join(POOL_V2, 'manifests/ref_cache/ref_siglip384.npy')
    ref_max_sim = np.full(len(cand_indices), -1.0, dtype=np.float32)
    if os.path.exists(ref_p):
        ref_raw = np.load(ref_p).astype(np.float32)
        if ref_raw.shape[1] == 1152:
            ref_mean_norm = float(np.linalg.norm(ref_raw.mean(axis=0)))
            if ref_mean_norm > 0.25:
                ref_c = ref_raw - mu
            else:
                ref_c = ref_raw
            ref_c = ref_c / np.clip(np.linalg.norm(ref_c, axis=1, keepdims=True), 1e-8, None)
            tref = torch.from_numpy(ref_c).to(dev)
            ref_max_sim = (tc @ tref.T).max(dim=1).values.cpu().numpy()
            print(
                f'[SIM] Ref-5469 max sim: p99={np.quantile(ref_max_sim, 0.99):.4f}, '
                f'max={ref_max_sim.max():.4f} (raw_mean_norm={ref_mean_norm:.3f})',
                flush=True,
            )

    print(f'[SIM] Done in {time.time() - t0:.1f}s', flush=True)
    return {
        'max_sim': max_sim_np, 'max_j': max_j_np,
        'ho_max_sim': ho_max_sim, 'ho_max_j': ho_max_j,
        're_max_sim': re_max_sim, 're_max_j': re_max_j,
        'ref_max_sim': ref_max_sim,
        'pairs_same': pairs_same, 'pairs_cross': pairs_cross,
    }


def _hamming_pairs(arr_a, arr_b, thresh=4):
    out = []
    n = len(arr_a)
    lut = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
    ba = arr_a.view(np.uint8).reshape(n, 8)
    bb = arr_b.view(np.uint8).reshape(n, 8)
    bs = 256
    for i in range(0, n, bs):
        ie = min(n, i + bs)
        xor = ba[i:ie, None, :] ^ bb[None, :, :]
        dist = lut[xor].sum(axis=2)
        ii, jj = np.where(dist <= thresh)
        for a_rel, b in zip(ii.tolist(), jj.tolist()):
            a = i + a_rel
            if b <= a:
                continue
            out.append((int(dist[a_rel, b]), a, b))
    return out


def main():
    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(STAGE_CROP, exist_ok=True)

    audit_csv = os.path.join(POOL_V2, 'manifests/all_images_audit_v2.csv')
    with open(audit_csv, 'r', encoding='utf-8') as f:
        all_rows = list(csv.DictReader(f))

    cand_indices = [i for i, r in enumerate(all_rows) if r['v2_final_bucket'] in TARGET_BUCKETS]
    holdout_indices = [i for i, r in enumerate(all_rows) if r['v2_final_bucket'] == 'clear_for_synthesis/holdout_downstream_eval']
    real_indices = [i for i, r in enumerate(all_rows) if r['v2_final_bucket'] in ('real_hazy/verified_clean', 'real_hazy/verified_border_crop')]
    print(
        f'[MAIN] Loaded {len(all_rows)} rows -> cand={len(cand_indices)}, '
        f'holdout={len(holdout_indices)}, real_verified={len(real_indices)}',
        flush=True,
    )

    sim_res = run_gpu_similarity(all_rows, cand_indices, holdout_indices, real_indices)

    def _pack_pairs(plist, limit=800):
        out = []
        for v, a, b in plist[:limit]:
            ra, rb = all_rows[cand_indices[a]], all_rows[cand_indices[b]]
            out.append({
                'sim': round(v, 4),
                'a_idx': a, 'b_idx': b,
                'a_key': f"{ra['source']}/{ra['rel_path']}",
                'b_key': f"{rb['source']}/{rb['rel_path']}",
                'a_bk': ra['v2_final_bucket'].split('/')[-1],
                'b_bk': rb['v2_final_bucket'].split('/')[-1],
                'a_abs': ra['abs_path'], 'b_abs': rb['abs_path'],
                'a_cl': ra['v2_scene_cluster_id'], 'b_cl': rb['v2_scene_cluster_id'],
            })
        return out

    with open(os.path.join(OUT_DIR, 'sim_pairs_same.json'), 'w', encoding='utf-8') as f:
        json.dump(_pack_pairs(sim_res['pairs_same'], 1500), f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT_DIR, 'sim_pairs_cross.json'), 'w', encoding='utf-8') as f:
        json.dump(_pack_pairs(sim_res['pairs_cross'], 600), f, ensure_ascii=False, indent=1)

    web_sources = {'marine_obj_insseg', 'marishipinsseg', 'small_shipinsseg', 'mcships_lite'}
    tasks = []
    crop_plan_rows = []
    crop_cnt_by_bk = Counter()
    for ci, ri in enumerate(cand_indices):
        r = all_rows[ri]
        needs_crop, fracs, xyxy, reasons = compute_true_crop(r)
        if needs_crop:
            crop_cnt_by_bk[r['v2_final_bucket'].split('/')[-1]] += 1
            crop_plan_rows.append({
                'cand_idx': ci,
                'source': r['source'],
                'rel_path': r['rel_path'],
                'bucket': r['v2_final_bucket'].split('/')[-1],
                'orig_w': r['width'], 'orig_h': r['height'],
                'ct': round(fracs[0], 4), 'cb': round(fracs[1], 4),
                'cl': round(fracs[2], 4), 'cr': round(fracs[3], 4),
                'x1': xyxy[0], 'y1': xyxy[1], 'x2': xyxy[2], 'y2': xyxy[3],
                'reasons': '+'.join(reasons),
                'ocr_wm_border_texts': r.get('ocr_wm_border_texts', ''),
            })
        scan_sides = needs_crop or (r['source'] in web_sources)
        tasks.append((ci, r, needs_crop, xyxy, scan_sides))

    print(f'[CROP] Unified crop plan: {len(crop_plan_rows)} images -> {dict(crop_cnt_by_bk)}', flush=True)
    with open(os.path.join(OUT_DIR, 'unified_crop_plan.csv'), 'w', newline='', encoding='utf-8') as f:
        if crop_plan_rows:
            w = csv.DictWriter(f, fieldnames=list(crop_plan_rows[0].keys()))
            w.writeheader()
            w.writerows(crop_plan_rows)

    t1 = time.time()
    n_workers = 20
    print(f'[OCR] Starting parallel lossless crop + high-res edge OCR on {len(tasks)} images ({n_workers} workers)...', flush=True)
    results = [None] * len(tasks)
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_ocr) as pool:
        for ci, res in pool.map(_worker_crop_and_ocr, tasks, chunksize=8):
            results[ci] = res
            done += 1
            if done % 800 == 0 or done == len(tasks):
                print(f'  [{done}/{len(tasks)}] elapsed {time.time() - t1:.1f}s', flush=True)

    thumb_groups = defaultdict(list)
    dhash_ints = np.zeros(len(tasks), dtype=np.uint64)
    dhash_flip_ints = np.zeros(len(tasks), dtype=np.uint64)
    for ci, res in enumerate(results):
        if res['ok']:
            thumb_groups[res['thumb_sha']].append(ci)
            dhash_ints[ci] = np.uint64(int(res['post_dhash'], 16))
            dhash_flip_ints[ci] = np.uint64(int(res['post_dhash_flip'], 16))

    exact_thumb_dups = [g for g in thumb_groups.values() if len(g) > 1]
    dh_pairs = _hamming_pairs(dhash_ints, dhash_ints, thresh=4)
    dh_flip_pairs = _hamming_pairs(dhash_ints, dhash_flip_ints, thresh=3)
    print(
        f'[HASH] exact_thumb_dup_groups={len(exact_thumb_dups)}, '
        f'post_dhash<=4={len(dh_pairs)}, flip_dhash<=3={len(dh_flip_pairs)}',
        flush=True,
    )

    def _pack_dh(plist):
        out = []
        for d, a, b in sorted(plist)[:300]:
            ra, rb = all_rows[cand_indices[a]], all_rows[cand_indices[b]]
            out.append({
                'ham': d, 'a_idx': a, 'b_idx': b,
                'a_key': f"{ra['source']}/{ra['rel_path']}",
                'b_key': f"{rb['source']}/{rb['rel_path']}",
                'a_abs': results[a].get('work_path', ra['abs_path']),
                'b_abs': results[b].get('work_path', rb['abs_path']),
            })
        return out

    with open(os.path.join(OUT_DIR, 'dhash_flip_pairs.json'), 'w', encoding='utf-8') as f:
        json.dump(_pack_dh(dh_flip_pairs), f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT_DIR, 'dhash_same_pairs.json'), 'w', encoding='utf-8') as f:
        json.dump(_pack_dh(dh_pairs), f, ensure_ascii=False, indent=1)

    out_csv = os.path.join(OUT_DIR, 'secondary_audit_6421.csv')
    keep_cols = [
        'source', 'rel_path', 'abs_path', 'width', 'height', 'v2_final_bucket', 'v2_decision_reason',
        'v2_scene_cluster_id', 'wm_zone_status', 'ocr_wm_border_count', 'ocr_wm_border_texts',
        'ocr_wm_center_count', 'ocr_wm_center_texts', 'ocr_hull_ignored',
        'fade_384', 'v2_p_real_fog', 'p_hazy_zs', 'dc_mean', 'luma_mean', 'luma_std', 'dyn_range',
        'overexp_frac', 'sky_sat_mean', 'sky_b_minus_r', 'water_glint_frac', 'p_overcast_vs_sunny',
        'v2_p_center_watermark', 'v2_p_lens_dirty_rain', 'v2_p_synthetic_cgi_art',
        'v2_p_color_filter_cast', 'v2_p_harsh_sun_glare', 'v2_p_blur_lowq', 'v2_p_maritime',
        'musiq', 'top20_sharpness', 'ship_max_ratio', 'ship_union_ratio',
        'lab_a_mean', 'lab_b_mean', 'green_cast_idx', 'rgb_ch_diff_mean',
        'top_bar_frac', 'bot_bar_frac', 'left_bar_frac', 'right_bar_frac', 'corner_white_frac',
    ]
    extra_cols = [
        'cand_idx', 'ok', 'cropped', 'work_path', 'work_w', 'work_h', 'work_min_side', 'work_ar',
        'post_dhash', 'post_dhash_flip', 'thumb_sha', 'post_bar_max', 'post_bar_tb_lr',
        'dc_low_mean', 'dc_low_p50', 'low_luma_std', 'low_sat_mean',
        'hr_ocr_count', 'hr_ocr_kw', 'hr_ocr_tiled', 'hr_ocr_cjk', 'hr_ocr_texts', 'hr_ocr_json',
        'sec_siglip_max_sim', 'sec_siglip_nn_key', 'sec_siglip_nn_same_src',
        'sec_ho_max_sim', 'sec_ho_nn_key',
        'sec_real_max_sim', 'sec_real_nn_key',
        'sec_ref5469_max_sim',
    ]
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keep_cols + extra_cols)
        w.writeheader()
        for ci, ri in enumerate(cand_indices):
            r = all_rows[ri]
            res = results[ci]
            row_out = {k: r.get(k, '') for k in keep_cols}
            nn_r = all_rows[cand_indices[int(sim_res['max_j'][ci])]]
            ho_r = all_rows[holdout_indices[int(sim_res['ho_max_j'][ci])]]
            re_r = all_rows[real_indices[int(sim_res['re_max_j'][ci])]]
            row_out.update({
                'cand_idx': ci,
                'ok': res.get('ok', 0),
                'cropped': res.get('cropped', 0),
                'work_path': res.get('work_path', ''),
                'work_w': res.get('work_w', 0),
                'work_h': res.get('work_h', 0),
                'work_min_side': res.get('work_min_side', 0),
                'work_ar': res.get('work_ar', 0),
                'post_dhash': res.get('post_dhash', ''),
                'post_dhash_flip': res.get('post_dhash_flip', ''),
                'thumb_sha': res.get('thumb_sha', ''),
                'post_bar_max': res.get('post_bar_max', 0),
                'post_bar_tb_lr': res.get('post_bar_tb_lr', ''),
                'dc_low_mean': res.get('dc_low_mean', 0),
                'dc_low_p50': res.get('dc_low_p50', 0),
                'low_luma_std': res.get('low_luma_std', 0),
                'low_sat_mean': res.get('low_sat_mean', 0),
                'hr_ocr_count': res.get('hr_ocr_count', 0),
                'hr_ocr_kw': res.get('hr_ocr_kw', 0),
                'hr_ocr_tiled': res.get('hr_ocr_tiled', 0),
                'hr_ocr_cjk': res.get('hr_ocr_cjk', 0),
                'hr_ocr_texts': res.get('hr_ocr_texts', ''),
                'hr_ocr_json': res.get('hr_ocr_json', '[]'),
                'sec_siglip_max_sim': round(float(sim_res['max_sim'][ci]), 4),
                'sec_siglip_nn_key': f"{nn_r['source']}/{nn_r['rel_path']}",
                'sec_siglip_nn_same_src': int(nn_r['source'] == r['source']),
                'sec_ho_max_sim': round(float(sim_res['ho_max_sim'][ci]), 4),
                'sec_ho_nn_key': f"{ho_r['source']}/{ho_r['rel_path']}",
                'sec_real_max_sim': round(float(sim_res['re_max_sim'][ci]), 4),
                'sec_real_nn_key': f"{re_r['source']}/{re_r['rel_path']}",
                'sec_ref5469_max_sim': round(float(sim_res['ref_max_sim'][ci]), 4),
            })
            w.writerow(row_out)

    summary = {
        'total_candidates': len(tasks),
        'ok_count': sum(1 for res in results if res.get('ok', 0) == 1),
        'cropped_total': len(crop_plan_rows),
        'cropped_by_bucket': dict(crop_cnt_by_bk),
        'hr_ocr_any': sum(1 for res in results if res.get('hr_ocr_count', 0) > 0),
        'hr_ocr_kw': sum(1 for res in results if res.get('hr_ocr_kw', 0) > 0),
        'hr_ocr_tiled': sum(1 for res in results if res.get('hr_ocr_tiled', 0) > 0),
        'hr_ocr_cropped_any': sum(1 for res in results if res.get('cropped', 0) == 1 and res.get('hr_ocr_count', 0) > 0),
        'hr_ocr_cropped_kw': sum(1 for res in results if res.get('cropped', 0) == 1 and res.get('hr_ocr_kw', 0) > 0),
        'hr_ocr_uncropped_any': sum(1 for res in results if res.get('cropped', 0) == 0 and res.get('hr_ocr_count', 0) > 0),
        'hr_ocr_uncropped_kw': sum(1 for res in results if res.get('cropped', 0) == 0 and res.get('hr_ocr_kw', 0) > 0),
        'post_bar_gt_005': sum(1 for res in results if res.get('post_bar_max', 0) > 0.005),
        'post_min_side_lt_440': sum(1 for res in results if res.get('work_min_side', 999) < 440),
        'exact_thumb_dup_groups': len(exact_thumb_dups),
        'post_dhash_le_4_pairs': len(dh_pairs),
        'flip_dhash_le_3_pairs': len(dh_flip_pairs),
        'siglip_same_ge_0870': len(sim_res['pairs_same']),
        'siglip_cross_ge_0800': len(sim_res['pairs_cross']),
        'ho_max_sim_top': round(float(sim_res['ho_max_sim'].max()), 4),
        'real_max_sim_top': round(float(sim_res['re_max_sim'].max()), 4),
        'ref5469_max_sim_top': round(float(sim_res['ref_max_sim'].max()), 4),
        'elapsed_sec': round(time.time() - t_start, 1),
    }
    with open(os.path.join(OUT_DIR, 'step1_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('\n=== STEP 1 SUMMARY ===')
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
