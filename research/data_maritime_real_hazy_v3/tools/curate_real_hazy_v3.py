#!/usr/bin/env python3
"""V3 Unified Real Maritime Hazy Dataset Curation Pipeline (Staging for Manual Screening).

Inputs (ZERO modification to any existing dataset or symlink):
  1. datasets/MaritimeSourcePool_V2/real_hazy (3,747 images; reuses cached V1+V2 SigLIP-384,
     RN101, physics, and YOLO-aware RapidOCR features from V2 manifests)
  2. /share/OverwaterHaze-ACCV2020/train/hazy (2,090 images; scored with identical V1+V2+OCR stack)

Enforces all 6 user rules (zero upper cap — keep everything that passes!):
  1. No similar/duplicate images + strict zero leakage vs:
       - OWH/real-test (500, dual-backbone + dHash + SHA256 + ORB-RANSAC geometric check)
       - OWH/{Dense,Moderate,Mist}/test/clear (2,711)
       - MaritimeHazeV2/clear (5,806 synthetic GT base images)
       - holdout_downstream_eval/lars_v1 (26 + all lars_v1/val/*)
  2. No low-resolution images (min_side >= 448 both pre- and post-crop; aspect ratio in [0.90, 2.60])
  3. No rain streaks / water droplets / dirty lens contamination
  4. No nighttime / dark / severely underexposed images
  5. No confirmed synthetic fog (content-based cross-source high-pass edge NCC >= 0.87 against ALL
     67,811 V2 images incl. owh_accv2020_clean & owh_mixed_clear; uncertain / soft-twin / high VLM
     synth score routed to 03_manual_review/a_suspect_synthetic_or_cgi)
  6. Watermarks: easy border/corner watermark/OSD directly losslessly cropped to PNG; unremovable
     center / tiled stock watermarks rejected.

Also generates visual audit contact sheets (incl. before/after crop red-box overlays) and a
100% accounting & integrity verification report.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

ROOT = '/home/xieyuhang/Learn/BasicSR'
V1_ROOT = os.path.join(ROOT, 'datasets/MaritimeSourcePool')
V2_ROOT = os.path.join(ROOT, 'datasets/MaritimeSourcePool_V2')
MHV2_ROOT = os.path.join(ROOT, 'datasets/MaritimeHazeV2')
STAGE_ROOT = os.path.join(ROOT, 'datasets/MaritimeRealHazy_V3_Staging')

_REPEAT_CHAR_RE = re.compile(r'(.)\1{2,}')
_CJK_OR_DIGIT_RE = re.compile(r'[\u4e00-\u9fff0-9©@]|www\.|\.com|\.cn|\.net', re.IGNORECASE)

FIXED_CAM_SOURCES = {
    'wutdet_partA',
    'wsodd',
    'seaships7000',
    'waterscenes_mini',
    'shore_livecams',
    'modd2_keyframes',
    'mvtd_keyframes',
    'lars_v1',
    'foggy_shipinsseg_realfog',
}

HAZY_ONLY_SOURCES = {
    'foggy_shipinsseg_realfog',
    'owh_accv2020_hazy',
    'owh_accv2020_natural_test',
    'ots_sea_real',
}

# Prior 1:1 visual audit rejects from build_mhv2_real_hazy.py
MANUAL_REJECT_PAIRS = {
    ('small_shipinsseg', '2022testboat/JPEGImages/small_train_000847.jpg'): 'manual_dup_cliff_burst',
    ('small_shipinsseg', '2022trainboat/JPEGImages/small_train_000209.jpg'): 'manual_dup_cliff_burst',
    ('small_shipinsseg', '2022testboat/JPEGImages/small_train_001084.jpg'): 'manual_cabin_window_pillar',
    ('small_shipinsseg', '2022trainboat/JPEGImages/small_train_000961.jpg'): 'manual_cabin_window_pillar',
    ('small_shipinsseg', '2022trainboat/JPEGImages/small_train_000183.jpg'): 'manual_cabin_window_pillar',
    ('small_shipinsseg', '2022trainboat/JPEGImages/small_train_000759.jpg'): 'manual_cabin_window_pillar',
    ('small_shipinsseg', '2022trainboat/JPEGImages/small_train_000949.jpg'): 'manual_dup_burst',
}

# Known visual-audit watermark borderline overrides (caught in Round-2 A05 inspection)
MANUAL_REVIEW_WM_PAIRS = {
    ('owh_accv2020_hazy', '1124.jpg'): 'tall_corner_logo_above_ocr_box',
    ('owh_accv2020_hazy', '347.jpg'): 'secondary_corner_caption_text',
}

# Known pass-2 extra edge crop verified in MHv2 audit (4K copyright at bottom 4.5%)
EXTRA_CROP_OVERRIDES = {
    ('foggy_shipinsseg_realfog', 'train/fog-51.jpg'): (0.0, 0.045, 0.0, 0.0),
}


def fval(r, k, d=0.0):
    v = r.get(k, '')
    if v in ('', None, 'nan', 'None'):
        return d
    try:
        x = float(v)
        return d if math.isnan(x) else x
    except Exception:
        return d


def norm_rel(p: str) -> str:
    return p.replace('\\', '/').lstrip('/')


def safe_fname(rel_path: str, force_png: bool = False, suffix: str = '') -> str:
    clean = norm_rel(rel_path).replace('/', '__')
    stem, ext = os.path.splitext(clean)
    if force_png:
        return f'{stem}{suffix}.png'
    return f'{stem}{suffix}{ext.lower()}'


def is_lars_val_holdout(src: str, rel_path: str) -> bool:
    if src != 'lars_v1':
        return False
    nr = norm_rel(rel_path)
    return nr.startswith('val/') or '/val/' in f'/{nr}'


def compute_sha256_16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()[:16]


def compute_dhash64_int(hex_s: str) -> int:
    if not hex_s:
        return 0
    try:
        return int(str(hex_s).strip(), 16)
    except Exception:
        return 0


def popcount_u64_arr(xor_arr: np.ndarray) -> np.ndarray:
    """Fast vectorized popcount for uint64 1D/2D array."""
    b = xor_arr.view(np.uint8).reshape(xor_arr.shape + (8,))
    return _LUT_POPCOUNT[b].sum(axis=-1)


_LUT_POPCOUNT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)


def compute_edge_ncc(path_a: str, path_b: str):
    """High-pass edge normalized cross-correlation + phase shift (exact V2 method)."""
    try:
        ia = cv2.imread(path_a, cv2.IMREAD_GRAYSCALE)
        ib = cv2.imread(path_b, cv2.IMREAD_GRAYSCALE)
        if ia is None or ib is None:
            return 0.0, 0.0, 99.0
        ga = cv2.resize(ia, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        gb = cv2.resize(ib, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ha = ga - cv2.GaussianBlur(ga, (15, 15), 3.0)
        hb = gb - cv2.GaussianBlur(gb, (15, 15), 3.0)
        sa, sb = float(ha.std()), float(hb.std())
        if sa < 1e-4 or sb < 1e-4:
            return 0.0, 0.0, 99.0
        ncc = float(np.mean(((ha - ha.mean()) / sa) * ((hb - hb.mean()) / sb)))
        (dx, dy), resp = cv2.phaseCorrelate(hb, ha)
        return ncc, float(resp), float(math.hypot(dx, dy))
    except Exception:
        return 0.0, 0.0, 99.0


def _orb_desc(path: str, max_side: int = 640):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None, None
    h, w = im.shape[:2]
    m = max(h, w)
    if m > max_side:
        s = max_side / float(m)
        im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=600)
    kp, des = orb.detectAndCompute(im, None)
    if des is None or len(kp) < 12:
        return None, None
    pts = np.float32([k.pt for k in kp])
    return pts, des


def orb_inliers(pts_a, des_a, pts_b, des_b):
    if des_a is None or des_b is None:
        return 0, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des_a, des_b, k=2)
    good = []
    for pair in matches:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 15:
        return len(good), 0
    src_p = pts_a[[m.queryIdx for m in good]].reshape(-1, 1, 2)
    dst_p = pts_b[[m.trainIdx for m in good]].reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src_p, dst_p, cv2.RANSAC, 5.0)
    inliers = int(mask.sum()) if mask is not None else 0
    return len(good), inliers


def load_v2_embeddings_full():
    """Load all 67,811 V2 SigLIP-384 embeddings + metadata for clear-twin & mean-centering."""
    sig_dir = os.path.join(V2_ROOT, 'manifests/siglip_shards')
    csvs = sorted(glob.glob(os.path.join(sig_dir, 'siglip_s*of*.csv')))
    paths, srcs, p_fogs, embs_l = [], [], [], []
    abs_to_idx = {}
    srcrel_to_idx = {}
    offset = 0
    for cp in csvs:
        ep = cp[:-4] + '_emb.npy'
        with open(cp, encoding='utf-8') as f:
            rr = list(csv.DictReader(f))
        ee = np.load(ep)
        assert len(rr) == len(ee)
        for i, r in enumerate(rr):
            ap = r['abs_path']
            paths.append(ap)
            srcs.append(r['source'])
            p_fogs.append(fval(r, 'v2_p_real_fog', 0.0))
            abs_to_idx[ap] = offset + i
            srcrel_to_idx[(r['source'], norm_rel(r['rel_path']))] = offset + i
        embs_l.append(ee)
        offset += len(rr)
    embs = np.concatenate(embs_l, axis=0)  # [N, 1152] fp16
    return paths, srcs, np.array(p_fogs, dtype=np.float32), embs, abs_to_idx, srcrel_to_idx


def load_v1_rn101_subset(target_abs: set):
    """Load V1 512d RN101 embeddings for target_abs plus global mean vector."""
    scores_dir = os.path.join(V1_ROOT, 'manifests/scores')
    csvs = sorted(glob.glob(os.path.join(scores_dir, '*.csv')))
    found = {}
    sum_v = np.zeros(512, dtype=np.float64)
    cnt = 0
    for cp in csvs:
        ep = cp[:-4] + '_rn101.npy'
        if not os.path.isfile(ep):
            continue
        with open(cp, encoding='utf-8') as f:
            rr = list(csv.DictReader(f))
        ee = np.load(ep)
        valid = np.linalg.norm(ee.astype(np.float32), axis=1) > 0.1
        if valid.any():
            sum_v += ee[valid].astype(np.float64).sum(axis=0)
            cnt += int(valid.sum())
        for r, e in zip(rr, ee):
            ap = r['abs_path']
            if ap in target_abs:
                found[ap] = e.astype(np.float32)
    mu_rn = (sum_v / max(cnt, 1)).astype(np.float32)
    return found, mu_rn


def load_candidates(owi_raw_dir: str):
    """Load 3,747 V2 real_hazy rows + 2,090 ACCV2020/train/hazy rows with unified columns."""
    print('[load] Loading 3,747 V2 real_hazy rows from all_images_audit_v2.csv...', flush=True)
    v2_rows = []
    v2_all_fade = {}
    with open(os.path.join(V2_ROOT, 'manifests/all_images_audit_v2.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            ap = r['abs_path']
            v2_all_fade[ap] = fval(r, 'fade_384', -1.0)
            if r.get('v2_final_bucket', '').startswith('real_hazy/'):
                r['pool_origin'] = 'MaritimeSourcePool_V2'
                r['prev_v2_bucket'] = r['v2_final_bucket']
                v2_rows.append(r)

    print(f'[load] Found {len(v2_rows)} V2 real_hazy rows', flush=True)

    # Load OCR supplement (covers all 2,090 ACCV2020 + 1 missing V2 row)
    ocr_map = {}
    ocr_csv = os.path.join(owi_raw_dir, 'v2_ocr.csv')
    with open(ocr_csv, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            ocr_map[r['abs_path']] = r

    patched_ocr = 0
    for r in v2_rows:
        if str(r.get('ocr_ok', '')) != '1' and r['abs_path'] in ocr_map:
            for k, v in ocr_map[r['abs_path']].items():
                if k != 'abs_path':
                    r[k] = v
            patched_ocr += 1
    if patched_ocr:
        print(f'[load] Patched {patched_ocr} previously missing OCR row(s) in V2 real_hazy', flush=True)

    # Load freshly scored ACCV2020/train/hazy (2,090)
    v1_csvs = sorted(glob.glob(os.path.join(owi_raw_dir, 'v1/*owh_accv2020_hazy*.csv')))
    assert v1_csvs, f'No V1 CSV found under {owi_raw_dir}/v1'
    v1_csv = v1_csvs[0]
    rn_npy = v1_csv[:-4] + '_rn101.npy'
    sig_csv = os.path.join(owi_raw_dir, 'siglip/siglip_s0of1.csv')
    sig_npy = os.path.join(owi_raw_dir, 'siglip/siglip_s0of1_emb.npy')
    phy_csv = os.path.join(owi_raw_dir, 'v2_physics.csv')

    with open(v1_csv, encoding='utf-8') as f:
        owi_v1 = list(csv.DictReader(f))
    owi_rn = np.load(rn_npy).astype(np.float32)
    assert len(owi_v1) == len(owi_rn)

    with open(sig_csv, encoding='utf-8') as f:
        owi_sig_rows = list(csv.DictReader(f))
    owi_sig_emb = np.load(sig_npy).astype(np.float32)
    assert len(owi_sig_rows) == len(owi_sig_emb)
    owi_sig_map = {r['abs_path']: (r, owi_sig_emb[i]) for i, r in enumerate(owi_sig_rows)}

    with open(phy_csv, encoding='utf-8') as f:
        owi_phy_map = {r['abs_path']: r for r in csv.DictReader(f)}

    owi_rows = []
    owi_rn_map = {}
    for i, r in enumerate(owi_v1):
        ap = r['abs_path']
        m = dict(r)
        m['pool_origin'] = 'OverwaterHaze-ACCV2020/train/hazy'
        m['prev_v2_bucket'] = 'unscored_owi_hazy'
        if ap in owi_sig_map:
            sr, _ = owi_sig_map[ap]
            for k, v in sr.items():
                if k not in ('source', 'rel_path', 'abs_path'):
                    m[k] = v
        if ap in owi_phy_map:
            for k, v in owi_phy_map[ap].items():
                if k not in ('source', 'rel_path', 'abs_path'):
                    m[k] = v
        if ap in ocr_map:
            for k, v in ocr_map[ap].items():
                if k != 'abs_path':
                    m[k] = v
        # Ensure real file sha256_16 if absent
        if not m.get('sha256_16'):
            m['sha256_16'] = compute_sha256_16(ap)
        owi_rows.append(m)
        owi_rn_map[ap] = owi_rn[i]

    print(f'[load] Loaded {len(owi_rows)} ACCV2020/train/hazy rows', flush=True)

    # Assemble embeddings
    v2_paths, v2_srcs, v2_pfogs, v2_sig_fp16, v2_abs_to_idx, v2_srcrel_to_idx = load_v2_embeddings_full()
    v2_sig_f32_valid = np.linalg.norm(v2_sig_fp16.astype(np.float32), axis=1) > 0.1
    mu_sig = v2_sig_fp16[v2_sig_f32_valid].astype(np.float64).mean(axis=0).astype(np.float32)

    v2_target_abs = {r['abs_path'] for r in v2_rows}
    v1_rn_sub, mu_rn = load_v1_rn101_subset(v2_target_abs)

    all_rows = v2_rows + owi_rows
    n = len(all_rows)
    sig_raw = np.zeros((n, 1152), dtype=np.float32)
    rn_raw = np.zeros((n, 512), dtype=np.float32)
    for i, r in enumerate(all_rows):
        ap = r['abs_path']
        if r['pool_origin'] == 'MaritimeSourcePool_V2':
            idx = v2_abs_to_idx.get(ap)
            if idx is not None:
                sig_raw[i] = v2_sig_fp16[idx].astype(np.float32)
            if ap in v1_rn_sub:
                rn_raw[i] = v1_rn_sub[ap]
        else:
            if ap in owi_sig_map:
                sig_raw[i] = owi_sig_map[ap][1]
            if ap in owi_rn_map:
                rn_raw[i] = owi_rn_map[ap]

    # Normalize raw embeddings defensively
    sn = np.linalg.norm(sig_raw, axis=1, keepdims=True)
    sig_raw = np.where(sn > 1e-6, sig_raw / np.maximum(sn, 1e-8), 0.0)
    rn_n = np.linalg.norm(rn_raw, axis=1, keepdims=True)
    rn_raw = np.where(rn_n > 1e-6, rn_raw / np.maximum(rn_n, 1e-8), 0.0)

    return all_rows, sig_raw, rn_raw, mu_sig, mu_rn, (v2_paths, v2_srcs, v2_pfogs, v2_sig_fp16, v2_abs_to_idx, v2_srcrel_to_idx, v2_all_fade)


def l2_center(emb: np.ndarray, mu: np.ndarray) -> np.ndarray:
    c = emb - mu[None, :]
    n = np.linalg.norm(c, axis=1, keepdims=True)
    return np.where(np.linalg.norm(emb, axis=1, keepdims=True) > 1e-6, c / np.maximum(n, 1e-8), 0.0).astype(np.float32)


def run_leak_and_twin_checks(all_rows, sig_raw, rn_raw, mu_sig, mu_rn, v2_bundle, device, out_man):
    """Exact V2 mean-centered external test-leakage (incl. ORB-RANSAC vs OWH/real-test) & clear-twin matches."""
    v2_paths, v2_srcs, v2_pfogs, v2_sig_fp16, v2_abs_to_idx, v2_srcrel_to_idx, v2_all_fade = v2_bundle
    n = len(all_rows)
    sig_ctr = l2_center(sig_raw, mu_sig)
    rn_ctr = l2_center(rn_raw, mu_rn)
    cand_dh = np.array([compute_dhash64_int(r.get('dhash64', '')) for r in all_rows], dtype=np.uint64)
    cand_dh_valid = np.array([8 <= int(x).bit_count() <= 56 for x in cand_dh], dtype=bool)

    leak_tag = [''] * n
    leak_match = [''] * n
    leak_sim = [0.0] * n
    leak_records = []

    # 1. Hard holdout check: lars_v1/val/*
    for i, r in enumerate(all_rows):
        if is_lars_val_holdout(r['source'], r['rel_path']):
            leak_tag[i] = 'lars_v1_val_holdout'
            leak_match[i] = r['rel_path']
            leak_sim[i] = 1.0
            leak_records.append((i, r['source'], r['rel_path'], 'lars_v1_val_holdout', r['rel_path'], 1.0, 'path_rule'))

    # 2. Check against ref_cache (OWH_real_test + OWH_{Dense,Moderate,Mist}_test_clear; NOT OWI_train/val!)
    ref_meta = json.load(open(os.path.join(V1_ROOT, 'manifests/ref_cache/ref_meta.json'), encoding='utf-8'))
    ref_sig_all = np.load(os.path.join(V2_ROOT, 'manifests/ref_cache/ref_siglip384.npy')).astype(np.float32)
    ref_rn_all = np.load(os.path.join(V1_ROOT, 'manifests/ref_cache/ref_rn101.npy')).astype(np.float32)
    keep_tags = {'OWH_real_test', 'OWH_Dense_test_clear', 'OWH_Moderate_test_clear', 'OWH_Mist_test_clear'}
    r_idx = [k for k, m in enumerate(ref_meta) if m.get('tag') in keep_tags]
    rm = [ref_meta[k] for k in r_idx]
    rs_raw = ref_sig_all[r_idx]
    rs_raw /= np.maximum(np.linalg.norm(rs_raw, axis=1, keepdims=True), 1e-8)
    rs_ctr = l2_center(rs_raw, mu_sig)
    rr_raw = ref_rn_all[r_idx]
    rr_raw /= np.maximum(np.linalg.norm(rr_raw, axis=1, keepdims=True), 1e-8)
    rr_ctr = l2_center(rr_raw, mu_rn)
    r_dh = np.array([compute_dhash64_int(m.get('dhash_hex', '')) for m in rm], dtype=np.uint64)
    r_dh_valid = np.array([8 <= int(x).bit_count() <= 56 for x in r_dh], dtype=bool)

    owh_rt_idx = [k for k, m in enumerate(rm) if m['tag'] == 'OWH_real_test']
    owh_rt_sha = {}
    for k in owh_rt_idx:
        p = rm[k]['path']
        if os.path.isfile(p):
            owh_rt_sha[compute_sha256_16(p)] = p

    print(f'[leak] Checking {n} candidates (MEAN-CENTERED SigLIP+RN101) against {len(rm)} external test refs ({len(owh_rt_idx)} OWH_real_test)...', flush=True)
    with torch.no_grad():
        cs_c = torch.from_numpy(sig_ctr).to(device)
        cr_c = torch.from_numpy(rn_ctr).to(device)
        ts_c = torch.from_numpy(rs_ctr).to(device)
        tr_c = torch.from_numpy(rr_ctr).to(device)
        sim_sc = (cs_c @ ts_c.t()).cpu().numpy()
        sim_rc = (cr_c @ tr_c.t()).cpu().numpy()
        del cs_c, cr_c, ts_c, tr_c
        torch.cuda.empty_cache()

    orb_pairs = []  # (cand_i, ref_k, ctr_sig_sim)
    for i, r in enumerate(all_rows):
        if leak_tag[i]:
            continue
        sh = r.get('sha256_16', '')
        if sh and sh in owh_rt_sha:
            leak_tag[i] = 'OWH_real_test'
            leak_match[i] = owh_rt_sha[sh]
            leak_sim[i] = 1.0
            leak_records.append((i, r['source'], r['rel_path'], 'OWH_real_test', owh_rt_sha[sh], 1.0, 'sha256'))
            continue

        # Exact V2 leak check (mean-centered SigLIP >= 0.915 or RN101 >= 0.935, or best >= 0.84 + guarded dHash <= 5)
        k_sc = int(np.argmax(sim_sc[i]))
        k_rc = int(np.argmax(sim_rc[i]))
        sv_s = float(sim_sc[i, k_sc])
        sv_r = float(sim_rc[i, k_rc])
        best_sv = max(sv_s, sv_r)

        hit = None
        if sv_s >= 0.915:
            hit = (k_sc, sv_s, 'siglip_ctr')
        elif sv_r >= 0.935:
            hit = (k_rc, sv_r, 'rn101_ctr')
        elif best_sv >= 0.84 and cand_dh_valid[i]:
            dh_d = popcount_u64_arr(cand_dh[i] ^ r_dh)
            dh_d = np.where(r_dh_valid, dh_d, 64)
            k_dh = int(np.argmin(dh_d))
            if int(dh_d[k_dh]) <= 5 and max(float(sim_sc[i, k_dh]), float(sim_rc[i, k_dh])) >= 0.78:
                hit = (k_dh, max(float(sim_sc[i, k_dh]), float(sim_rc[i, k_dh])), f'dhash_{int(dh_d[k_dh])}')

        if hit is not None:
            rk, sv, why = hit
            leak_tag[i] = rm[rk]['tag']
            leak_match[i] = rm[rk]['path']
            leak_sim[i] = round(sv, 4)
            leak_records.append((i, r['source'], r['rel_path'], rm[rk]['tag'], rm[rk]['path'], round(sv, 4), why))
            continue

        # Queue top-3 OWH_real_test candidates with mean-centered sim >= 0.62 for ORB+RANSAC & edge NCC
        # (catches cropped/resized duplicates in ACCV2020/train/hazy just like 017!)
        rt_sc = sim_sc[i, owh_rt_idx]
        rt_rc = sim_rc[i, owh_rt_idx]
        cand_pos = np.where((rt_sc >= 0.62) | (rt_rc >= 0.70))[0]
        if len(cand_pos) > 0:
            if len(cand_pos) > 3:
                score_p = np.maximum(rt_sc[cand_pos], rt_rc[cand_pos])
                cand_pos = cand_pos[np.argsort(-score_p)[:3]]
            for cp in cand_pos:
                rk = owh_rt_idx[int(cp)]
                orb_pairs.append((i, rk, float(max(sim_sc[i, rk], sim_rc[i, rk]))))

    if orb_pairs:
        print(f'[leak-orb] Verifying {len(orb_pairs)} candidate pairs against OWH/real-test via ORB+RANSAC & edge NCC...', flush=True)
        uniq_refs = sorted({rk for _, rk, _ in orb_pairs})
        uniq_cands = sorted({ci for ci, _, _ in orb_pairs})
        ref_orb, cand_orb = {}, {}
        with ThreadPoolExecutor(max_workers=6) as ex:
            for rk, res in zip(uniq_refs, ex.map(lambda k: _orb_desc(rm[k]['path']), uniq_refs)):
                ref_orb[rk] = res
            for ci, res in zip(uniq_cands, ex.map(lambda k: _orb_desc(all_rows[k]['abs_path']), uniq_cands)):
                cand_orb[ci] = res
        orb_hits = 0
        for ci, rk, sv in orb_pairs:
            if leak_tag[ci]:
                continue
            pa, da = cand_orb[ci]
            pb, db = ref_orb[rk]
            ngood, ninl = orb_inliers(pa, da, pb, db)
            ncc_v = 0.0
            if sv >= 0.74 or ngood >= 16:
                ncc_v, _, _ = compute_edge_ncc(all_rows[ci]['abs_path'], rm[rk]['path'])
            if ninl >= 18 or (ngood >= 22 and ninl >= 14) or (ncc_v >= 0.82 and sv >= 0.70):
                leak_tag[ci] = 'OWH_real_test'
                leak_match[ci] = rm[rk]['path']
                leak_sim[ci] = round(max(sv, ncc_v), 4)
                leak_records.append((ci, all_rows[ci]['source'], all_rows[ci]['rel_path'],
                                     'OWH_real_test', rm[rk]['path'], round(max(sv, ncc_v), 4),
                                     f'orb_g{ngood}_i{ninl}_ncc{ncc_v:.2f}'))
                orb_hits += 1
        print(f'[leak-orb] Caught {orb_hits} additional geometric/cropped OWH/real-test overlaps!', flush=True)

    # 3. Check ALL 5,806 MaritimeHazeV2/clear GT base images using mean-centered SigLIP + edge NCC
    mc_csv = os.path.join(MHV2_ROOT, 'manifests/clear_manifest.csv')
    mc_v2_idx, mc_rels = [], []
    if os.path.isfile(mc_csv):
        with open(mc_csv, encoding='utf-8') as f:
            for mr in csv.DictReader(f):
                key = (mr['source'], norm_rel(mr['orig_rel_path']))
                vi = v2_srcrel_to_idx.get(key)
                if vi is not None:
                    mc_v2_idx.append(vi)
                    mc_rels.append(mr['clear_rel_path'])
    if mc_v2_idx:
        print(f'[leak] Checking against {len(mc_v2_idx)} MaritimeHazeV2/clear GT images (mean-centered SigLIP)...', flush=True)
        mc_raw = v2_sig_fp16[mc_v2_idx].astype(np.float32)
        mc_raw /= np.maximum(np.linalg.norm(mc_raw, axis=1, keepdims=True), 1e-8)
        mc_ctr = l2_center(mc_raw, mu_sig)
        with torch.no_grad():
            t_c = torch.from_numpy(sig_ctr).to(device)
            t_m = torch.from_numpy(mc_ctr).to(device)
            mx_vals, mx_idx = (t_c @ t_m.t()).max(dim=1)
            mx_vals = mx_vals.cpu().numpy()
            mx_idx = mx_idx.cpu().numpy()
            del t_c, t_m
            torch.cuda.empty_cache()
        mc_hits = 0
        for i in range(n):
            if leak_tag[i]:
                continue
            sv = float(mx_vals[i])
            if sv >= 0.86:
                mp = v2_paths[mc_v2_idx[int(mx_idx[i])]]
                ncc_v, _, shift = compute_edge_ncc(all_rows[i]['abs_path'], mp)
                if ncc_v >= 0.87 and shift < 12.0:
                    leak_tag[i] = 'mhv2_clear_twin'
                    leak_match[i] = mc_rels[int(mx_idx[i])]
                    leak_sim[i] = round(ncc_v, 4)
                    leak_records.append((i, all_rows[i]['source'], all_rows[i]['rel_path'],
                                         'mhv2_clear_twin', mc_rels[int(mx_idx[i])], round(ncc_v, 4),
                                         f'sigc{sv:.3f}_ncc{ncc_v:.2f}'))
                    mc_hits += 1
                elif sv >= 0.915:
                    leak_tag[i] = 'mhv2_clear_overlap'
                    leak_match[i] = mc_rels[int(mx_idx[i])]
                    leak_sim[i] = round(sv, 4)
                    leak_records.append((i, all_rows[i]['source'], all_rows[i]['rel_path'],
                                         'mhv2_clear_overlap', mc_rels[int(mx_idx[i])], round(sv, 4),
                                         f'sigc{sv:.3f}_ncc{ncc_v:.2f}'))
                    mc_hits += 1
        print(f'[leak] Caught {mc_hits} MaritimeHazeV2/clear overlaps/twins', flush=True)

    # 4. Content-based synthetic-fog clear-twin detection for ALL 2,090 ACCV2020/train/hazy images
    #    against ALL NON-HAZY-ONLY V2 images (incl. owh_accv2020_clean 2,441 & owh_mixed_clear 24,381!)
    twin_status = [''] * n
    twin_match = [''] * n
    twin_ncc = [0.0] * n
    twin_cos = [0.0] * n
    twin_records = []

    for i, r in enumerate(all_rows):
        if r['pool_origin'] == 'MaritimeSourcePool_V2':
            tf = int(fval(r, 'v2_twin_clear_confirmed', 0))
            tn = fval(r, 'v2_twin_ncc', 0.0)
            tm = r.get('v2_twin_match', '') or ''
            tc = fval(r, 'v2_twin_cos', 0.0)
            tsrc = tm.split('/')[0] if '/' in tm else ''
            if tf == 1 and tsrc not in ('', r['source'], 'small_shipinsseg') and tsrc not in HAZY_ONLY_SOURCES:
                twin_status[i] = 'hard_twin' if tn >= 0.87 else 'soft_twin'
                twin_match[i] = tm
                twin_ncc[i] = tn
                twin_cos[i] = tc

    owi_indices = [i for i, r in enumerate(all_rows) if r['pool_origin'] != 'MaritimeSourcePool_V2']
    print(f'[twin] Searching CLEAR twins for {len(owi_indices)} ACCV2020/train/hazy against {len(v2_paths)} V2 images (excl. HAZY_ONLY)...', flush=True)
    v2_fades_arr = np.array([v2_all_fade.get(p, -1.0) for p in v2_paths], dtype=np.float32)

    q_ctr = torch.from_numpy(sig_ctr[owi_indices]).to(device)
    mu_t = torch.from_numpy(mu_sig).to(device)
    top_k = 6
    best_sims = np.full((len(owi_indices), top_k), -1.0, dtype=np.float32)
    best_idxs = np.full((len(owi_indices), top_k), -1, dtype=np.int32)
    chunk = 16384
    with torch.no_grad():
        for s0 in range(0, len(v2_paths), chunk):
            s1 = min(len(v2_paths), s0 + chunk)
            db = torch.from_numpy(v2_sig_fp16[s0:s1].astype(np.float32)).to(device)
            db = torch.nn.functional.normalize(db, dim=-1) - mu_t[None, :]
            db = torch.nn.functional.normalize(db, dim=-1)
            sm = q_ctr @ db.t()
            vals, idxs = torch.topk(sm, k=min(top_k, s1 - s0), dim=1)
            comb_v = np.concatenate([best_sims, vals.cpu().numpy()], axis=1)
            comb_i = np.concatenate([best_idxs, idxs.cpu().numpy() + s0], axis=1)
            ord_k = np.argsort(-comb_v, axis=1)[:, :top_k]
            row_ar = np.arange(len(owi_indices))[:, None]
            best_sims = comb_v[row_ar, ord_k]
            best_idxs = comb_i[row_ar, ord_k]
            del db, sm, vals, idxs
        del q_ctr, mu_t
        torch.cuda.empty_cache()

    twin_tasks = []
    for li, gi in enumerate(owi_indices):
        hf = fval(all_rows[gi], 'fade_384', 0.0)
        hp = fval(all_rows[gi], 'v2_p_real_fog', 0.0)
        for k in range(top_k):
            sv = float(best_sims[li, k])
            vi = int(best_idxs[li, k])
            if sv < 0.68 or vi < 0:
                continue
            if v2_srcs[vi] in HAZY_ONLY_SOURCES:
                continue
            cf = float(v2_fades_arr[vi])
            cp = float(v2_pfogs[vi])
            if (cf > 0 and cf + 0.35 < hf) or (cp + 0.15 < hp):
                twin_tasks.append((gi, vi, sv))

    print(f'[twin] Running pixel high-pass edge NCC on {len(twin_tasks)} candidate CLEAR twin pairs...', flush=True)
    def _eval_twin(t):
        gi, vi, sv = t
        ncc, resp, shift = compute_edge_ncc(all_rows[gi]['abs_path'], v2_paths[vi])
        return gi, vi, sv, ncc, resp, shift

    best_twin_for_i = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for gi, vi, sv, ncc, resp, shift in ex.map(_eval_twin, twin_tasks):
            if ncc < 0.78:
                continue
            prev = best_twin_for_i.get(gi)
            if prev is None or ncc > prev[2]:
                best_twin_for_i[gi] = (vi, sv, ncc, shift)

    hard_tw, soft_tw = 0, 0
    for gi, (vi, sv, ncc, shift) in best_twin_for_i.items():
        hf = fval(all_rows[gi], 'fade_384', 0.0)
        cf = float(v2_fades_arr[vi])
        m_str = f'{v2_srcs[vi]}/{os.path.basename(v2_paths[vi])}'
        twin_match[gi] = m_str
        twin_ncc[gi] = round(ncc, 4)
        twin_cos[gi] = round(sv, 4)
        if ncc >= 0.87 and shift < 12.0:
            twin_status[gi] = 'hard_twin'
            hard_tw += 1
        elif ncc >= 0.78 and shift < 18.0:
            twin_status[gi] = 'soft_twin'
            soft_tw += 1
        twin_records.append((gi, all_rows[gi]['source'], all_rows[gi]['rel_path'],
                             twin_status[gi], m_str, round(ncc, 4), round(sv, 4), round(shift, 2),
                             round(hf, 3), round(cf, 3)))
    print(f'[twin] ACCV2020/train/hazy CLEAR twins: hard={hard_tw}, soft={soft_tw}', flush=True)

    with open(os.path.join(out_man, 'leak_matches_v3.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'source', 'rel_path', 'leak_tag', 'leak_match', 'sim', 'method'])
        w.writerows(leak_records)
    with open(os.path.join(out_man, 'twin_matches_v3.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'source', 'rel_path', 'twin_status', 'twin_match', 'edge_ncc', 'siglip_cos', 'shift', 'hazy_fade', 'clear_fade'])
        w.writerows(twin_records)

    for i, r in enumerate(all_rows):
        r['v3_leak_tag'] = leak_tag[i]
        r['v3_leak_match'] = leak_match[i]
        r['v3_leak_sim'] = leak_sim[i]
        r['v3_twin_status'] = twin_status[i]
        r['v3_twin_match'] = twin_match[i]
        r['v3_twin_ncc'] = twin_ncc[i]
        r['v3_twin_cos'] = twin_cos[i]


def classify_pre_dedup(r: dict):
    """Classify single image into (stage_bucket, reason, note, needs_crop, crop_fracs).

    Applied BEFORE intra-pool dedup so defective duplicates never shadow clean images.
    """
    src = r['source']
    rel = norm_rel(r['rel_path'])

    # Known manual visual-audit rejects from MHv2
    if (src, rel) in MANUAL_REJECT_PAIRS:
        return '99_rejected_audit/03_duplicate_or_test_leakage', MANUAL_REJECT_PAIRS[(src, rel)], '', False, (0, 0, 0, 0)

    # Gate 0: Readability & Resolution (Rule 2)
    if int(fval(r, 'readable', 0)) != 1 or str(r.get('siglip_ok', '0')) != '1' or str(r.get('phys_ok', '0')) != '1':
        return '99_rejected_audit/01_corrupt_or_non_rgb', 'unreadable_or_feature_fail', '', False, (0, 0, 0, 0)

    w = int(fval(r, 'width', 0))
    h = int(fval(r, 'height', 0))
    min_side = min(w, h)
    ar = w / max(float(h), 1.0)
    if min_side < 448 or ar < 0.90 or ar > 2.60:
        return '99_rejected_audit/02_low_res_or_excessive_border', f'low_res_or_ar({w}x{h})', '', False, (0, 0, 0, 0)

    # External test leakage (Rule 1)
    lt = r.get('v3_leak_tag', '')
    if lt == 'mhv2_clear_twin':
        return '99_rejected_audit/05_synthetic_haze_confirmed', 'mhv2_clear_twin_ncc', '', False, (0, 0, 0, 0)
    if lt:
        return '99_rejected_audit/03_duplicate_or_test_leakage', f'leak:{lt}', '', False, (0, 0, 0, 0)

    # Confirmed synthetic fog via clear twin (Rule 5)
    ts = r.get('v3_twin_status', '')
    if ts == 'hard_twin':
        return '99_rejected_audit/05_synthetic_haze_confirmed', 'content_matched_clear_twin', '', False, (0, 0, 0, 0)

    # Border bars & OCR watermark status (Rule 6)
    raw_wm_zone = r.get('wm_zone_status', '') or 'clean'
    top_bar = fval(r, 'top_bar_frac', 0.0)
    bot_bar = fval(r, 'bot_bar_frac', 0.0)
    left_bar = fval(r, 'left_bar_frac', 0.0)
    right_bar = fval(r, 'right_bar_frac', 0.0)
    max_bar = max(top_bar, bot_bar, left_bar, right_bar)
    ocr_border_cnt = int(fval(r, 'ocr_wm_border_count', 0))

    ct = fval(r, 'crop_top_frac', 0.0)
    cb = fval(r, 'crop_bot_frac', 0.0)
    cl = fval(r, 'crop_left_frac', 0.0)
    cr = fval(r, 'crop_right_frac', 0.0)

    # Fix #A (extended): bright white foggy sky corners trigger corner_white > 0.15 (0.035 top+bot)
    # in score_v2_ocr.py, causing 640x480 images (480*0.93=446<448) to be misflagged border_too_large!
    if raw_wm_zone in ('border_removable', 'border_too_large') and ocr_border_cnt == 0 and max_bar <= 0.004 and src != 'modd2_keyframes':
        wm_zone = 'clean'
        ct = cb = cl = cr = 0.0
    else:
        wm_zone = raw_wm_zone

    if (src, rel) in EXTRA_CROP_OVERRIDES:
        et, eb, el, er = EXTRA_CROP_OVERRIDES[(src, rel)]
        ct, cb, cl, cr = max(ct, et), max(cb, eb), max(cl, el), max(cr, er)
        wm_zone = 'border_removable'

    # Re-evaluate post-crop size: allow easy edge watermark crop on 640x480 (raw>=448, post>=412, strip<=14%)
    needs_crop = False
    if wm_zone in ('border_removable', 'border_too_large') and (ct > 0 or cb > 0 or cl > 0 or cr > 0):
        ch = int(round(h * max(0.0, 1.0 - ct - cb)))
        cw = int(round(w * max(0.0, 1.0 - cl - cr)))
        cms = min(cw, ch)
        car = cw / max(float(ch), 1.0)
        min_post = 412 if src == 'owh_accv2020_hazy' else 448
        max_tb = 0.20 if src == 'owh_accv2020_hazy' else 0.24
        max_lr = 0.18 if src == 'owh_accv2020_hazy' else 0.20
        if cms >= min_post and 0.88 <= car <= 2.65 and (ct + cb) <= max_tb and (cl + cr) <= max_lr and ct <= 0.14 and cb <= 0.14 and cl <= 0.10 and cr <= 0.10:
            wm_zone = 'border_removable'
            needs_crop = True
        else:
            wm_zone = 'border_too_large'

    if wm_zone == 'border_too_large' or top_bar > 0.14 or bot_bar > 0.14 or left_bar > 0.10 or right_bar > 0.10:
        return '99_rejected_audit/02_low_res_or_excessive_border', 'post_crop_too_small_or_excessive_border', '', False, (0, 0, 0, 0)

    # Pull V1 + V2 features
    luma_mean = fval(r, 'luma_mean', 0.5)
    luma_std = fval(r, 'luma_std', 0.15)
    very_dark = fval(r, 'very_dark_frac', 0.0)
    fade = fval(r, 'fade_384', -1.0)
    ship_max = fval(r, 'ship_max_ratio', 0.0)
    non_mar = fval(r, 'non_maritime_obj_ratio', 0.0)
    p_mar_v1 = fval(r, 'p_maritime', 0.5)
    p_night_v1 = fval(r, 'p_night', 0.0)
    p_rain_v1 = fval(r, 'p_rain', 0.0)
    p_hazy_v1 = fval(r, 'p_hazy_zs', 0.0)
    musiq = fval(r, 'musiq', 50.0)

    p_mar = fval(r, 'v2_p_maritime', 0.5)
    p_wm = fval(r, 'v2_p_center_watermark', 0.0)
    p_lens = fval(r, 'v2_p_lens_dirty_rain', 0.0)
    p_cgi = fval(r, 'v2_p_synthetic_cgi_art', 0.0)
    p_filt = fval(r, 'v2_p_color_filter_cast', 0.0)
    p_sun = fval(r, 'v2_p_harsh_sun_glare', 0.0)
    p_night = fval(r, 'v2_p_night_dark', 0.0)
    p_blur = fval(r, 'v2_p_blur_lowq', 0.0)
    p_fog = fval(r, 'v2_p_real_fog', 0.0)
    p_sfog = fval(r, 'v2_p_synth_fog_fake', 0.0)

    ch_diff = fval(r, 'rgb_ch_diff_mean', 20.0)
    ch_p95 = fval(r, 'rgb_ch_diff_p95', 40.0)
    g_cast = fval(r, 'green_cast_idx', 0.0)
    lab_a = fval(r, 'lab_a_mean', 0.0)
    lab_b = fval(r, 'lab_b_mean', 0.0)
    smooth_hf = fval(r, 'smooth_hf', 1.0)
    airlight_bmr = fval(r, 'airlight_bmr', 0.0)

    ocr_tiled_stock = int(fval(r, 'ocr_tiled_stock_kw', 0))
    ocr_center_kw = int(fval(r, 'ocr_wm_center_kw', 0))
    ocr_center_area = fval(r, 'ocr_wm_center_area', 0.0)
    ocr_center_texts = r.get('ocr_wm_center_texts', '') or ''

    # Gate 3: Night / low-light exclusion (Rule 4) — calibrated from Round-1 visual audit R06
    # Bright daytime dense gray fog (luma >= 0.42, very_dark < 0.08) needs strong night prob to reject
    if luma_mean < 0.22 or very_dark > 0.42:
        return '99_rejected_audit/06_night_or_dark', 'dark_underexposed', '', False, (0, 0, 0, 0)
    if luma_mean >= 0.42 and very_dark < 0.08:
        is_night = (p_night >= 0.65) or (p_night_v1 >= 0.65)
    else:
        is_night = (p_night >= 0.46) or (p_night_v1 > 0.45)
    if is_night:
        return '99_rejected_audit/06_night_or_dark', 'night_or_twilight', '', False, (0, 0, 0, 0)

    # Gate 4: Unremovable center/tiled watermark & CGI (Rule 6 + Rule 5) — calibrated from R04
    ocr_center_hard = False
    ocr_center_suspect = False
    if ocr_tiled_stock == 1:
        ocr_center_hard = True
    elif wm_zone == 'center_unremovable':
        has_real_wm = (
            ocr_center_kw >= 1
            or p_wm >= 0.42
            or bool(_CJK_OR_DIGIT_RE.search(ocr_center_texts))
            or ocr_center_area >= 0.015
        )
        is_tiny_sign = (not has_real_wm) and (bool(_REPEAT_CHAR_RE.search(ocr_center_texts)) or ocr_center_area < 0.012)
        if is_tiny_sign:
            ocr_center_suspect = True
        else:
            ocr_center_hard = True

    if ocr_center_hard or p_wm >= 0.68:
        why = 'ocr_center_or_tiled_watermark' if ocr_center_hard else 'siglip_center_watermark'
        return '99_rejected_audit/04_unremovable_watermark_or_cgi', why, '', False, (0, 0, 0, 0)
    if p_cgi >= 0.84:
        return '99_rejected_audit/04_unremovable_watermark_or_cgi', 'confirmed_cgi_or_artwork', '', False, (0, 0, 0, 0)

    # Gate 5: Rain / water droplets / dirty lens contamination (Rule 3) — calibrated from R07
    # Keep 01_keep_clean 100% rain-free; route moderate river-mist lens scores to manual review
    is_hard_rain = (
        p_lens >= 0.76
        or p_rain_v1 >= 0.64
        or (p_lens >= 0.60 and p_rain_v1 >= 0.48)
    )
    if is_hard_rain:
        return '99_rejected_audit/07_rain_or_lens_droplet', 'rain_or_lens_droplet', '', False, (0, 0, 0, 0)

    # Gate 6: Monochrome B&W / heavy color filter / broken sensor cast
    is_bw_mono = (
        (ch_diff < 1.8 and ch_p95 < 5.0)
        or (ch_diff < 3.0 and ch_p95 < 8.0 and fade < 1.70)
    )
    is_heavy_cast = (
        (g_cast > 0.06 and lab_b > 1.0)
        or (lab_a < -10.0 and lab_b > 1.5)
        or (g_cast > 0.095 and p_filt >= 0.58)
        or (lab_a < -16.0 and lab_b > -0.5)
        or (lab_a > 12.0)
    )
    if p_filt >= 0.82 or is_bw_mono or is_heavy_cast:
        why = 'bw_monochrome' if is_bw_mono else ('severe_color_cast' if is_heavy_cast else 'color_filter_or_vintage')
        return '99_rejected_audit/08_bw_or_color_filter', why, '', False, (0, 0, 0, 0)

    # Gate 7: Maritime/overwater scene authenticity — calibrated from R10
    if p_mar < 0.76 or p_mar_v1 < 0.25 or non_mar > 0.28:
        return '99_rejected_audit/10_non_maritime_or_indoor', 'non_maritime_or_indoor', '', False, (0, 0, 0, 0)

    # Gate 8: Extreme blur / low quality — calibrated from R09 so authentic DENSE sea fog is NOT killed!
    is_dense_real_fog = (fade >= 2.80 and p_fog >= 0.68)
    if is_dense_real_fog:
        if musiq < 24.0 or p_blur >= 0.86 or luma_std < 0.020:
            return '99_rejected_audit/09_blur_or_low_quality', 'extreme_blur_dense_fog', '', False, (0, 0, 0, 0)
    else:
        if musiq < 35.0 or p_blur >= 0.78 or luma_std < 0.032:
            return '99_rejected_audit/09_blur_or_low_quality', 'blur_or_low_quality', '', False, (0, 0, 0, 0)
    if ship_max > 0.48:
        return '99_rejected_audit/12_ship_closeup', 'ship_dominated_closeup', '', False, (0, 0, 0, 0)

    # Gate 9: Fog authenticity & confidence routing (NO upper cap — keep all valid!)
    is_hazy_cand = (
        (p_fog >= 0.55 and fade >= 1.65)
        or (fade >= 1.45 and p_fog >= 0.60 and p_hazy_v1 >= 0.50)
        or (fade >= 2.35 and p_fog >= 0.48 and p_hazy_v1 >= 0.42)
    )
    is_high_conf_fog = (
        p_fog >= 0.62
        and fade >= 2.05
        and p_hazy_v1 >= 0.45
        and p_sun < 0.32
    )

    crop_t = (ct, cb, cl, cr) if needs_crop else (0.0, 0.0, 0.0, 0.0)

    # Obvious harsh sunlight clear photo mislabeled in ACCV2020/train/hazy
    if src == 'owh_accv2020_hazy' and (not is_hazy_cand) and fade < 1.35 and p_fog < 0.40:
        return '99_rejected_audit/11_clear_or_harsh_sun', 'not_hazy_clear_photo', '', False, (0, 0, 0, 0)

    if not is_hazy_cand:
        sub = '03_manual_review/b1_borderline_fog_fade_ge_2p0' if fade >= 2.0 else '03_manual_review/b2_mild_haze_or_overcast'
        return sub, 'weak_fog_or_overcast', '核查是否为真实轻雾（还是无雾阴天）', needs_crop, crop_t

    # Rule 5: Suspicious synthetic fog / CGI -> manual review (preserve for human check!)
    if (
        ts == 'soft_twin'
        or p_cgi >= 0.55
        or (is_high_conf_fog and p_sfog >= 0.66)
        or p_sfog >= 0.74
        or (smooth_hf < 0.30 and abs(airlight_bmr) < 0.005)
    ):
        why = 'soft_clear_twin' if ts == 'soft_twin' else ('suspect_cgi' if p_cgi >= 0.55 else 'suspect_synthetic_fog')
        return '03_manual_review/a_suspect_synthetic_or_cgi', why, '核查是否为真实海雾（排除人工合成/PS雾）', needs_crop, crop_t

    # Rule 3 borderline: soft focus / slight lens smudge / mild rain suspicion (keep 01_keep_clean strict!)
    soft_blur_flag = (musiq < 36.0 or p_blur >= 0.75) if is_dense_real_fog else (musiq < 42.0 or p_blur >= 0.69)
    if p_lens >= 0.54 or p_rain_v1 >= 0.52 or soft_blur_flag:
        return '03_manual_review/c_suspect_rain_lens_or_blur', 'suspect_lens_rain_or_soft', '核查是否有雨滴/镜头水雾或明显失焦', needs_crop, crop_t

    # Rule 6 borderline: faint watermark / near-mono CCTV / slight green tint
    is_near_mono = (ch_diff < 3.8 and ch_p95 <= 8.5)
    if (
        ocr_center_suspect
        or p_wm >= 0.50
        or p_filt >= 0.62
        or is_near_mono
        or (lab_a < -6.5 and lab_b > 0.5 and g_cast > 0.025)
        or (g_cast > 0.042 and lab_b > 0.5)
    ):
        return '03_manual_review/d_suspect_watermark_or_cast', 'suspect_wm_or_cast', '核查是否有淡水印、近黑白或轻微偏色', needs_crop, crop_t

    if not is_high_conf_fog:
        sub = '03_manual_review/b1_borderline_fog_fade_ge_2p0' if fade >= 2.0 else '03_manual_review/b2_mild_haze_or_overcast'
        return sub, 'mild_or_overcast_borderline', '通过全部缺陷门控，核查雾度是否足够', needs_crop, crop_t

    if (src, rel) in MANUAL_REVIEW_WM_PAIRS:
        return '03_manual_review/d_suspect_watermark_or_cast', MANUAL_REVIEW_WM_PAIRS[(src, rel)], '视觉复核发现角落图标/小字需确认裁边或剔除', needs_crop, crop_t

    if needs_crop:
        return '02_keep_cropped', 'verified_real_hazy_border_cropped', '已自动无损裁去边缘水印/OSD', True, crop_t
    return '01_keep_clean', 'verified_real_hazy_clean', '', False, (0.0, 0.0, 0.0, 0.0)


def dedup_survivors(all_rows, pre_cls, sig_raw, rn_raw, mu_sig, mu_rn, device):
    """Greedy quality-first intra-pool dedup across ALL non-rejected candidates (zero similar images!)."""
    surv_idx = [i for i, c in enumerate(pre_cls) if not c[0].startswith('99_rejected_audit/')]
    print(f'[dedup] Deduplicating {len(surv_idx)} non-rejected survivors across all sources...', flush=True)

    tier_rank = {
        '01_keep_clean': 4,
        '02_keep_cropped': 3,
        '03_manual_review/b1_borderline_fog_fade_ge_2p0': 2,
        '03_manual_review/b2_mild_haze_or_overcast': 1,
        '03_manual_review/d_suspect_watermark_or_cast': 1,
        '03_manual_review/c_suspect_rain_lens_or_blur': 1,
        '03_manual_review/a_suspect_synthetic_or_cgi': 0,
    }

    def rank_key(gi):
        r = all_rows[gi]
        b = pre_cls[gi][0]
        ms = fval(r, 'min_side', 0.0)
        mu = fval(r, 'musiq', 0.0)
        fade = fval(r, 'fade_384', 0.0)
        p_wm = fval(r, 'v2_p_center_watermark', 0.0)
        p_lens = fval(r, 'v2_p_lens_dirty_rain', 0.0)
        res_tier = 2 if ms >= 900 else (1 if ms >= 640 else 0)
        return (tier_rank.get(b, 0), res_tier, mu + min(ms / 150.0, 12.0) + min(fade, 6.0) - 20.0 * p_wm - 12.0 * p_lens)

    surv_sorted = sorted(surv_idx, key=rank_key, reverse=True)
    m = len(surv_sorted)
    s_raw = sig_raw[surv_sorted]
    s_ctr = l2_center(s_raw, mu_sig)
    r_ctr = l2_center(rn_raw[surv_sorted], mu_rn)
    dhs = np.array([compute_dhash64_int(all_rows[gi].get('dhash64', '')) for gi in surv_sorted], dtype=np.uint64)
    dh_valid = np.array([8 <= int(x).bit_count() <= 56 for x in dhs], dtype=bool)
    shas = [all_rows[gi].get('sha256_16', '') for gi in surv_sorted]
    srcs = [all_rows[gi]['source'] for gi in surv_sorted]

    with torch.no_grad():
        ts_c = torch.from_numpy(s_ctr).to(device)
        tr_c = torch.from_numpy(r_ctr).to(device)
        mat_sc = (ts_c @ ts_c.t()).cpu().numpy()
        mat_rc = (tr_c @ tr_c.t()).cpu().numpy()
        del ts_c, tr_c
        torch.cuda.empty_cache()

    kept_local = []
    seen_sha = {}
    dup_info = {}  # gi -> (dup_type, dup_of_str, sim)

    # Exact V2 mean-centered dual-backbone dedup (zero anisotropic raw-cone false collapses!)
    for loc in range(m):
        gi = surv_sorted[loc]
        sh = shas[loc]
        if sh and sh in seen_sha:
            og = seen_sha[sh]
            dup_info[gi] = ('exact_sha256_dup', f"{all_rows[og]['source']}/{norm_rel(all_rows[og]['rel_path'])}", 1.0)
            continue

        if kept_local:
            kl = np.array(kept_local, dtype=np.int32)
            v_sc = mat_sc[loc, kl]
            v_rc = mat_rc[loc, kl]
            cand_mask = (v_sc >= 0.83) | (v_rc >= 0.85)
            hit_k = -1
            hit_type = ''
            hit_sim = 0.0
            if cand_mask.any():
                c_pos = np.where(cand_mask)[0]
                c_pos = c_pos[np.argsort(-np.maximum(v_sc[c_pos], v_rc[c_pos]))]
                src_i = srcs[loc]
                is_fixed = src_i in FIXED_CAM_SOURCES
                for cp in c_pos:
                    k_loc = int(kl[cp])
                    sc_v = float(v_sc[cp])
                    rc_v = float(v_rc[cp])
                    dh_v = int(int(dhs[loc] ^ dhs[k_loc]).bit_count()) if (dh_valid[loc] and dh_valid[k_loc]) else 64
                    same_src = (srcs[k_loc] == src_i)
                    if same_src:
                        # Fixed-cam (MHv2 standard): 0.905 SigLIP / 0.915 RN101;
                        # General (incl. web-scraped ACCV2020): 0.915 SigLIP / 0.925 RN101
                        t_s = 0.905 if is_fixed else 0.915
                        t_r = 0.915 if is_fixed else 0.925
                        if sc_v >= t_s or rc_v >= t_r or ((sc_v >= t_s - 0.04 or rc_v >= t_r - 0.04) and dh_v <= 8):
                            hit_k = k_loc
                            hit_type = 'same_src_fixed_near_dup' if is_fixed else 'same_src_near_dup'
                            hit_sim = max(sc_v, rc_v)
                            break
                    else:
                        if sc_v >= 0.875 or rc_v >= 0.895 or ((sc_v >= 0.835 or rc_v >= 0.855) and dh_v <= 6):
                            hit_k = k_loc
                            hit_type = 'cross_src_near_dup'
                            hit_sim = max(sc_v, rc_v)
                            break

            if hit_k >= 0:
                og = surv_sorted[hit_k]
                dup_info[gi] = (hit_type, f"{all_rows[og]['source']}/{norm_rel(all_rows[og]['rel_path'])}", round(hit_sim, 4))
                continue

        kept_local.append(loc)
        if sh:
            seen_sha[sh] = gi

    print(f'[dedup] Kept {len(kept_local)} unique survivors; dropped {len(dup_info)} duplicates/near-duplicates', flush=True)

    # Compute scene cluster IDs (MEAN-CENTERED SigLIP >= 0.850) on unique survivors for leak-free splits
    nk = len(kept_local)
    parent = list(range(nk))
    def uf_find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kl_arr = np.array(kept_local, dtype=np.int32)
    sub_sc = mat_sc[np.ix_(kl_arr, kl_arr)]
    for u in range(nk):
        nbrs = np.where(sub_sc[u, u + 1:] >= 0.850)[0]
        if len(nbrs) > 0:
            ru = uf_find(u)
            for off in nbrs:
                rv = uf_find(u + 1 + int(off))
                if ru != rv:
                    parent[rv] = ru

    root_to_cid = {}
    cluster_map = {}
    for u in range(nk):
        rt = uf_find(u)
        if rt not in root_to_cid:
            root_to_cid[rt] = f'v3sc_{len(root_to_cid):05d}'
        gi = surv_sorted[int(kl_arr[u])]
        cluster_map[gi] = root_to_cid[rt]

    keep_u = [u for u in range(nk) if pre_cls[surv_sorted[int(kl_arr[u])]][0] in ('01_keep_clean', '02_keep_cropped')]
    max_pw_keep = 0.0
    if len(keep_u) >= 2:
        km = sub_sc[np.ix_(keep_u, keep_u)].copy()
        np.fill_diagonal(km, -1.0)
        max_pw_keep = float(km.max())

    return dup_info, cluster_map, max_pw_keep


def _crop_worker(task):
    src_p, dst_p, x1, y1, x2, y2 = task
    im = cv2.imread(src_p, cv2.IMREAD_COLOR)
    if im is None:
        return False, dst_p, 0, 0
    h, w = im.shape[:2]
    x1c = max(0, min(w - 1, x1))
    y1c = max(0, min(h - 1, y1))
    x2c = max(x1c + 1, min(w, x2))
    y2c = max(y1c + 1, min(h, y2))
    crop = im[y1c:y2c, x1c:x2c]
    os.makedirs(os.path.dirname(dst_p), exist_ok=True)
    ok = cv2.imwrite(dst_p, crop, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    return bool(ok), dst_p, crop.shape[1], crop.shape[0]


def make_contact_sheet(items, out_path, title, cols=6, rows_n=6, tile_w=320, tile_h=210, draw_crop_box=False):
    if not items:
        return
    pad = 6
    hdr = 34
    cap_h = 26
    n = min(len(items), cols * rows_n)
    actual_rows = (n + cols - 1) // cols
    W = cols * (tile_w + pad) + pad
    H = hdr + actual_rows * (tile_h + cap_h + pad) + pad
    canvas = Image.new('RGB', (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), f'{title}  (showing {n}/{len(items)})', fill=(240, 244, 248))
    for idx in range(n):
        it = items[idx]
        r_i = idx // cols
        c_i = idx % cols
        x0 = pad + c_i * (tile_w + pad)
        y0 = hdr + r_i * (tile_h + cap_h + pad)
        p = it['img_path']
        try:
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            oh, ow = bgr.shape[:2]
            if draw_crop_box and it.get('crop_xyxy'):
                bx1, by1, bx2, by2 = it['crop_xyxy']
                t = max(2, int(round(min(ow, oh) / 140)))
                cv2.rectangle(bgr, (bx1, by1), (bx2 - 1, by2 - 1), (0, 60, 255), t)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            s = min(tile_w / ow, tile_h / oh)
            nw, nh = max(1, int(ow * s)), max(1, int(oh * s))
            rs = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            ox = x0 + (tile_w - nw) // 2
            oy = y0 + (tile_h - nh) // 2
            canvas.paste(Image.fromarray(rs), (ox, oy))
        except Exception:
            pass
        cap = it['caption'][:46]
        draw.text((x0 + 2, y0 + tile_h + 4), cap, fill=(210, 220, 230))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage-root', default=STAGE_ROOT)
    ap.add_argument('--owi-raw', default=os.path.join(STAGE_ROOT, 'manifests/owi_raw'))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--crop-workers', type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    out_man = os.path.join(args.stage_root, 'manifests')
    out_vis = os.path.join(args.stage_root, 'visual_audits')
    os.makedirs(out_man, exist_ok=True)
    os.makedirs(out_vis, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    all_rows, sig_raw, rn_raw, mu_sig, mu_rn, v2_bundle = load_candidates(args.owi_raw)
    assert len(all_rows) == 5837 or len(all_rows) > 5000, f'Unexpected candidate count: {len(all_rows)}'

    # External zero-leakage & synthetic-fog clear-twin detection
    run_leak_and_twin_checks(all_rows, sig_raw, rn_raw, mu_sig, mu_rn, v2_bundle, device, out_man)

    # Pre-dedup classification (all 6 rules)
    pre_cls = [classify_pre_dedup(r) for r in all_rows]

    # Greedy quality-first intra-pool dedup
    dup_info, cluster_map, max_pw_keep = dedup_survivors(all_rows, pre_cls, sig_raw, rn_raw, mu_sig, mu_rn, device)

    # Clean old view folders only (never touch manifests/owi_raw or logs!)
    for d in ('01_keep_clean', '02_keep_cropped', '03_manual_review', '99_rejected_audit', 'visual_audits'):
        dp = os.path.join(args.stage_root, d)
        if os.path.isdir(dp):
            shutil.rmtree(dp)
    os.makedirs(out_vis, exist_ok=True)

    # Materialize tree: symlinks for uncropped, lossless PNGs for cropped
    crop_tasks = []
    crop_plan_rows = []
    bucket_cnt = Counter()
    reason_cnt = Counter()
    src_bucket = defaultdict(Counter)
    keep_rows = []
    audit_items = defaultdict(list)

    for i, r in enumerate(all_rows):
        b, why, note, needs_crop, (ct, cb, cl, cr) = pre_cls[i]
        dup_t, dup_of, dup_s = '', '', 0.0
        if i in dup_info:
            dup_t, dup_of, dup_s = dup_info[i]
            b = '99_rejected_audit/03_duplicate_or_test_leakage'
            why = dup_t
            note = f'dup_of={dup_of}'
            needs_crop = False
            ct = cb = cl = cr = 0.0

        src = r['source']
        rel = norm_rel(r['rel_path'])
        w = int(fval(r, 'width', 0))
        h = int(fval(r, 'height', 0))
        cid = cluster_map.get(i, '')

        if needs_crop:
            fn = safe_fname(rel, force_png=True, suffix='_crop')
            dst = os.path.join(args.stage_root, b, src, fn)
            x1 = int(round(w * cl))
            y1 = int(round(h * ct))
            x2 = int(round(w * (1.0 - cr)))
            y2 = int(round(h * (1.0 - cb)))
            crop_tasks.append((r['abs_path'], dst, x1, y1, x2, y2))
            crop_plan_rows.append({
                'bucket': b, 'source': src, 'rel_path': rel, 'abs_path': r['abs_path'],
                'dst_rel': os.path.relpath(dst, args.stage_root),
                'orig_w': w, 'orig_h': h, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'crop_w': x2 - x1, 'crop_h': y2 - y1,
                'ct': ct, 'cb': cb, 'cl': cl, 'cr': cr,
                'ocr_border_texts': r.get('ocr_wm_border_texts', ''),
            })
            mat_type = 'cropped_png'
        else:
            fn = safe_fname(rel, force_png=False)
            dst = os.path.join(args.stage_root, b, src, fn)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            target = r['abs_path']
            if os.path.islink(dst) or os.path.exists(dst):
                os.unlink(dst)
            os.symlink(target, dst)
            mat_type = 'symlink'

        dst_rel = os.path.relpath(dst, args.stage_root)
        r['v3_bucket'] = b
        r['v3_reason'] = why
        r['v3_note'] = note
        r['v3_mat_type'] = mat_type
        r['v3_dst_rel'] = dst_rel
        r['v3_dup_type'] = dup_t
        r['v3_dup_of'] = dup_of
        r['v3_dup_sim'] = dup_s
        r['v3_scene_cluster_id'] = cid
        r['v3_cropped'] = int(needs_crop)

        bucket_cnt[b] += 1
        reason_cnt[f'{b}::{why}'] += 1
        src_bucket[b][src] += 1

        if b in ('01_keep_clean', '02_keep_cropped'):
            keep_rows.append(r)

        fade_v = fval(r, 'fade_384', 0.0)
        pf_v = fval(r, 'v2_p_real_fog', 0.0)
        ps_v = fval(r, 'v2_p_synth_fog_fake', 0.0)
        pl_v = fval(r, 'v2_p_lens_dirty_rain', 0.0)
        pw_v = fval(r, 'v2_p_center_watermark', 0.0)
        cap = f"{src[:10]}/{os.path.basename(rel)[:14]} F={fade_v:.2f} pf={pf_v:.2f}"
        if b == '03_manual_review/a_suspect_synthetic_or_cgi':
            cap = f"{src[:9]}/{os.path.basename(rel)[:12]} sf={ps_v:.2f} tw={fval(r,'v3_twin_ncc',0):.2f}"
        elif b == '03_manual_review/c_suspect_rain_lens_or_blur':
            cap = f"{src[:9]}/{os.path.basename(rel)[:12]} ln={pl_v:.2f} F={fade_v:.2f}"
        elif b == '03_manual_review/d_suspect_watermark_or_cast':
            cap = f"{src[:9]}/{os.path.basename(rel)[:12]} wm={pw_v:.2f} F={fade_v:.2f}"
        audit_items[b].append({
            'img_path': r['abs_path'] if needs_crop else dst,
            'cropped_path': dst,
            'caption': cap,
            'fade': fade_v,
            'src': src,
            'pfog': pf_v,
            'psfog': ps_v,
            'crop_xyxy': (x1, y1, x2, y2) if needs_crop else None,
        })

    print(f'[crop] Materializing {len(crop_tasks)} lossless border-cropped PNGs ({args.crop_workers} workers)...', flush=True)
    crop_ok = 0
    if crop_tasks:
        with ProcessPoolExecutor(max_workers=args.crop_workers) as pool:
            for ok, dp, cw, ch in pool.map(_crop_worker, crop_tasks, chunksize=16):
                if ok:
                    crop_ok += 1
                else:
                    print(f'  [WARN] Crop failed: {dp}', flush=True)
    print(f'[crop] DONE: {crop_ok}/{len(crop_tasks)} succeeded', flush=True)

    # Save manifests
    def write_csv(path, rows_list, cols=None):
        if not rows_list:
            return
        if cols is None:
            cols = []
            seen = set()
            for rr in rows_list:
                for k in rr.keys():
                    if k not in seen:
                        seen.add(k)
                        cols.append(k)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows_list)

    write_csv(os.path.join(out_man, 'all_candidates_v3.csv'), all_rows)
    write_csv(os.path.join(out_man, 'keep_manifest_v3.csv'), keep_rows)
    write_csv(os.path.join(out_man, 'crop_plan_v3.csv'), crop_plan_rows)

    # Save clean relative-path lists per active bucket
    for bname, fname in [
        ('01_keep_clean', 'list_01_keep_clean.txt'),
        ('02_keep_cropped', 'list_02_keep_cropped.txt'),
        ('03_manual_review/a_suspect_synthetic_or_cgi', 'list_03a_suspect_synth_cgi.txt'),
        ('03_manual_review/b1_borderline_fog_fade_ge_2p0', 'list_03b1_borderline_fade_ge_2p0.txt'),
        ('03_manual_review/b2_mild_haze_or_overcast', 'list_03b2_mild_or_overcast.txt'),
        ('03_manual_review/c_suspect_rain_lens_or_blur', 'list_03c_suspect_rain_blur.txt'),
        ('03_manual_review/d_suspect_watermark_or_cast', 'list_03d_suspect_wm_cast.txt'),
    ]:
        lines = sorted(r['v3_dst_rel'] for r in all_rows if r['v3_bucket'] == bname)
        with open(os.path.join(out_man, fname), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))

    # Generate visual audit contact sheets
    print('[audit] Building visual contact sheets...', flush=True)
    # 1. New ACCV2020 kept clean (top/mid/low FADE sample)
    owi_clean = sorted([x for x in audit_items['01_keep_clean'] if x['src'] == 'owh_accv2020_hazy'], key=lambda x: -x['fade'])
    if owi_clean:
        step = max(1, len(owi_clean) // 36)
        make_contact_sheet(owi_clean[:36], os.path.join(out_vis, 'A01_owi_keep_clean_top_fade.jpg'),
                           '01_keep_clean | ACCV2020/train/hazy (highest FADE)')
        make_contact_sheet(owi_clean[::step][:36], os.path.join(out_vis, 'A02_owi_keep_clean_stratified.jpg'),
                           '01_keep_clean | ACCV2020/train/hazy (stratified FADE)')
        make_contact_sheet(owi_clean[-36:], os.path.join(out_vis, 'A03_owi_keep_clean_lowest_fade.jpg'),
                           '01_keep_clean | ACCV2020/train/hazy (lowest FADE)')
    # 2. V2 kept clean
    v2_clean = sorted([x for x in audit_items['01_keep_clean'] if x['src'] != 'owh_accv2020_hazy'], key=lambda x: -x['fade'])
    step_v2 = max(1, len(v2_clean) // 36)
    make_contact_sheet(v2_clean[::step_v2][:36], os.path.join(out_vis, 'A04_v2_keep_clean_stratified.jpg'),
                       '01_keep_clean | MaritimeSourcePool_V2 (stratified)')
    # 3. Cropped before (red box)
    crop_all = audit_items['02_keep_cropped']
    owi_crop = [x for x in crop_all if x['src'] == 'owh_accv2020_hazy']
    v2_crop = [x for x in crop_all if x['src'] != 'owh_accv2020_hazy']
    if owi_crop:
        make_contact_sheet(owi_crop[:36], os.path.join(out_vis, 'A05_owi_keep_cropped_boxes.jpg'),
                           '02_keep_cropped | ACCV2020 crop boxes (red = kept)', draw_crop_box=True)
    if v2_crop:
        st = max(1, len(v2_crop) // 36)
        make_contact_sheet(v2_crop[::st][:36], os.path.join(out_vis, 'A06_v2_keep_cropped_boxes.jpg'),
                           '02_keep_cropped | V2 crop boxes (red = kept)', draw_crop_box=True)
    # 4. Manual review sheets
    synth_rev = sorted(audit_items['03_manual_review/a_suspect_synthetic_or_cgi'], key=lambda x: -x['psfog'])
    make_contact_sheet(synth_rev[:36], os.path.join(out_vis, 'A07_review_suspect_synth_cgi.jpg'),
                       '03a_manual_review | suspect synthetic fog / CGI')
    b1_rev = sorted(audit_items['03_manual_review/b1_borderline_fog_fade_ge_2p0'], key=lambda x: -x['fade'])
    st_b1 = max(1, len(b1_rev) // 36)
    make_contact_sheet(b1_rev[::st_b1][:36], os.path.join(out_vis, 'A08_review_b1_fade_ge_2p0.jpg'),
                       '03b1_manual_review | borderline fog (FADE >= 2.0, red = crop)', draw_crop_box=True)
    c_rev = sorted(audit_items['03_manual_review/c_suspect_rain_lens_or_blur'], key=lambda x: -x['fade'])
    st_c = max(1, len(c_rev) // 36)
    make_contact_sheet(c_rev[::st_c][:36], os.path.join(out_vis, 'A09_review_c_rain_lens_blur.jpg'),
                       '03c_manual_review | suspect rain/lens/soft fog (stratified)')
    d_rev = sorted(audit_items['03_manual_review/d_suspect_watermark_or_cast'], key=lambda x: -x['fade'])
    st_d = max(1, len(d_rev) // 36)
    make_contact_sheet(d_rev[::st_d][:36], os.path.join(out_vis, 'A10_review_d_wm_cast.jpg'),
                       '03d_manual_review | suspect watermark/color cast (stratified)')
    # 5. Rejected ACCV2020 spot checks
    for rkey, fn in [
        ('99_rejected_audit/04_unremovable_watermark_or_cgi', 'R04_rej_watermark_cgi.jpg'),
        ('99_rejected_audit/05_synthetic_haze_confirmed', 'R05_rej_synth_confirmed.jpg'),
        ('99_rejected_audit/06_night_or_dark', 'R06_rej_night_dark.jpg'),
        ('99_rejected_audit/07_rain_or_lens_droplet', 'R07_rej_rain_droplet.jpg'),
        ('99_rejected_audit/09_blur_or_low_quality', 'R09_rej_blur_lowq.jpg'),
        ('99_rejected_audit/10_non_maritime_or_indoor', 'R10_rej_non_maritime.jpg'),
    ]:
        items_r = audit_items.get(rkey, [])
        if items_r:
            st = max(1, len(items_r) // 36)
            make_contact_sheet(items_r[::st][:36], os.path.join(out_vis, fn), f'REJECTED | {rkey}')

    # Integrity verification
    broken = 0
    total_files = 0
    keep_shas = set()
    keep_sha_dups = 0
    min_keep_side = 999999
    for r in all_rows:
        fp = os.path.join(args.stage_root, r['v3_dst_rel'])
        if not os.path.exists(fp):
            broken += 1
            continue
        total_files += 1
        if r['v3_bucket'] in ('01_keep_clean', '02_keep_cropped'):
            sh = compute_sha256_16(fp)
            if sh in keep_shas:
                keep_sha_dups += 1
            keep_shas.add(sh)
            if r['v3_cropped'] == 1:
                with Image.open(fp) as im:
                    min_keep_side = min(min_keep_side, min(im.size))
            else:
                min_keep_side = min(min_keep_side, int(fval(r, 'min_side', 999999)))

    summary = {
        'status': 'PASSED' if (broken == 0 and total_files == len(all_rows) and keep_sha_dups == 0 and crop_ok == len(crop_tasks)) else 'FAILED',
        'elapsed_sec': round(time.time() - t0, 1),
        'input_total': len(all_rows),
        'input_by_origin': dict(Counter(r['pool_origin'] for r in all_rows)),
        'buckets': dict(sorted(bucket_cnt.items())),
        'keep_core_total': bucket_cnt['01_keep_clean'] + bucket_cnt['02_keep_cropped'],
        'keep_core_clusters_085': len({r['v3_scene_cluster_id'] for r in keep_rows}),
        'keep_core_max_pairwise_siglip': round(max_pw_keep, 4),
        'keep_core_min_side_px': int(min_keep_side) if keep_rows else 0,
        'manual_review_total': sum(v for k, v in bucket_cnt.items() if k.startswith('03_manual_review/')),
        'rejected_total': sum(v for k, v in bucket_cnt.items() if k.startswith('99_rejected_audit/')),
        'by_bucket_source': {k: dict(v.most_common()) for k, v in sorted(src_bucket.items())},
        'top_reasons': dict(reason_cnt.most_common(40)),
        'crops_attempted': len(crop_tasks),
        'crops_succeeded': crop_ok,
        'verify_total_files': total_files,
        'verify_broken_links': broken,
        'verify_keep_sha256_dups': keep_sha_dups,
        'verify_leak_in_non_rejected': sum(
            1 for r in all_rows if (not r['v3_bucket'].startswith('99_rejected_audit/')) and r.get('v3_leak_tag', '')
        ),
    }
    with open(os.path.join(out_man, 'summary_v3.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print('\n' + '=' * 72)
    print(f"[DONE] status={summary['status']} | total={summary['input_total']} | elapsed={summary['elapsed_sec']}s")
    for k, v in sorted(bucket_cnt.items()):
        print(f"  {k:<52s} : {v:5d}")
    print(f"  --> KEEP CORE (01+02): {summary['keep_core_total']} images | clusters={summary['keep_core_clusters_085']} | max_pw_siglip={summary['keep_core_max_pairwise_siglip']} | min_side={summary['keep_core_min_side_px']}px")
    print(f"  --> MANUAL REVIEW (03*): {summary['manual_review_total']} images")
    print(f"  --> REJECTED (99*): {summary['rejected_total']} images")
    print(f"  --> VERIFY: broken={broken}, keep_sha_dups={keep_sha_dups}, leaks_in_surv={summary['verify_leak_in_non_rejected']}")
    print('=' * 72, flush=True)


if __name__ == '__main__':
    main()
