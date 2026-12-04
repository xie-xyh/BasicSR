#!/usr/bin/env python3
"""V2 Content-Based Synthetic-Fog Forensic Twin Detector + Zero-Leakage + Strict Dual-Backbone Dedup.

Performs 4 major tasks without relying on filenames:
  1. Merges V1 audit CSV (92,501 rows + CLIP-RN101 embeddings) with V2 SigLIP-SO400M-384 scores/embeddings
     and V2 objective physics/border/color-cast/glare/blur-asymmetry features.
  2. Content-Based Synthetic-Fog Twin Detection:
       For every hazy candidate across the entire 92,501 pool, searches all 92,501 raw images using
       mean-centered CLIP-RN101 + SigLIP-384 embeddings for noticeably clearer structural twins, then
       verifies pixel-level high-pass edge Normalized Cross-Correlation (edge_ncc) and phase-correlation
       shift. Confirmed cross-source (or frozen-foreground same-source) clear twins are flagged
       `twin_clear_confirmed = 1` strictly from visual content (zero filename reliance!).
  3. Zero Test-Set Leakage Check against OWH/real-test, OWH official test splits, OWI/val, and OWI/train
     using BOTH mean-centered SigLIP-384 and mean-centered CLIP-RN101 + guarded dHash.
  4. Strict Quality-First Near-Duplicate Clustering ("近似/重复图像只保留一张") + Scene Cluster IDs
     (`scene_cluster_id` at stricter scene-grouping radius to prevent future train/val/test leakage!).
"""
import argparse
import csv
import glob
import json
import os
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoProcessor

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

# Fixed-camera / video-stream sources where consecutive frames differ only by small boat/cloud motion
FIXED_OR_VIDEO_SOURCES = {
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


class RefSiglipDS(Dataset):
    def __init__(self, items, processor):
        self.items = items
        self.processor = processor

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        tag, p = self.items[idx]
        try:
            bgr = cv2.imread(p)
            if bgr is None:
                return idx, 0, torch.zeros((3, 384, 384), dtype=torch.float32)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pv = self.processor(images=Image.fromarray(rgb), return_tensors='pt')['pixel_values'].squeeze(0)
            return idx, 1, pv
        except Exception:
            return idx, 0, torch.zeros((3, 384, 384), dtype=torch.float32)


def build_ref_siglip_embeddings(ref_meta, model_dir, cache_path, device):
    if os.path.isfile(cache_path):
        embs = np.load(cache_path)
        if len(embs) == len(ref_meta):
            print(f'[ref_siglip] Loaded cached {len(embs)} ref SigLIP embeddings', flush=True)
            return embs

    print(f'[ref_siglip] Computing SigLIP-384 embeddings for {len(ref_meta)} reference exclusion images...', flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.float16).to(device).eval()
    items = [(m['tag'], m['path']) for m in ref_meta]
    ds = RefSiglipDS(items, processor)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=6, pin_memory=True)
    out = np.zeros((len(ref_meta), 1152), dtype=np.float16)
    with torch.no_grad():
        for idxs, oks, pvs in dl:
            with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                feats = model.get_image_features(pixel_values=pvs.to(device, non_blocking=True))
            feats = F.normalize(feats.float(), dim=-1).cpu().numpy().astype(np.float16)
            for k, gi in enumerate(idxs.tolist()):
                if oks[k].item() == 1:
                    out[gi] = feats[k]
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    np.save(cache_path, out)
    del model
    torch.cuda.empty_cache()
    print(f'[ref_siglip] Saved {len(out)} ref SigLIP embeddings -> {cache_path} ({time.time()-t0:.1f}s)', flush=True)
    return out


def load_v1_rn101(v1_pool_root: str):
    """Load V1 merged rows + aligned 512d CLIP-RN101 embeddings."""
    scores_dir = os.path.join(v1_pool_root, 'manifests/scores')
    csvs = sorted(glob.glob(os.path.join(scores_dir, '*.csv')))
    abs_to_emb = {}
    for cp in csvs:
        stem = os.path.basename(cp)[:-4]
        ep = os.path.join(scores_dir, stem + '_rn101.npy')
        if not os.path.exists(ep):
            continue
        with open(cp, 'r', encoding='utf-8') as f:
            rr = list(csv.DictReader(f))
        ee = np.load(ep)
        assert len(rr) == len(ee)
        for r, e in zip(rr, ee):
            abs_to_emb[r['abs_path']] = e

    audit_csv = os.path.join(v1_pool_root, 'manifests/all_images_audit.csv')
    with open(audit_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    embs = np.zeros((len(rows), 512), dtype=np.float16)
    for i, r in enumerate(rows):
        e = abs_to_emb.get(r['abs_path'])
        if e is not None:
            embs[i] = e
    print(f'[load_v1] Loaded {len(rows)} rows and {len(abs_to_emb)} RN101 embeddings', flush=True)
    return rows, embs


def load_v2_siglip(siglip_dir: str, rows: list):
    csvs = sorted(glob.glob(os.path.join(siglip_dir, 'siglip_s*of*.csv')))
    abs_to_row = {}
    abs_to_emb = {}
    for cp in csvs:
        ep = cp[:-4] + '_emb.npy'
        with open(cp, 'r', encoding='utf-8') as f:
            rr = list(csv.DictReader(f))
        ee = np.load(ep)
        assert len(rr) == len(ee)
        for r, e in zip(rr, ee):
            abs_to_row[r['abs_path']] = r
            abs_to_emb[r['abs_path']] = e

    sig_embs = np.zeros((len(rows), 1152), dtype=np.float16)
    has_sig = np.zeros(len(rows), dtype=bool)
    sig_keys = [k for k in next(iter(abs_to_row.values())).keys() if k not in ('source', 'rel_path', 'abs_path')] if abs_to_row else []
    for i, r in enumerate(rows):
        sr = abs_to_row.get(r['abs_path'])
        if sr is not None and str(sr.get('siglip_ok', '0')) == '1':
            for k in sig_keys:
                r[k] = sr[k]
            sig_embs[i] = abs_to_emb[r['abs_path']]
            has_sig[i] = True
        else:
            for k in sig_keys:
                r[k] = ''
    print(f'[load_siglip] Attached SigLIP-384 features to {int(has_sig.sum())}/{len(rows)} rows', flush=True)
    return sig_embs, has_sig


def load_v2_physics(phys_csv: str, rows: list):
    with open(phys_csv, 'r', encoding='utf-8') as f:
        pr = list(csv.DictReader(f))
    pmap = {r['abs_path']: r for r in pr}
    pkeys = [k for k in pr[0].keys() if k not in ('source', 'rel_path', 'abs_path')] if pr else []
    hit = 0
    for r in rows:
        p = pmap.get(r['abs_path'])
        if p is not None and str(p.get('phys_ok', '0')) == '1':
            for k in pkeys:
                r[k] = p[k]
            hit += 1
        else:
            for k in pkeys:
                r[k] = ''
    print(f'[load_physics] Attached V2 physics features to {hit}/{len(rows)} rows', flush=True)


def fval(row, k, default=0.0):
    v = row.get(k, '')
    if v == '' or v is None:
        return default
    try:
        return float(v)
    except Exception:
        return default


def compute_edge_ncc(path_a: str, path_b: str):
    """Pixel-level structural verification between a hazy candidate and a clearer twin."""
    try:
        ia = cv2.imread(path_a, cv2.IMREAD_GRAYSCALE)
        ib = cv2.imread(path_b, cv2.IMREAD_GRAYSCALE)
        if ia is None or ib is None:
            return 0.0, 0.0, 99.0
        ga = cv2.resize(ia, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        gb = cv2.resize(ib, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ha = ga - cv2.GaussianBlur(ga, (15, 15), 3.0)
        hb = gb - cv2.GaussianBlur(gb, (15, 15), 3.0)
        sa = float(ha.std())
        sb = float(hb.std())
        if sa < 1e-4 or sb < 1e-4:
            return 0.0, 0.0, 99.0
        ncc = float(np.mean(((ha - ha.mean()) / sa) * ((hb - hb.mean()) / sb)))
        (dx, dy), resp = cv2.phaseCorrelate(hb, ha)
        shift = float(np.hypot(dx, dy))
        return ncc, float(resp), shift
    except Exception:
        return 0.0, 0.0, 99.0


def quality_rank_key_v2(row):
    """Quality-first ranking for greedy deduplication: prefer clean, defect-free, high-res, high-MUSIQ."""
    readable = 1 if str(row.get('readable')) == '1' else 0
    if not readable:
        return (0, 0, 0, 0.0)
    ms = fval(row, 'min_side', 0.0)
    mu = fval(row, 'musiq', 0.0)
    sh = fval(row, 'top20_sharpness', 0.0)
    p_wm = fval(row, 'v2_p_center_watermark', 0.0)
    p_cgi = fval(row, 'v2_p_synthetic_cgi_art', 0.0)
    p_lens = fval(row, 'v2_p_lens_dirty_rain', 0.0)
    max_bar = max(fval(row, 'top_bar_frac', 0.0), fval(row, 'bot_bar_frac', 0.0),
                  fval(row, 'left_bar_frac', 0.0), fval(row, 'right_bar_frac', 0.0))
    defect_free = 1 if (p_wm < 0.45 and p_cgi < 0.45 and p_lens < 0.50 and max_bar < 0.02) else 0
    res_tier = 2 if ms >= 900 else (1 if ms >= 640 else 0)
    score = mu + min(ms / 120.0, 14.0) + min(sh * 50.0, 5.0) - 25.0 * p_wm - 15.0 * p_lens - 20.0 * p_cgi
    return (1, defect_free, res_tier, score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v1-pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool')
    ap.add_argument('--v2-pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2')
    ap.add_argument('--siglip-model-dir', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/siglip_so400m_384')
    # Leakage thresholds
    ap.add_argument('--leak-rn101', type=float, default=0.935)
    ap.add_argument('--leak-siglip', type=float, default=0.915)
    # Strict V2 near-duplicate thresholds (visually calibrated on SigLIP-384 + CLIP-RN101 pair plates)
    ap.add_argument('--within-fixed-rn101', type=float, default=0.915)
    ap.add_argument('--within-fixed-siglip', type=float, default=0.915)
    ap.add_argument('--within-gen-rn101', type=float, default=0.945)
    ap.add_argument('--within-gen-siglip', type=float, default=0.948)
    ap.add_argument('--cross-rn101', type=float, default=0.895)
    ap.add_argument('--cross-siglip', type=float, default=0.875)
    ap.add_argument('--combo-dhash', type=int, default=8)
    ap.add_argument('--reuse-twins-csv', default='', help='Optional existing v2_merged_dedup.csv to reuse pixel-verified twin columns')
    # Scene-cluster radius for downstream zero-leakage train/val/test splitting
    ap.add_argument('--scene-cluster-siglip', type=float, default=0.860)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    man_v2 = os.path.join(args.v2_pool_root, 'manifests')
    os.makedirs(man_v2, exist_ok=True)

    # 1. Load & merge V1 + V2 SigLIP + V2 Physics
    rows, rn_embs = load_v1_rn101(args.v1_pool_root)
    sig_embs, has_sig = load_v2_siglip(os.path.join(man_v2, 'siglip_shards'), rows)
    load_v2_physics(os.path.join(man_v2, 'v2_physics.csv'), rows)
    n = len(rows)

    # Mean-center RN101 (all readable) and SigLIP (all eligible) to eliminate maritime domain cone anisotropy
    valid_rn = np.array([str(r.get('readable')) == '1' for r in rows], dtype=bool)
    mu_rn = rn_embs[valid_rn].astype(np.float32).mean(axis=0, keepdims=True)
    rn_cen = rn_embs.astype(np.float32) - mu_rn
    rn_cen /= (np.linalg.norm(rn_cen, axis=1, keepdims=True) + 1e-8)

    mu_sig = sig_embs[has_sig].astype(np.float32).mean(axis=0, keepdims=True)
    sig_cen = np.zeros((n, 1152), dtype=np.float32)
    sc_sub = sig_embs[has_sig].astype(np.float32) - mu_sig
    sc_sub /= (np.linalg.norm(sc_sub, axis=1, keepdims=True) + 1e-8)
    sig_cen[has_sig] = sc_sub

    # =========================================================================
    # 2. Content-Based Synthetic-Fog Forensic Twin Detection (NO filename check)
    # =========================================================================
    twin_confirmed = [0] * n
    twin_same_cam = [0] * n
    twin_match_path = [''] * n
    twin_ncc = [0.0] * n
    twin_cos = [0.0] * n

    if args.reuse_twins_csv and os.path.isfile(args.reuse_twins_csv):
        print(f'[twin] Reusing pixel-verified twin columns from {args.reuse_twins_csv}', flush=True)
        with open(args.reuse_twins_csv, 'r', encoding='utf-8') as f:
            tmap = {r['abs_path']: r for r in csv.DictReader(f)}
        for i, r in enumerate(rows):
            tr = tmap.get(r['abs_path'])
            if tr:
                twin_confirmed[i] = int(fval(tr, 'v2_twin_clear_confirmed', 0))
                twin_same_cam[i] = int(fval(tr, 'v2_twin_same_cam_diag', 0))
                twin_match_path[i] = tr.get('v2_twin_match', '')
                twin_ncc[i] = round(fval(tr, 'v2_twin_ncc', 0.0), 4)
                twin_cos[i] = round(fval(tr, 'v2_twin_cos', 0.0), 4)
        print(f'[twin] Reused confirmed={sum(twin_confirmed)}, same_cam={sum(twin_same_cam)}', flush=True)
    else:
        print('[twin] Running content-based synthetic-fog twin search across all 92,501 images...', flush=True)
        t_tw = time.time()
        fades = np.array([fval(r, 'fade_384', -1.0) for r in rows], dtype=np.float32)
        hazy_cands = [
            i for i in range(n)
            if has_sig[i] and (
                fades[i] >= 1.35
                or fval(rows[i], 'v2_p_real_fog', 0.0) >= 0.30
                or fval(rows[i], 'p_hazy_zs', 0.0) >= 0.38
                or rows[i]['source'] in {'foggy_shipinsseg_realfog', 'owh_accv2020_natural_test', 'ots_sea_real'}
            )
        ]
        print(f'[twin] Hazy candidates to verify against full 92,501 pool: {len(hazy_cands)}', flush=True)

        clear_pool_idx = np.array([i for i in range(n) if valid_rn[i] and 0.0 <= fades[i] <= 2.20], dtype=np.int64)
        rn_clear_gpu = torch.from_numpy(rn_cen[clear_pool_idx]).to(device)
        clear_sig_mask = has_sig[clear_pool_idx]
        clear_sig_idx = clear_pool_idx[clear_sig_mask]
        sig_clear_gpu = torch.from_numpy(sig_cen[clear_sig_idx]).to(device)

        cand_pairs = defaultdict(list)
        bs = 1024
        with torch.no_grad():
            for s in range(0, len(hazy_cands), bs):
                batch_g = hazy_cands[s:s + bs]
                q_rn = torch.from_numpy(rn_cen[batch_g]).to(device)
                sim_rn = q_rn @ rn_clear_gpu.t()
                tv_rn, ti_rn = torch.topk(sim_rn, k=5, dim=1)
                tv_rn, ti_rn = tv_rn.cpu().numpy(), ti_rn.cpu().numpy()

                q_sig = torch.from_numpy(sig_cen[batch_g]).to(device)
                sim_sig = q_sig @ sig_clear_gpu.t()
                tv_sig, ti_sig = torch.topk(sim_sig, k=5, dim=1)
                tv_sig, ti_sig = tv_sig.cpu().numpy(), ti_sig.cpu().numpy()

                for loc, gi in enumerate(batch_g):
                    f_i = fades[gi]
                    sha_i = rows[gi].get('sha256_16', '')
                    seen_j = {}
                    for k in range(5):
                        sv = float(tv_rn[loc, k])
                        if sv >= 0.68:
                            gj = int(clear_pool_idx[ti_rn[loc, k]])
                            if gj != gi and rows[gj].get('sha256_16', '') != sha_i and fades[gj] <= f_i - 0.45:
                                seen_j[gj] = max(seen_j.get(gj, 0.0), sv)
                        sv2 = float(tv_sig[loc, k])
                        if sv2 >= 0.66:
                            gj2 = int(clear_sig_idx[ti_sig[loc, k]])
                            if gj2 != gi and rows[gj2].get('sha256_16', '') != sha_i and fades[gj2] <= f_i - 0.45:
                                seen_j[gj2] = max(seen_j.get(gj2, 0.0), sv2)
                    if seen_j:
                        cand_pairs[gi] = sorted(seen_j.items(), key=lambda x: -x[1])[:3]

        del rn_clear_gpu, sig_clear_gpu
        torch.cuda.empty_cache()

        print(f'[twin] Running pixel-level high-pass NCC verification on {len(cand_pairs)} candidate hazy images...', flush=True)
        n_cross_conf, n_same_conf, n_same_cam = 0, 0, 0
        for gi, neighs in cand_pairs.items():
            p_i = rows[gi]['abs_path']
            src_i = rows[gi]['source']
            best_ncc = 0.0
            best_j = -1
            best_cos = 0.0
            best_shift = 99.0
            for gj, sv in neighs:
                ncc, resp, shift = compute_edge_ncc(p_i, rows[gj]['abs_path'])
                if ncc > best_ncc:
                    best_ncc, best_j, best_cos, best_shift = ncc, gj, sv, shift
            if best_j >= 0:
                same_src = (src_i == rows[best_j]['source'])
                if (not same_src) and best_ncc >= 0.48 and best_shift <= 4.0:
                    twin_confirmed[gi] = 1
                    twin_match_path[gi] = f"{rows[best_j]['source']}/{rows[best_j]['rel_path']}"
                    twin_ncc[gi] = round(best_ncc, 4)
                    twin_cos[gi] = round(best_cos, 4)
                    n_cross_conf += 1
                elif same_src and best_ncc >= 0.86 and best_shift <= 2.0:
                    twin_confirmed[gi] = 1
                    twin_match_path[gi] = f"{rows[best_j]['source']}/{rows[best_j]['rel_path']}"
                    twin_ncc[gi] = round(best_ncc, 4)
                    twin_cos[gi] = round(best_cos, 4)
                    n_same_conf += 1
                elif same_src and best_ncc >= 0.60:
                    twin_same_cam[gi] = 1
                    twin_ncc[gi] = round(best_ncc, 4)
                    twin_cos[gi] = round(best_cos, 4)
                    n_same_cam += 1

        print(f'[twin] DONE ({time.time()-t_tw:.1f}s) | cross_src_synth_twins={n_cross_conf}, same_src_frozen_twins={n_same_conf}, same_cam_clear_diag={n_same_cam}', flush=True)

    # =========================================================================
    # 3. Zero Test-Set Leakage Check (Dual-Backbone SigLIP + RN101 + Guarded dHash)
    # =========================================================================
    ref_meta_p = os.path.join(args.v1_pool_root, 'manifests/ref_cache/ref_meta.json')
    ref_rn_p = os.path.join(args.v1_pool_root, 'manifests/ref_cache/ref_rn101.npy')
    with open(ref_meta_p, 'r', encoding='utf-8') as f:
        ref_meta = json.load(f)
    ref_rn = np.load(ref_rn_p).astype(np.float32) - mu_rn
    ref_rn /= (np.linalg.norm(ref_rn, axis=1, keepdims=True) + 1e-8)

    ref_sig_raw = build_ref_siglip_embeddings(
        ref_meta, args.siglip_model_dir, os.path.join(man_v2, 'ref_cache/ref_siglip384.npy'), device
    )
    ref_sig = ref_sig_raw.astype(np.float32) - mu_sig
    ref_sig /= (np.linalg.norm(ref_sig, axis=1, keepdims=True) + 1e-8)

    ref_rn_gpu = torch.from_numpy(ref_rn).to(device)
    ref_sig_gpu = torch.from_numpy(ref_sig).to(device)
    ref_dhashes = np.array([int(m.get('dhash_hex', '0'), 16) for m in ref_meta], dtype=np.uint64)

    leak_tags = [''] * n
    leak_matches = [''] * n
    leak_sims = [0.0] * n

    with torch.no_grad():
        for s in range(0, n, 4096):
            e = min(n, s + 4096)
            q_rn = torch.from_numpy(rn_cen[s:e]).to(device)
            ms_rn, mj_rn = (q_rn @ ref_rn_gpu.t()).max(dim=1)
            ms_rn, mj_rn = ms_rn.cpu().numpy(), mj_rn.cpu().numpy()

            q_sig = torch.from_numpy(sig_cen[s:e]).to(device)
            ms_sig, mj_sig = (q_sig @ ref_sig_gpu.t()).max(dim=1)
            ms_sig, mj_sig = ms_sig.cpu().numpy(), mj_sig.cpu().numpy()

            for loc in range(e - s):
                gi = s + loc
                if not valid_rn[gi]:
                    continue
                sv_r = float(ms_rn[loc])
                sv_s = float(ms_sig[loc]) if has_sig[gi] else -1.0
                best_sv = max(sv_r, sv_s)
                leak_sims[gi] = round(best_sv, 4)
                matched = None
                if sv_s >= args.leak_siglip:
                    matched = ref_meta[int(mj_sig[loc])]
                elif sv_r >= args.leak_rn101:
                    matched = ref_meta[int(mj_rn[loc])]
                elif best_sv >= 0.84:
                    dh_hex = rows[gi].get('dhash64', '')
                    if dh_hex:
                        dh_val = np.uint64(int(dh_hex, 16))
                        xor = np.bitwise_xor(ref_dhashes, dh_val)
                        pop = np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
                        min_d = int(pop.min())
                        if min_d <= 5:
                            matched = ref_meta[int(pop.argmin())]
                if matched is not None:
                    leak_tags[gi] = matched['tag']
                    leak_matches[gi] = f"{matched['tag']}:{matched['name']}"

    del ref_rn_gpu, ref_sig_gpu
    torch.cuda.empty_cache()
    print(f'[leak] Total leakage hits (incl. OWI_train): {sum(1 for x in leak_tags if x)}', flush=True)

    # =========================================================================
    # 4. Strict V2 Quality-First Greedy Deduplication (Dual-Backbone SigLIP + RN101)
    # =========================================================================
    t_dd = time.time()
    order = sorted(range(n), key=lambda i: quality_rank_key_v2(rows[i]), reverse=True)
    sha_seen = {}
    dup_of = [''] * n
    dup_type = [''] * n
    dup_sim = [0.0] * n

    for i in order:
        if not valid_rn[i]:
            continue
        sh = rows[i].get('sha256_16', '')
        if sh and sh in sha_seen:
            rep = sha_seen[sh]
            dup_of[i] = f"{rows[rep]['source']}/{rows[rep]['rel_path']}"
            dup_type[i] = 'exact_sha256'
            dup_sim[i] = 1.0
        elif sh:
            sha_seen[sh] = i

    # Dedup all resolution-eligible non-exact-dup images (has_sig == True)
    active = [i for i in order if has_sig[i] and not dup_of[i]]
    act_rn_gpu = torch.from_numpy(rn_cen[active]).to(device)
    act_sig_gpu = torch.from_numpy(sig_cen[active]).to(device)
    act_src = [rows[i]['source'] for i in active]
    act_dh = np.array([int(rows[i].get('dhash64') or '0', 16) for i in active], dtype=np.uint64)

    def dhash_dist(a: int, b: int) -> int:
        return int(int(a ^ b).bit_count())

    kept_pos = []
    blk = 2048
    min_rn_check = min(args.within_fixed_rn101, args.cross_rn101) - 0.04
    min_sig_check = min(args.within_fixed_siglip, args.cross_siglip) - 0.04

    with torch.no_grad():
        for b0 in range(0, len(active), blk):
            b1 = min(len(active), b0 + blk)
            q_r = act_rn_gpu[b0:b1]
            q_s = act_sig_gpu[b0:b1]
            is_dup_blk = np.zeros(b1 - b0, dtype=bool)
            rep_blk = [-1] * (b1 - b0)
            sim_blk = np.zeros(b1 - b0, dtype=np.float32)

            if kept_pos:
                kp_t = torch.tensor(kept_pos, device=device, dtype=torch.long)
                for k0 in range(0, len(kept_pos), 16384):
                    k1 = min(len(kept_pos), k0 + 16384)
                    sub_kp = kp_t[k0:k1]
                    sr_mat = q_r @ act_rn_gpu[sub_kp].t()
                    ss_mat = q_s @ act_sig_gpu[sub_kp].t()
                    # Combined max check: take best match under SigLIP AND best match under RN101
                    ms_s, mj_s = ss_mat.max(dim=1)
                    ms_r, mj_r = sr_mat.max(dim=1)
                    ms_s, mj_s = ms_s.cpu().numpy(), mj_s.cpu().numpy()
                    ms_r, mj_r = ms_r.cpu().numpy(), mj_r.cpu().numpy()
                    for loc in range(b1 - b0):
                        if is_dup_blk[loc]:
                            continue
                        sv_s, sv_r = float(ms_s[loc]), float(ms_r[loc])
                        if sv_s < min_sig_check and sv_r < min_rn_check:
                            continue
                        # Check both argmax candidates
                        candidates = [(sv_s, kept_pos[k0 + int(mj_s[loc])], 'sig'),
                                      (sv_r, kept_pos[k0 + int(mj_r[loc])], 'rn')]
                        for sv_c, rep_act, kind in candidates:
                            same_src = (act_src[b0 + loc] == act_src[rep_act])
                            is_fixed = act_src[b0 + loc] in FIXED_OR_VIDEO_SOURCES
                            if same_src:
                                thr = (args.within_fixed_siglip if is_fixed else args.within_gen_siglip) if kind == 'sig' else (
                                    args.within_fixed_rn101 if is_fixed else args.within_gen_rn101)
                                combo_thr = thr - 0.035
                                is_match = (sv_c >= thr) or (
                                    sv_c >= combo_thr and dhash_dist(int(act_dh[b0 + loc]), int(act_dh[rep_act])) <= args.combo_dhash
                                )
                            else:
                                thr = args.cross_siglip if kind == 'sig' else args.cross_rn101
                                is_match = (sv_c >= thr) or (
                                    sv_c >= (thr - 0.04) and dhash_dist(int(act_dh[b0 + loc]), int(act_dh[rep_act])) <= 5
                                )
                            if is_match:
                                is_dup_blk[loc] = True
                                rep_blk[loc] = rep_act
                                sim_blk[loc] = max(sv_s, sv_r)
                                break

            sr_in = (q_r @ q_r.t()).cpu().numpy()
            ss_in = (q_s @ q_s.t()).cpu().numpy()
            for loc in range(b1 - b0):
                if is_dup_blk[loc]:
                    gi = active[b0 + loc]
                    rep_gi = active[rep_blk[loc]]
                    same_src = (rows[gi]['source'] == rows[rep_gi]['source'])
                    dup_of[gi] = f"{rows[rep_gi]['source']}/{rows[rep_gi]['rel_path']}"
                    dup_type[gi] = 'within_near_dup_v2' if same_src else 'cross_near_dup_v2'
                    dup_sim[gi] = round(float(sim_blk[loc]), 4)
                    continue
                matched = False
                for prev in range(loc):
                    if is_dup_blk[prev]:
                        continue
                    sv_s = float(ss_in[loc, prev])
                    sv_r = float(sr_in[loc, prev])
                    if sv_s < min_sig_check and sv_r < min_rn_check:
                        continue
                    same_src = (act_src[b0 + loc] == act_src[b0 + prev])
                    is_fixed = act_src[b0 + loc] in FIXED_OR_VIDEO_SOURCES
                    if same_src:
                        thr_s = args.within_fixed_siglip if is_fixed else args.within_gen_siglip
                        thr_r = args.within_fixed_rn101 if is_fixed else args.within_gen_rn101
                        is_match = (sv_s >= thr_s) or (sv_r >= thr_r) or (
                            (sv_s >= thr_s - 0.035 or sv_r >= thr_r - 0.035)
                            and dhash_dist(int(act_dh[b0 + loc]), int(act_dh[b0 + prev])) <= args.combo_dhash
                        )
                    else:
                        is_match = (sv_s >= args.cross_siglip) or (sv_r >= args.cross_rn101) or (
                            (sv_s >= args.cross_siglip - 0.04 or sv_r >= args.cross_rn101 - 0.04)
                            and dhash_dist(int(act_dh[b0 + loc]), int(act_dh[b0 + prev])) <= 5
                        )
                    if is_match:
                        is_dup_blk[loc] = True
                        gi = active[b0 + loc]
                        rep_gi = active[b0 + prev]
                        dup_of[gi] = f"{rows[rep_gi]['source']}/{rows[rep_gi]['rel_path']}"
                        dup_type[gi] = 'within_near_dup_v2' if same_src else 'cross_near_dup_v2'
                        dup_sim[gi] = round(max(sv_s, sv_r), 4)
                        matched = True
                        break
                if not matched:
                    kept_pos.append(b0 + loc)

    print(f'[dedup_v2] Active={len(active)} -> Unique kept={len(kept_pos)}, Near-dups dropped={len(active)-len(kept_pos)} ({time.time()-t_dd:.1f}s)', flush=True)

    # =========================================================================
    # 5. Scene-Cluster ID on unique kept images (for future 0%-leakage train/val/test split)
    # =========================================================================
    kept_global = [active[p] for p in kept_pos]
    parent = list(range(len(kept_global)))

    def uf_find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kg_sig = torch.from_numpy(sig_cen[kept_global]).to(device)
    with torch.no_grad():
        for b0 in range(0, len(kept_global), 2048):
            b1 = min(len(kept_global), b0 + 2048)
            sm = (kg_sig[b0:b1] @ kg_sig.t()).cpu().numpy()
            for loc in range(b1 - b0):
                u = b0 + loc
                nbrs = np.where(sm[loc, u + 1:] >= args.scene_cluster_siglip)[0]
                if len(nbrs) > 0:
                    ru = uf_find(u)
                    for off in nbrs:
                        v = u + 1 + int(off)
                        rv = uf_find(v)
                        if ru != rv:
                            parent[rv] = ru
    del kg_sig
    torch.cuda.empty_cache()

    root_to_cid = {}
    scene_cluster = [''] * n
    for idx_k, gi in enumerate(kept_global):
        rt = uf_find(idx_k)
        if rt not in root_to_cid:
            root_to_cid[rt] = f'sc_{len(root_to_cid):06d}'
        scene_cluster[gi] = root_to_cid[rt]

    # Save merged V2 pre-OCR master CSV
    out_csv = os.path.join(man_v2, 'v2_merged_dedup.csv')
    v2_extra = [
        'v2_leak_tag', 'v2_leak_match', 'v2_leak_sim',
        'v2_dup_type', 'v2_dup_of', 'v2_dup_sim',
        'v2_twin_clear_confirmed', 'v2_twin_same_cam_diag', 'v2_twin_match', 'v2_twin_ncc', 'v2_twin_cos',
        'v2_scene_cluster_id',
    ]
    base_fields = list(rows[0].keys())
    fieldnames = base_fields + [f for f in v2_extra if f not in base_fields]

    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, r in enumerate(rows):
            r['v2_leak_tag'] = leak_tags[i]
            r['v2_leak_match'] = leak_matches[i]
            r['v2_leak_sim'] = leak_sims[i]
            r['v2_dup_type'] = dup_type[i]
            r['v2_dup_of'] = dup_of[i]
            r['v2_dup_sim'] = dup_sim[i]
            r['v2_twin_clear_confirmed'] = twin_confirmed[i]
            r['v2_twin_same_cam_diag'] = twin_same_cam[i]
            r['v2_twin_match'] = twin_match_path[i]
            r['v2_twin_ncc'] = twin_ncc[i]
            r['v2_twin_cos'] = twin_cos[i]
            r['v2_scene_cluster_id'] = scene_cluster[i]
            w.writerow(r)

    print(f'[done] Saved {n} rows -> {out_csv} (total {time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
