#!/usr/bin/env python3
"""Compute reference exclusion embeddings (OWH/real-test, OWH official test, OWI/train, OWI/val),
merge sharded source score CSVs + RN101 embeddings, detect zero-leakage overlaps, and cluster
within-source & cross-source near-duplicates (keeping highest-quality representative)."""
import argparse
import csv
import glob
import json
import os
import time

import clip
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def dhash64_int(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


class RefImageDS(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        tag, p = self.items[idx]
        try:
            bgr = cv2.imread(p)
            if bgr is None:
                return tag, p, 0, np.zeros((224, 224, 3), dtype=np.uint8), '0000000000000000'
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            dh = f'{dhash64_int(gray):016x}'
            r224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            return tag, p, 1, r224, dh
        except Exception:
            return tag, p, 0, np.zeros((224, 224, 3), dtype=np.uint8), '0000000000000000'


def build_ref_embeddings(ref_specs, clip_root, cache_dir, device):
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, 'ref_meta.json')
    emb_path = os.path.join(cache_dir, 'ref_rn101.npy')
    if os.path.exists(meta_path) and os.path.exists(emb_path):
        with open(meta_path) as f:
            meta = json.load(f)
        embs = np.load(emb_path)
        print(f'[ref] Loaded cached {len(meta)} reference embeddings', flush=True)
        return meta, embs

    items = []
    for tag, d in ref_specs:
        if not os.path.exists(d):
            print(f'[ref] WARN missing ref dir: {d}', flush=True)
            continue
        for dp, _, fns in os.walk(d, followlinks=True):
            for fn in sorted(fns):
                if os.path.splitext(fn)[1].lower() in IMG_EXTS and not fn.startswith('.'):
                    items.append((tag, os.path.join(dp, fn)))
    print(f'[ref] Encoding {len(items)} exclusion/reference images with CLIP RN101...', flush=True)

    clip_model, _ = clip.load('RN101', device=device, download_root=clip_root)
    clip_model.eval().float()
    cmean = CLIP_MEAN.to(device)
    cstd = CLIP_STD.to(device)

    ds = RefImageDS(items)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8)
    meta = []
    embs = []
    with torch.no_grad():
        for tags, paths, oks, imgs, dhs in dl:
            t = imgs.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
            t = (t - cmean) / cstd
            f = F.normalize(clip_model.encode_image(t).float(), dim=-1).cpu().numpy().astype(np.float16)
            for tag, p, ok, dh in zip(tags, paths, oks.tolist(), dhs):
                meta.append({'tag': tag, 'name': os.path.basename(p), 'path': p, 'ok': int(ok), 'dhash_hex': str(dh)})
            embs.append(f)
    embs = np.concatenate(embs, axis=0)
    with open(meta_path, 'w') as f:
        json.dump(meta, f)
    np.save(emb_path, embs)
    print(f'[ref] Saved {len(meta)} ref embeddings -> {emb_path}', flush=True)
    return meta, embs


def load_all_sources(scores_dir):
    csvs = sorted(glob.glob(os.path.join(scores_dir, '*.csv')))
    rows = []
    embs = []
    for cp in csvs:
        stem = os.path.basename(cp)[:-4]
        ep = os.path.join(scores_dir, stem + '_rn101.npy')
        if not os.path.exists(ep):
            print(f'[load] WARN missing emb for {cp}, skipping', flush=True)
            continue
        with open(cp, 'r', encoding='utf-8') as f:
            r = list(csv.DictReader(f))
        e = np.load(ep)
        assert len(r) == len(e), f'Row/emb mismatch in {cp}: {len(r)} vs {len(e)}'
        rows.extend(r)
        embs.append(e)
    embs = np.concatenate(embs, axis=0) if embs else np.zeros((0, 512), dtype=np.float16)
    print(f'[load] Loaded {len(rows)} total rows from {len(csvs)} score shards', flush=True)
    return rows, embs


def quality_rank_key(row):
    try:
        ms = float(row.get('min_side') or 0)
        mu = float(row.get('musiq') or 0)
        sh = float(row.get('top20_sharpness') or 0)
        return (1 if ms >= 720 else 0, mu + min(ms / 100.0, 15.0) + min(sh * 50.0, 5.0))
    except Exception:
        return (0, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores-dir', required=True)
    ap.add_argument('--out-csv', required=True)
    ap.add_argument('--ref-cache-dir', required=True)
    ap.add_argument('--clip-root', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/clip')
    ap.add_argument('--leak-cos', type=float, default=0.945)
    ap.add_argument('--within-dup-cos', type=float, default=0.968)
    ap.add_argument('--within-dup-combo-cos', type=float, default=0.940)
    ap.add_argument('--within-dup-dhash', type=int, default=8)
    ap.add_argument('--cross-dup-cos', type=float, default=0.945)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ref_specs = [
        ('OWH_real_test', '/home/xieyuhang/Learn/BasicSR/datasets/OWH/real-test'),
        ('OWH_Dense_test_clear', '/home/xieyuhang/Learn/BasicSR/datasets/OWH/Dense/test/clear'),
        ('OWH_Moderate_test_clear', '/home/xieyuhang/Learn/BasicSR/datasets/OWH/Moderate/test/clear'),
        ('OWH_Mist_test_clear', '/home/xieyuhang/Learn/BasicSR/datasets/OWH/Mist/test/clear'),
        ('OWI_train', '/home/xieyuhang/Learn/BasicSR/datasets/OWI/train'),
        ('OWI_val', '/home/xieyuhang/Learn/BasicSR/datasets/OWI/val'),
    ]
    ref_meta, ref_embs = build_ref_embeddings(ref_specs, args.clip_root, args.ref_cache_dir, device)

    rows, embs = load_all_sources(args.scores_dir)
    n = len(rows)
    if n == 0:
        return

    # Mean-center CLIP RN101 embeddings to eliminate maritime domain cone anisotropy!
    valid_mask = np.array([r.get('readable') == '1' for r in rows], dtype=bool)
    mu = embs[valid_mask].astype(np.float32).mean(axis=0, keepdims=True)
    embs_cen = embs.astype(np.float32) - mu
    embs_cen /= (np.linalg.norm(embs_cen, axis=1, keepdims=True) + 1e-8)

    ref_cen = ref_embs.astype(np.float32) - mu
    ref_cen /= (np.linalg.norm(ref_cen, axis=1, keepdims=True) + 1e-8)

    ref_t = torch.from_numpy(ref_cen).to(device)
    ref_dhashes = np.array([int(m.get('dhash_hex', '0'), 16) for m in ref_meta], dtype=np.uint64)

    leak_tags = [''] * n
    leak_matches = [''] * n
    leak_sims = [0.0] * n

    chunk = 4096
    with torch.no_grad():
        for s in range(0, n, chunk):
            e_idx = min(n, s + chunk)
            q = torch.from_numpy(embs_cen[s:e_idx]).to(device)
            sim = q @ ref_t.t()
            max_sim, max_j = sim.max(dim=1)
            ms_np = max_sim.cpu().numpy()
            mj_np = max_j.cpu().numpy()
            for i_local in range(e_idx - s):
                gi = s + i_local
                if rows[gi].get('readable') != '1':
                    continue
                sv = float(ms_np[i_local])
                rj = int(mj_np[i_local])
                leak_sims[gi] = round(sv, 4)
                matched_ref = None
                if sv >= args.leak_cos:
                    matched_ref = ref_meta[rj]
                elif sv >= 0.85:
                    # Only allow dHash fallback when mean-centered CLIP similarity is already high (>=0.85),
                    # preventing horizontal overcast sea/sky gradient collisions across unrelated datasets.
                    dh_hex = rows[gi].get('dhash64', '')
                    if dh_hex:
                        dh_val = np.uint64(int(dh_hex, 16))
                        xor = np.bitwise_xor(ref_dhashes, dh_val)
                        b = xor.view(np.uint8).reshape(-1, 8)
                        pop = np.unpackbits(b, axis=1).sum(axis=1)
                        min_d = int(pop.min())
                        if min_d <= 5:
                            j_dh = int(pop.argmin())
                            matched_ref = ref_meta[j_dh]
                            leak_sims[gi] = max(leak_sims[gi], round(1.0 - min_d / 64.0, 4))
                if matched_ref is not None:
                    leak_tags[gi] = matched_ref['tag']
                    leak_matches[gi] = f"{matched_ref['tag']}:{matched_ref['name']}"

    # 2. Within-source & cross-source near-duplicate clustering (best-quality-first greedy)
    order = sorted(range(n), key=lambda i: (rows[i].get('readable') == '1', quality_rank_key(rows[i])), reverse=True)
    sha_seen = {}
    dup_of = [''] * n
    dup_type = [''] * n
    dup_sim = [0.0] * n

    for i in order:
        if rows[i].get('readable') != '1':
            continue
        sh = rows[i].get('sha256_16', '')
        if sh in sha_seen:
            rep = sha_seen[sh]
            dup_of[i] = f"{rows[rep]['source']}/{rows[rep]['rel_path']}"
            dup_type[i] = 'exact_sha256'
            dup_sim[i] = 1.0
        else:
            sha_seen[sh] = i

    active = [i for i in order if rows[i].get('readable') == '1' and not dup_of[i]]
    active_embs_gpu = torch.from_numpy(embs_cen[active]).to(device)
    active_sources = [rows[i]['source'] for i in active]
    active_dhash = np.array([int(rows[i].get('dhash64') or '0', 16) for i in active], dtype=np.uint64)

    def dhash_dist(a: int, b: int) -> int:
        return int(int(a ^ b).bit_count())

    kept_pos = []
    blk = 2048
    min_thr = min(args.within_dup_combo_cos, args.cross_dup_cos)

    with torch.no_grad():
        for b0 in range(0, len(active), blk):
            b1 = min(len(active), b0 + blk)
            q = active_embs_gpu[b0:b1]
            is_dup_blk = np.zeros(b1 - b0, dtype=bool)
            rep_blk = [-1] * (b1 - b0)
            sim_blk = np.zeros(b1 - b0, dtype=np.float32)

            if kept_pos:
                kp_t = torch.tensor(kept_pos, device=device, dtype=torch.long)
                for k0 in range(0, len(kept_pos), 16384):
                    k1 = min(len(kept_pos), k0 + 16384)
                    reps = active_embs_gpu[kp_t[k0:k1]]
                    smat = q @ reps.t()
                    ms, mj = smat.max(dim=1)
                    ms_np = ms.cpu().numpy()
                    mj_np = mj.cpu().numpy()
                    for loc in range(b1 - b0):
                        if is_dup_blk[loc]:
                            continue
                        sv = float(ms_np[loc])
                        if sv < min_thr:
                            continue
                        rep_act_idx = kept_pos[k0 + int(mj_np[loc])]
                        same_src = (active_sources[b0 + loc] == active_sources[rep_act_idx])
                        if same_src:
                            is_match = (sv >= args.within_dup_cos) or (
                                sv >= args.within_dup_combo_cos and dhash_dist(int(active_dhash[b0 + loc]), int(active_dhash[rep_act_idx])) <= args.within_dup_dhash
                            )
                        else:
                            is_match = (sv >= args.cross_dup_cos) or (
                                dhash_dist(int(active_dhash[b0 + loc]), int(active_dhash[rep_act_idx])) <= 5
                            )
                        if is_match:
                            is_dup_blk[loc] = True
                            rep_blk[loc] = rep_act_idx
                            sim_blk[loc] = sv

            s_intra = (q @ q.t()).cpu().numpy()
            for loc in range(b1 - b0):
                if is_dup_blk[loc]:
                    gi = active[b0 + loc]
                    rep_gi = active[rep_blk[loc]]
                    same_src = (rows[gi]['source'] == rows[rep_gi]['source'])
                    dup_of[gi] = f"{rows[rep_gi]['source']}/{rows[rep_gi]['rel_path']}"
                    dup_type[gi] = 'within_near_dup' if same_src else 'cross_near_dup'
                    dup_sim[gi] = round(float(sim_blk[loc]), 4)
                    continue
                matched = False
                for prev in range(loc):
                    if is_dup_blk[prev]:
                        continue
                    sv = float(s_intra[loc, prev])
                    if sv < min_thr:
                        continue
                    same_src = (active_sources[b0 + loc] == active_sources[b0 + prev])
                    if same_src:
                        is_match = (sv >= args.within_dup_cos) or (
                            sv >= args.within_dup_combo_cos and dhash_dist(int(active_dhash[b0 + loc]), int(active_dhash[b0 + prev])) <= args.within_dup_dhash
                        )
                    else:
                        is_match = (sv >= args.cross_dup_cos) or (
                            dhash_dist(int(active_dhash[b0 + loc]), int(active_dhash[b0 + prev])) <= 5
                        )
                    if is_match:
                        is_dup_blk[loc] = True
                        gi = active[b0 + loc]
                        rep_gi = active[b0 + prev]
                        dup_of[gi] = f"{rows[rep_gi]['source']}/{rows[rep_gi]['rel_path']}"
                        dup_type[gi] = 'within_near_dup' if same_src else 'cross_near_dup'
                        dup_sim[gi] = round(sv, 4)
                        matched = True
                        break
                if not matched:
                    kept_pos.append(b0 + loc)

    base_fields = list(rows[0].keys())
    extra_fields = ['leak_tag', 'leak_match', 'leak_sim', 'dup_type', 'dup_of', 'dup_sim']
    out_fields = base_fields + [f for f in extra_fields if f not in base_fields]

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=out_fields)
        w.writeheader()
        for i, row in enumerate(rows):
            row['leak_tag'] = leak_tags[i]
            row['leak_match'] = leak_matches[i]
            row['leak_sim'] = leak_sims[i]
            row['dup_type'] = dup_type[i]
            row['dup_of'] = dup_of[i]
            row['dup_sim'] = dup_sim[i]
            w.writerow(row)

    n_leak = sum(1 for x in leak_tags if x)
    n_dup = sum(1 for x in dup_type if x)
    print(f'[done] Merged {n} rows -> {args.out_csv} | leak_hits={n_leak}, near_dups={n_dup} ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
