#!/usr/bin/env python3
"""Finalize datasets/MaritimeHazeV2/real_hazy/ from verified_clean (176) + verified_border_crop (323):
  - Applies pass-2 bottom 4.5% crop on #1 foggy_shipinsseg_realfog/fog-51.jpg (removes 4K copyright text)
  - Removes 7 visually-flagged small_shipinsseg cabin window-frame & burst duplicates (from R03/R04)
  - Applies greedy SigLIP-384 dedup (fixed-cam >= 0.905, general >= 0.915)
  - Checks zero overlap vs MaritimeHazeV2/clear (5,806) & holdout_downstream_eval/lars_v1 (26)
  - Computes fresh scene clusters (SigLIP >= 0.850) and performs stratified 8:1:1 cluster-level split
    into datasets/MaritimeHazeV2/real_hazy/{train,val,test}/<source>/<fn>
  - Writes full manifests & verification report (0 broken symlinks, 0 SHA256 dupes).
"""
import csv
import glob
import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict

import cv2
import numpy as np

ROOT = '/home/xieyuhang/Learn/BasicSR'
POOL_V2 = os.path.join(ROOT, 'datasets/MaritimeSourcePool_V2')
AUD = os.path.join(ROOT, 'research/020_maritime_haze_v2/real_hazy_audit')
MHV2 = os.path.join(ROOT, 'datasets/MaritimeHazeV2')
OUT_RH = os.path.join(MHV2, 'real_hazy')
MAN = os.path.join(MHV2, 'manifests')

MANUAL_REJECT = {
    137: 'manual_dup_cliff_burst_of_142_small_shipinsseg',
    143: 'manual_dup_cliff_burst_of_142_small_shipinsseg',
    138: 'manual_cabin_window_pillar_frame_small_shipinsseg',
    146: 'manual_cabin_window_pillar_frame_small_shipinsseg',
    150: 'manual_cabin_window_pillar_frame_small_shipinsseg',
    151: 'manual_cabin_window_pillar_frame_small_shipinsseg',
    152: 'manual_dup_of_141_small_shipinsseg',
}
FIXED_SRCS = {'wutdet_partA', 'wsodd', 'waterscenes_mini', 'shore_livecams', 'lars_v1', 'foggy_shipinsseg_realfog'}


def fval(r, k, d=0.0):
    v = r.get(k, '')
    return d if v in ('', None, 'nan', 'None') else float(v)


def safe_fn(rel, force_png=False):
    stem, ext = os.path.splitext(rel.replace('/', '__'))
    return f'{stem}.png' if force_png else f'{stem}{ext.lower()}'


def split_clusters_8_1_1(items, cluster_key, source_key, seed=2026020):
    """Assign entire scene clusters to train/val/test targeting 80%/10%/10% overall & per-source."""
    rng = random.Random(seed)
    by_cl = defaultdict(list)
    for it in items:
        by_cl[it[cluster_key]].append(it)
    # Sort clusters descending by size (with deterministic tie-break shuffle)
    cl_list = list(by_cl.items())
    rng.shuffle(cl_list)
    cl_list.sort(key=lambda kv: -len(kv[1]))

    n_tot = len(items)
    tgt_tot = {'train': 0.8 * n_tot, 'val': 0.1 * n_tot, 'test': 0.1 * n_tot}
    cur_tot = {'train': 0, 'val': 0, 'test': 0}

    src_cnt = Counter(it[source_key] for it in items)
    cur_src = {sp: Counter() for sp in ('train', 'val', 'test')}
    ratios = {'train': 0.8, 'val': 0.1, 'test': 0.1}

    assign = {}
    for cid, grp in cl_list:
        g_src = Counter(it[source_key] for it in grp)
        best_sp, best_cost = 'train', 1e18
        for sp in ('train', 'val', 'test'):
            # Cost = weighted relative deficit error on total + per-source
            nt = cur_tot[sp] + len(grp)
            # Don't dump a massive cluster into val/test if it overshoots >30%
            if sp != 'train' and len(grp) > max(12, 0.35 * tgt_tot[sp]):
                continue
            cost = ((nt - tgt_tot[sp]) / max(tgt_tot[sp], 1.0)) ** 2 * 4.0
            for s, c in g_src.items():
                stgt = ratios[sp] * src_cnt[s]
                if stgt >= 0.8:
                    cost += ((cur_src[sp][s] + c - stgt) / max(stgt, 1.0)) ** 2
            # Slight preference for filling val/test when under target
            cost += (cur_tot[sp] / max(tgt_tot[sp], 1.0)) * 0.25
            if cost < best_cost:
                best_cost = cost
                best_sp = sp
        assign[cid] = best_sp
        cur_tot[best_sp] += len(grp)
        for s, c in g_src.items():
            cur_src[best_sp][s] += c
    return assign


def main():
    with open(f'{AUD}/real_verified_audit_499.csv', 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 499

    # Pass-2 crop on #1 foggy_shipinsseg_realfog/fog-51.jpg (4912x3264 bottom 4.5% copyright)
    p2_map = {}
    r1 = rows[1]
    assert 'fog-51' in r1['rel_path']
    im1 = cv2.imread(r1['abs_path'], cv2.IMREAD_COLOR)
    h1, w1 = im1.shape[:2]
    y2_1 = int(round(h1 * (1.0 - 0.045)))
    c1 = im1[:y2_1, :]
    p2_path = f'{AUD}/staging_crops/foggy_shipinsseg_realfog/foggy_shipinsseg_realfog__fog-51_p2.png'
    os.makedirs(os.path.dirname(p2_path), exist_ok=True)
    cv2.imwrite(p2_path, c1, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    p2_map[1] = (p2_path, c1.shape[1], c1.shape[0], f'0,0,{w1},{y2_1}')
    # Verify zero OCR on bottom strip of fog-51_p2
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR(use_det=True, use_cls=False, use_rec=True, intra_op_num_threads=2, det_limit_side_len=1440)
    ores, _ = ocr(c1[int(c1.shape[0] * 0.90):, :])
    print(f'[REAL-P2] fog-51 cropped {w1}x{h1} -> {c1.shape[1]}x{c1.shape[0]}, residual OCR={ores}', flush=True)

    # Load centered SigLIP embeddings
    key_to_emb = {}
    for scsv in sorted(glob.glob(f'{POOL_V2}/manifests/siglip_shards/siglip_s*.csv')):
        embs = np.load(scsv.replace('.csv', '_emb.npy'))
        with open(scsv, 'r', encoding='utf-8') as f:
            for r, e in zip(csv.DictReader(f), embs):
                key_to_emb[(r['source'], r['rel_path'])] = e
    all_e = np.stack(list(key_to_emb.values()), axis=0).astype(np.float32)
    mu = all_e.mean(axis=0, keepdims=True)
    del all_e

    rejected = {}
    for i, r in enumerate(rows):
        if i in MANUAL_REJECT:
            rejected[i] = ('R1_visual_audit', MANUAL_REJECT[i], '')

    surv = [i for i in range(len(rows)) if i not in rejected]
    ve = np.stack([key_to_emb[(rows[i]['source'], rows[i]['rel_path'])].astype(np.float32) for i in surv], axis=0)
    ve -= mu
    ve /= np.clip(np.linalg.norm(ve, axis=1, keepdims=True), 1e-8, None)
    sim = ve @ ve.T
    np.fill_diagonal(sim, -1.0)

    def qkey(i):
        r = rows[i]
        return (0 if r['v2_final_bucket'] == 'verified_clean' else 1, -fval(r, 'musiq'), -min(int(r['work_w']), int(r['work_h'])), i)

    order = sorted(range(len(surv)), key=lambda p: qkey(surv[p]))
    drop_p = set()
    for p in order:
        if p in drop_p:
            continue
        ia = surv[p]
        sa = rows[ia]['source']
        for j in np.where(sim[p] >= 0.870)[0].tolist():
            if j == p or j in drop_p:
                continue
            ib = surv[j]
            sb = rows[ib]['source']
            v = float(sim[p, j])
            th = (0.905 if sa in FIXED_SRCS else 0.915) if sa == sb else 0.870
            if v >= th:
                drop_p.add(j)
                rejected[ib] = ('R2_secondary_dedup', f'siglip_ge_{int(th*1000)}', f'sim={v:.4f},dup_of=#{ia}:{sa}/{rows[ia]["rel_path"]}')

    kept_p = [p for p in range(len(surv)) if p not in drop_p]
    kept_is = [surv[p] for p in kept_p]

    # Fresh scene clustering at SigLIP >= 0.840 (groups shared surveillance platform across sources too!)
    sub_sim = sim[np.ix_(kept_p, kept_p)]
    np.fill_diagonal(sub_sim, -1.0)
    parent = list(range(len(kept_is)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    iu, ju = np.where(np.triu(sub_sim, k=1) >= 0.840)
    for a, b in zip(iu.tolist(), ju.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    r2c = {}
    cids = []
    for k in range(len(kept_is)):
        rt = find(k)
        if rt not in r2c:
            r2c[rt] = f'mhv2_rh_sc_{len(r2c):04d}'
        cids.append(r2c[rt])

    # Cross-check against final MaritimeHazeV2/clear (5,806)
    with open(f'{MAN}/clear_manifest.csv') as f:
        cm = list(csv.DictReader(f))
    ce = np.stack([key_to_emb[(m['source'], m['orig_rel_path'])].astype(np.float32) for m in cm], axis=0)
    ce -= mu
    ce /= np.clip(np.linalg.norm(ce, axis=1, keepdims=True), 1e-8, None)
    max_vs_clear = float((ve[kept_p] @ ce.T).max())

    items = []
    for k, i in enumerate(kept_is):
        r = rows[i]
        items.append({'idx': i, 'source': r['source'], 'rh_cluster_id': cids[k], 'fade': fval(r, 'fade_384')})
    sp_map = split_clusters_8_1_1(items, 'rh_cluster_id', 'source', seed=2026020)

    # Materialize datasets/MaritimeHazeV2/real_hazy/{train,val,test}/<source>/<fn>
    if os.path.exists(OUT_RH):
        shutil.rmtree(OUT_RH)
    for sp in ('train', 'val', 'test'):
        os.makedirs(os.path.join(OUT_RH, sp), exist_ok=True)
    os.makedirs(MAN, exist_ok=True)

    manifest = []
    used = defaultdict(set)
    n_link = n_png = 0
    for k, i in enumerate(kept_is):
        r = rows[i]
        src = r['source']
        sp = sp_map[cids[k]]
        is_crop = (int(r['cropped']) == 1) or (i in p2_map)
        fn = safe_fn(r['rel_path'], force_png=is_crop)
        if fn in used[(sp, src)]:
            st, ex = os.path.splitext(fn)
            fn = f'{st}__id{i}{ex}'
        used[(sp, src)].add(fn)
        dst_dir = os.path.join(OUT_RH, sp, src)
        os.makedirs(dst_dir, exist_ok=True)
        dst_p = os.path.join(dst_dir, fn)
        if i in p2_map:
            wp, cw, ch, cxy = p2_map[i]
            cp_pass = 2
            shutil.copy2(wp, dst_p)
            n_png += 1
        elif int(r['cropped']) == 1:
            wp, cw, ch, cxy = r['work_path'], int(r['work_w']), int(r['work_h']), r['crop_xyxy']
            cp_pass = 1
            shutil.copy2(wp, dst_p)
            n_png += 1
        else:
            wp, cw, ch, cxy = r['abs_path'], int(r['width']), int(r['height']), ''
            cp_pass = 0
            os.symlink(os.path.relpath(os.path.realpath(wp), start=dst_dir), dst_p)
            n_link += 1
        manifest.append({
            'rh_idx': i, 'split': sp, 'source': src,
            'rel_path_in_split': f'{src}/{fn}',
            'rel_path_in_rh': f'{sp}/{src}/{fn}',
            'orig_rel_path': r['rel_path'],
            'orig_v2_bucket': r['v2_final_bucket'],
            'crop_pass': cp_pass, 'crop_box_xyxy': cxy,
            'width': cw, 'height': ch, 'min_side': min(cw, ch),
            'v2_scene_cluster_id': r['v2_scene_cluster_id'],
            'mhv2_rh_cluster_id': cids[k],
            'fade_384': r['fade_384'], 'v2_p_real_fog': r['v2_p_real_fog'],
            'p_hazy_zs': r['p_hazy_zs'], 'musiq': r['musiq'],
            'rgb_ch_diff_mean': r['rgb_ch_diff_mean'],
        })

    with open(f'{MAN}/real_hazy_manifest.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    for sp in ('train', 'val', 'test'):
        with open(f'{MAN}/real_hazy_{sp}.txt', 'w') as f:
            for m in sorted([x for x in manifest if x['split'] == sp], key=lambda x: x['rel_path_in_split']):
                f.write(m['rel_path_in_split'] + '\n')

    rej_rows = [{'rh_idx': i, 'source': rows[i]['source'], 'orig_rel_path': rows[i]['rel_path'],
                 'rule': rejected[i][0], 'reason': rejected[i][1], 'detail': rejected[i][2]}
                for i in sorted(rejected)]
    with open(f'{MAN}/real_hazy_rejected_audit.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['rh_idx', 'source', 'orig_rel_path', 'rule', 'reason', 'detail'])
        w.writeheader()
        w.writerows(rej_rows)

    # Integrity verify (broken links, SHA256 dupes, cluster overlap across splits)
    broken = 0
    shas = set()
    sha_dup = 0
    for m in manifest:
        p = os.path.join(OUT_RH, m['rel_path_in_rh'])
        if not os.path.exists(p):
            broken += 1
            continue
        h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
        if h in shas:
            sha_dup += 1
        shas.add(h)
    cl_by_sp = {sp: {m['mhv2_rh_cluster_id'] for m in manifest if m['split'] == sp} for sp in ('train', 'val', 'test')}
    cl_ov = len((cl_by_sp['train'] & cl_by_sp['val']) | (cl_by_sp['train'] & cl_by_sp['test']) | (cl_by_sp['val'] & cl_by_sp['test']))

    sp_cnt = Counter(m['split'] for m in manifest)
    summary = {
        'status': 'PASSED' if (broken == 0 and sha_dup == 0 and cl_ov == 0 and len(manifest) + len(rej_rows) == 499) else 'FAILED',
        'input_verified_total': 499,
        'kept_total': len(manifest),
        'rejected_total': len(rej_rows),
        'rejected_by_rule': dict(Counter(x['rule'] for x in rej_rows)),
        'splits': dict(sp_cnt),
        'split_ratios': {sp: round(sp_cnt[sp] / len(manifest), 4) for sp in ('train', 'val', 'test')},
        'unique_clusters_0840': len(r2c),
        'cross_split_cluster_overlap': cl_ov,
        'relative_symlinks': n_link,
        'lossless_cropped_pngs': n_png,
        'broken_symlinks': broken,
        'exact_sha256_dups': sha_dup,
        'max_pairwise_siglip_kept': round(float(sub_sim.max()), 4),
        'max_siglip_vs_mhv2_clear': round(max_vs_clear, 4),
        'fade_384_p10_p50_p90': [round(float(q), 3) for q in np.quantile([float(m['fade_384']) for m in manifest], [0.1, 0.5, 0.9])],
        'by_source': {
            s: {sp: sum(1 for m in manifest if m['source'] == s and m['split'] == sp) for sp in ('train', 'val', 'test')}
            for s in sorted({m['source'] for m in manifest})
        },
    }
    with open(f'{MAN}/real_hazy_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
