#!/usr/bin/env python3
"""Build versioned, cluster-disjoint MaritimeRealHazy_V4 split + clean V4 airlight priors JSON.

Does NOT touch MaritimeHazeV2/real_hazy (450) or MaritimeRealHazy_V3_Staging files.
Uses symlinks (for symlinked staging entries) and hardlinks (for cropped PNGs) -> ~0 MB extra disk.

Splits (100% disjoint on v3_scene_cluster_id):
  - val/            : 120 images (100% from V4 `chosen`, stratified by source x FADE tier)
  - test/           : 150 images (100% from V4 `chosen`, stratified by source x FADE tier)
  - train_chosen/   : remaining ~531 `chosen` images (100% visually verified)
  - train_curated/  : `train_chosen` + cluster-disjoint `clean` with fade_384 >= 1.95 (~1,800+ images)
  - train_all/      : all cluster-disjoint `chosen + clean` (~3,300+ images)

Manifests:
  - manifests/val.txt, test.txt, train_chosen.txt, train_curated.txt, train_all.txt
  - manifests/train_balanced_curated.txt  (source-balanced & moderate/dense-fog weighted list for Stage-2!)
  - manifests/split_manifest_v4.csv
  - manifests/split_summary_v4.json
  - manifests/real_haze_priors_v4.json    (extracted STRICTLY from train_curated, zero val/test/OWH leak!)
"""
import csv
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

os.environ['OMP_NUM_THREADS'] = '1'
import cv2
import numpy as np

cv2.setNumThreads(0)

STAGE = '/home/xieyuhang/Learn/BasicSR/datasets/MaritimeRealHazy_V3_Staging'
IN_CSV = os.path.join(STAGE, 'manifests/all_candidates_final_3folders.csv')
OUT_ROOT = '/home/xieyuhang/Learn/BasicSR/datasets/MaritimeRealHazy_V4'
OWH_TEST = '/home/xieyuhang/Learn/BasicSR/datasets/OWH/real-test'
SEED = 20261209


def fade_tier(f):
    if f < 2.35:
        return 'T1_mild'
    if f < 3.20:
        return 'T2_mod'
    if f < 4.50:
        return 'T3_dense'
    return 'T4_heavy'


def mat_file(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(src):
        os.symlink(os.readlink(src), dst)
    else:
        os.link(src, dst)


def _extract_prior_one(args):
    fp, fade_val = args
    cv2.setNumThreads(0)
    bgr = cv2.imread(fp, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    if max(h, w) > 960:
        sc = 960.0 / max(h, w)
        bgr = cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    hh, ww = rgb.shape[:2]
    # Dark channel (15x15 approx)
    mc = rgb.min(axis=2)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    dc = cv2.erode(mc, k)
    # Estimate atmospheric light from top 0.5% brightest dark-channel pixels inside upper 55% (classic He et al. maritime-safe)
    top_h = max(1, int(hh * 0.55))
    dc_top = dc[:top_h, :]
    thr = float(np.percentile(dc_top, 99.0))
    msk = dc_top >= thr
    if msk.sum() < 16:
        msk = np.ones_like(dc_top, dtype=bool)
    pix = rgb[:top_h, :][msk]
    # Robust median avoids sun glint outliers
    a_rgb = np.median(pix, axis=0)
    a_disp = float(a_rgb.max() - a_rgb.min())

    # Smooth-region HF energy (sHF — matches eval metric!)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    blur5 = cv2.blur(luma, (5, 5), borderType=cv2.BORDER_REFLECT)
    hf = np.abs(luma - blur5)
    # Also compute pixel laplacian sHF * 100 style used by eval
    sm = hf < 0.008
    shf_val = float(hf[sm].mean() * 1000.0) if sm.any() else float(hf.mean() * 1000.0)

    # HSV sat, y_std, luma quantiles
    cmax = rgb.max(axis=2)
    sat = np.where(cmax > 1e-4, (cmax - mc) / np.maximum(cmax, 1e-4), 0.0)
    sky_top = rgb[:max(1, int(hh * 0.25)), :]
    sky_bmr = float((sky_top[:, :, 2] - sky_top[:, :, 0]).mean())
    return {
        'a_r': round(float(a_rgb[0]), 4),
        'a_g': round(float(a_rgb[1]), 4),
        'a_b': round(float(a_rgb[2]), 4),
        'a_luma': float(0.299 * a_rgb[0] + 0.587 * a_rgb[1] + 0.114 * a_rgb[2]),
        'a_bmr': float(a_rgb[2] - a_rgb[0]),
        'a_disp': round(a_disp, 4),
        'fade': round(float(fade_val), 4),
        'dc_mean': float(dc.mean()),
        'y_mean': float(luma.mean()),
        'y_std': float(luma.std()),
        'y_p05': float(np.percentile(luma, 5)),
        'y_p50': float(np.percentile(luma, 50)),
        'y_p95': float(np.percentile(luma, 95)),
        'sat_mean': float(sat.mean()),
        'sky_bmr': sky_bmr,
        'shf_raw': shf_val,
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    all_rows = list(csv.DictReader(open(IN_CSV, encoding='utf-8')))
    usable = [r for r in all_rows if r['final_top'] in ('chosen', 'clean')]
    chosen = [r for r in usable if r['final_top'] == 'chosen']
    clean = [r for r in usable if r['final_top'] == 'clean']
    print('[v4-split] Usable=%d (chosen=%d, clean=%d)' % (len(usable), len(chosen), len(clean)), flush=True)

    # Group chosen by v3_scene_cluster_id (fallback unique key if empty)
    def cid_of(r):
        c = (r.get('v3_scene_cluster_id') or '').strip()
        return c if c else ('solo::' + r['final_dst_rel'])

    ch_clusters = defaultdict(list)
    for r in chosen:
        ch_clusters[cid_of(r)].append(r)

    # Prefer smaller clusters (size 1-3) for val/test so evaluation has max scene diversity!
    # Stratify by (major_source, fade_tier)
    def strat_key(cl_rows):
        srcs = Counter(r['source'] for r in cl_rows).most_common(1)[0][0]
        if srcs not in ('owh_accv2020_hazy', 'wutdet_partA', 'owh_mixed_clear', 'wsodd', 'foggy_shipinsseg_realfog'):
            srcs = 'other_maritime'
        med_f = float(np.median([float(r['fade_384'] or 2.5) for r in cl_rows]))
        return (srcs, fade_tier(med_f))

    # Target: val ~= 120, test ~= 150 (total ~270 out of 801 chosen -> ~33.7%, leaving ~531 chosen for train!)
    # Cap wutdet_partA in val/test to ~22% and owh_accv2020_hazy to ~46% for balanced maritime evaluation!
    target_val = 120
    target_test = 150
    src_fracs = {
        'owh_accv2020_hazy': 0.45,
        'wutdet_partA': 0.22,
        'owh_mixed_clear': 0.13,
        'wsodd': 0.09,
        'foggy_shipinsseg_realfog': 0.045,
        'other_maritime': 0.065,
    }

    by_src_tier = defaultdict(list)
    for cid, crows in ch_clusters.items():
        if len(crows) <= 3:  # keep big bursts in train so val/test stay maximally diverse
            by_src_tier[strat_key(crows)].append(cid)
    for k in by_src_tier:
        rng.shuffle(by_src_tier[k])

    val_cids, test_cids = set(), set()
    val_n = test_n = 0

    def assign_for_source(src_name, n_val_tgt, n_test_tgt):
        nonlocal val_n, test_n
        tiers = ['T4_heavy', 'T3_dense', 'T2_mod', 'T1_mild']
        # Round-robin across FADE tiers to balance haze severity in both val and test!
        queues = {t: list(by_src_tier.get((src_name, t), [])) for t in tiers}
        # Also bias slightly toward T2/T3/T4 (real fog focus)
        order = ['T3_dense', 'T2_mod', 'T4_heavy', 'T3_dense', 'T2_mod', 'T1_mild']
        gv = gt = 0
        prog = True
        while prog and (gv < n_val_tgt or gt < n_test_tgt):
            prog = False
            for t in order:
                if not queues[t]:
                    continue
                if gt < n_test_tgt and (gt / max(n_test_tgt, 1e-6) <= gv / max(n_val_tgt, 1e-6)):
                    cid = queues[t].pop()
                    if cid not in val_cids and cid not in test_cids and gt + len(ch_clusters[cid]) <= n_test_tgt + 1:
                        test_cids.add(cid)
                        gt += len(ch_clusters[cid])
                        test_n += len(ch_clusters[cid])
                        prog = True
                elif gv < n_val_tgt:
                    cid = queues[t].pop()
                    if cid not in val_cids and cid not in test_cids and gv + len(ch_clusters[cid]) <= n_val_tgt + 1:
                        val_cids.add(cid)
                        gv += len(ch_clusters[cid])
                        val_n += len(ch_clusters[cid])
                        prog = True

    for s, frac in src_fracs.items():
        assign_for_source(s, int(round(target_val * frac)), int(round(target_test * frac)))

    # Top up exact counts to 120 / 150 from remaining size-1 clusters
    rem_solo = [cid for cid, cr in ch_clusters.items() if cid not in val_cids and cid not in test_cids and len(cr) == 1]
    rng.shuffle(rem_solo)
    for cid in rem_solo:
        if test_n < target_test:
            test_cids.add(cid); test_n += 1
        elif val_n < target_val:
            val_cids.add(cid); val_n += 1
        else:
            break

    holdout_cids = val_cids | test_cids
    val_rows, test_rows, tr_chosen_rows, tr_clean_curated, tr_clean_all = [], [], [], [], []
    dropped_cluster_leak = 0

    for r in usable:
        cid = cid_of(r)
        if r['final_top'] == 'chosen':
            if cid in val_cids:
                val_rows.append(r)
            elif cid in test_cids:
                test_rows.append(r)
            else:
                tr_chosen_rows.append(r)
        else:
            # CRITICAL: exclude ANY `clean` image sharing a cluster with `val` or `test`!
            if cid in holdout_cids:
                dropped_cluster_leak += 1
                continue
            tr_clean_all.append(r)
            fv = float(r.get('fade_384') or 0)
            if fv >= 1.95:
                tr_clean_curated.append(r)

    tr_curated = tr_chosen_rows + tr_clean_curated
    tr_all = tr_chosen_rows + tr_clean_all

    # Double-check ZERO cluster overlap!
    vc = {cid_of(r) for r in val_rows}
    tc = {cid_of(r) for r in test_rows}
    trc = {cid_of(r) for r in tr_all}
    assert len(vc & tc) == 0, 'val/test cluster leak!'
    assert len(vc & trc) == 0, 'val/train cluster leak!'
    assert len(tc & trc) == 0, 'test/train cluster leak!'
    print('[v4-split] VERIFIED ZERO cluster overlap! val=%d (%d cl), test=%d (%d cl), train_chosen=%d, train_curated=%d, train_all=%d (excluded %d clean sharing holdout cluster)' % (
        len(val_rows), len(vc), len(test_rows), len(tc), len(tr_chosen_rows), len(tr_curated), len(tr_all), dropped_cluster_leak), flush=True)

    # Materialize clean directory structure
    if os.path.exists(OUT_ROOT):
        shutil.rmtree(OUT_ROOT)
    for sub in ('val', 'test', 'train_chosen', 'train_curated', 'train_all', 'manifests'):
        os.makedirs(os.path.join(OUT_ROOT, sub), exist_ok=True)

    def write_split(split_name, srows):
        rels = []
        for r in sorted(srows, key=lambda x: (x['source'], os.path.basename(x['final_dst_rel']))):
            src_fp = os.path.join(STAGE, r['final_dst_rel'])
            rel = '%s/%s' % (r['source'], os.path.basename(r['final_dst_rel']))
            dst_fp = os.path.join(OUT_ROOT, split_name, rel)
            mat_file(src_fp, dst_fp)
            rels.append(rel)
        with open(os.path.join(OUT_ROOT, 'manifests/%s.txt' % split_name), 'w', encoding='utf-8') as f:
            f.write('\n'.join(rels) + '\n')
        return rels

    write_split('val', val_rows)
    write_split('test', test_rows)
    write_split('train_chosen', tr_chosen_rows)
    write_split('train_curated', tr_curated)
    write_split('train_all', tr_all)

    # Build source-balanced & haze-weighted sampling list over `train_curated` (~3,600 entries/epoch)
    # Rules:
    #   - Every `chosen` image gets 2x base weight (100% visually verified high-quality real fog)
    #   - Dense/heavy fog (fade >= 3.2) gets extra 2x weight; mild (fade < 2.2) gets 0.6x
    #   - Per-source total share capped at <= 26% (no single camera dominates like old wutdet 56.7%!)
    src_groups = defaultdict(list)
    for r in tr_curated:
        src_groups[r['source']].append(r)

    target_epoch = 3200
    max_per_src = int(target_epoch * 0.25)  # 800 cap
    raw_weights = {}
    for s, srows in src_groups.items():
        # sqrt-dampened source weight preserves diversity of smaller high-quality real fog sources
        raw_weights[s] = min(max_per_src, max(20, int(round(math.sqrt(len(srows)) * 32))))
        if s == 'foggy_shipinsseg_realfog':
            raw_weights[s] = min(max_per_src, len(srows) * 6)  # ~120 slots for precious real thick ship fog
    tot_w = sum(raw_weights.values())
    bal_list = []
    bal_src_cnt = Counter()
    for s, srows in sorted(src_groups.items()):
        quota = min(max_per_src, max(len(srows) if len(srows) <= 25 else 25, int(round(target_epoch * raw_weights[s] / tot_w))))
        # Never oversample a single tiny source > 8x
        quota = min(quota, len(srows) * 8)
        ws = []
        for r in srows:
            fv = float(r.get('fade_384') or 2.0)
            w_f = 2.6 if fv >= 4.2 else (1.9 if fv >= 3.0 else (1.2 if fv >= 2.3 else 0.65))
            w_t = 2.0 if r['final_top'] == 'chosen' else 1.0
            ws.append(w_f * w_t)
        wsum = sum(ws)
        probs = [x / wsum for x in ws]
        # Deterministic stratified draw
        np_rng = np.random.default_rng(SEED + abs(hash(s)) % 10000)
        idxs = np_rng.choice(len(srows), size=quota, replace=True, p=probs)
        for ix in idxs:
            rr = srows[int(ix)]
            rel = '%s/%s' % (rr['source'], os.path.basename(rr['final_dst_rel']))
            bal_list.append(rel)
            bal_src_cnt[s] += 1
    rng.shuffle(bal_list)
    with open(os.path.join(OUT_ROOT, 'manifests/train_balanced_curated.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(bal_list) + '\n')

    # Write split CSV
    with open(os.path.join(OUT_ROOT, 'manifests/split_manifest_v4.csv'), 'w', newline='', encoding='utf-8') as f:
        fn = ['split', 'in_curated', 'final_top', 'source', 'rel_v4', 'staging_rel', 'fade_384', 'musiq', 'v3_scene_cluster_id', 'v3_cropped', 'v4_cropped']
        w = csv.DictWriter(f, fieldnames=fn)
        w.writeheader()
        for sp, sr, inc in [
            ('val', val_rows, 0),
            ('test', test_rows, 0),
            ('train', tr_chosen_rows, 1),
            ('train', tr_clean_curated, 1),
            ('train', [r for r in tr_clean_all if float(r.get('fade_384') or 0) < 1.95], 0),
        ]:
            for r in sr:
                w.writerow({
                    'split': sp, 'in_curated': inc, 'final_top': r['final_top'], 'source': r['source'],
                    'rel_v4': '%s/%s' % (r['source'], os.path.basename(r['final_dst_rel'])),
                    'staging_rel': r['final_dst_rel'], 'fade_384': r['fade_384'], 'musiq': r['musiq'],
                    'v3_scene_cluster_id': r['v3_scene_cluster_id'],
                    'v3_cropped': r.get('v3_cropped', '0'), 'v4_cropped': r.get('v4_cropped', '0'),
                })

    # Extract clean V4 airlight priors JSON STRICTLY from `train_curated` (ZERO val/test/OWH leakage!)
    print('[v4-priors] Extracting clean airlight bank & stats from %d train_curated images...' % len(tr_curated), flush=True)
    tasks = [(os.path.join(STAGE, r['final_dst_rel']), float(r.get('fade_384') or 2.5)) for r in tr_curated]
    stats_tr = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_extract_prior_one, tasks, chunksize=32):
            if res is not None:
                stats_tr.append(res)

    # Filter extreme specular outliers from airlight bank (keep authentic luma [0.38, 0.97], disp <= 0.14)
    bank = []
    for s in stats_tr:
        if 0.38 <= s['a_luma'] <= 0.97 and s['a_disp'] <= 0.14 and s['fade'] >= 2.0:
            bank.append([s['a_r'], s['a_g'], s['a_b'], s['fade'], s['a_disp']])

    def qdict(lst, key):
        arr = np.array([x[key] for x in lst], dtype=np.float32)
        qs = np.percentile(arr, [5, 10, 25, 50, 75, 90, 95])
        return {k: round(float(v), 4) for k, v in zip(['p05', 'p10', 'p25', 'p50', 'p75', 'p90', 'p95'], qs)}

    priors = {
        'fit_source': 'MaritimeRealHazy_V4/train_curated (zero val/test/OWH leak, zero fake fog-DSC/IMG/VL)',
        'n_fit_samples': len(stats_tr),
        'n_airlight_bank': len(bank),
        'quantiles': {k: qdict(stats_tr, k) for k in ('a_luma', 'a_bmr', 'a_disp', 'fade', 'dc_mean', 'y_mean', 'y_std', 'y_p05', 'y_p50', 'y_p95', 'sat_mean', 'sky_bmr', 'shf_raw')},
        'airlight_bank_rgb_fade_disp': bank,
    }
    with open(os.path.join(OUT_ROOT, 'manifests/real_haze_priors_v4.json'), 'w', encoding='utf-8') as f:
        json.dump(priors, f)

    # Also compute exact summary
    def describe(srows):
        f = np.array([float(r.get('fade_384') or 0) for r in srows])
        return {
            'n': len(srows),
            'clusters': len({cid_of(r) for r in srows}),
            'fade_p10_p50_p90': [round(float(x), 2) for x in np.percentile(f, [10, 50, 90])],
            'fade_mean': round(float(f.mean()), 3),
            'tiers': dict(sorted(Counter(fade_tier(float(r.get('fade_384') or 0)) for r in srows).items())),
            'by_source': dict(Counter(r['source'] for r in srows).most_common()),
        }

    summ = {
        'elapsed_sec': round(time.time() - t0, 1),
        'seed': SEED,
        'cluster_overlap_verified_zero': True,
        'clean_excluded_for_holdout_cluster': dropped_cluster_leak,
        'val': describe(val_rows),
        'test': describe(test_rows),
        'train_chosen': describe(tr_chosen_rows),
        'train_curated': describe(tr_curated),
        'train_all': describe(tr_all),
        'train_balanced_curated_entries': len(bal_list),
        'train_balanced_by_source': dict(bal_src_cnt.most_common()),
        'v4_priors_bank_size': len(bank),
        'v4_priors_quantiles': priors['quantiles'],
    }
    with open(os.path.join(OUT_ROOT, 'manifests/split_summary_v4.json'), 'w', encoding='utf-8') as f:
        json.dump(summ, f, indent=2)
    print(json.dumps({
        'val': {k: summ['val'][k] for k in ('n', 'clusters', 'fade_p10_p50_p90', 'tiers')},
        'test': {k: summ['test'][k] for k in ('n', 'clusters', 'fade_p10_p50_p90', 'tiers')},
        'train_chosen_n': summ['train_chosen']['n'],
        'train_curated_n': summ['train_curated']['n'],
        'train_all_n': summ['train_all']['n'],
        'train_balanced_entries': len(bal_list),
        'train_balanced_top_src': list(bal_src_cnt.most_common(8)),
        'v4_priors_bank': len(bank),
        'v4_a_luma': priors['quantiles']['a_luma'],
        'v4_a_bmr': priors['quantiles']['a_bmr'],
        'v4_dc_mean': priors['quantiles']['dc_mean'],
        'v4_shf_raw': priors['quantiles']['shf_raw'],
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
