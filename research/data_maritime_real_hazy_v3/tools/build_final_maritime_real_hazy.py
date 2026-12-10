#!/usr/bin/env python3
"""Build final standalone, zero-symlink MaritimeRealHazy dataset (1,515 human-verified images)
with cluster-aware stratified random 8:1:1 split (train=1,212, val=151, test=152).

Steps:
  1. Combine V4 active splits (train 1,238 + val 97 + test 124 = 1,459) + 56 rescued
     from reject/04_low_fade_lt195/ = 1,515 100% human-verified real maritime hazy images.
  2. Group by v3_scene_cluster_id (mega fixed-cam cluster v3sc_00415 of size 190 locked
     to train; remaining 1,240 clusters randomly shuffled & stratified by (source, fade_tertile)
     into exact 8:1:1 targets: train=1,212, val=151, test=152).
  3. Materialize as standalone regular files (shutil.copy2 from realpath, 0 symlinks, nlink==1)
     under datasets/MaritimeRealHazy/{train,val,test}/<source>/<filename>.
  4. Verify all 1,515 files readable, 0 symlinks, 0 zero-byte files, 0 cluster overlap,
     0 SHA-256 overlap, and write clean manifests ({train,val,test}.txt, split_manifest.csv,
     split_summary.json, review_audit/).
"""
import csv
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import cv2

cv2.setNumThreads(0)

REPO_ROOT = Path('/home/xieyuhang/Learn/BasicSR')
V3_ROOT = REPO_ROOT / 'datasets/MaritimeRealHazy_V3_Staging'
V4_ROOT = REPO_ROOT / 'datasets/MaritimeRealHazy_V4'
OUT_ROOT = REPO_ROOT / 'datasets/MaritimeRealHazy'

V3_MASTER_CSV = V3_ROOT / 'manifests/all_candidates_final_3folders.csv'
V4_4F_CSV = V4_ROOT / 'manifests/v4_final_4folder_manifest.csv'
RESCUE_JSON = V4_ROOT / 'manifests/v4_lowfade1223_rescue_review.json'

SEED = 20261210


def check_readable(path_str: str):
    im = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if im is None or im.shape[0] < 16 or im.shape[1] < 16:
        return (path_str, False, 0, 0)
    return (path_str, True, int(im.shape[1]), int(im.shape[0]))


def quantiles(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {}
    return {
        'min': round(s[0], 4),
        'p10': round(s[int(0.10 * (n - 1))], 4),
        'p25': round(s[int(0.25 * (n - 1))], 4),
        'p50': round(s[int(0.50 * (n - 1))], 4),
        'p75': round(s[int(0.75 * (n - 1))], 4),
        'p90': round(s[int(0.90 * (n - 1))], 4),
        'max': round(s[-1], 4),
        'mean': round(sum(s) / n, 4),
    }


def allocate_stratified_clusters(clusters, target_val: int, target_test: int, seed: int):
    """Stratified cluster-grouped random allocation into val/test/train with exact counts."""
    rng = random.Random(seed)

    # Compute FADE tertile thresholds on the pool being split
    all_fades = sorted(float(r['fade_384']) for cl in clusters for r in cl['items'])
    t1 = all_fades[len(all_fades) // 3]
    t2 = all_fades[(2 * len(all_fades)) // 3]

    def fade_bin(cl):
        mf = sum(float(r['fade_384']) for r in cl['items']) / len(cl['items'])
        if mf < t1:
            return 'light'
        if mf < t2:
            return 'moderate'
        return 'dense'

    strata = defaultdict(list)
    for cl in clusters:
        src = Counter(r['source'] for r in cl['items']).most_common(1)[0][0]
        fb = fade_bin(cl)
        cl['stratum'] = '%s__%s' % (src, fb)
        strata[cl['stratum']].append(cl)

    total_n = sum(len(cl['items']) for cl in clusters)
    val_rate = target_val / float(total_n)
    test_rate = target_test / float(total_n)

    val_cls = []
    test_cls = []
    train_cls = []
    val_n = 0
    test_n = 0

    # First pass: stratified allocation per (source, fade_bin)
    # Use deterministic shuffled stratum order so rounding bias doesn't favor alphabetical sources
    stratum_keys = sorted(strata.keys())
    rng.shuffle(stratum_keys)

    # Track fractional residuals for clean global balancing
    rem_val_err = 0.0
    rem_test_err = 0.0

    for sk in stratum_keys:
        cls_in = list(strata[sk])
        rng.shuffle(cls_in)
        sn = sum(len(c['items']) for c in cls_in)
        want_v = sn * val_rate + rem_val_err
        want_t = sn * test_rate + rem_test_err

        got_v = 0
        got_t = 0
        for c in cls_in:
            sz = len(c['items'])
            # Decide whether adding to val or test reduces error
            # Only put into val/test if cluster fits cleanly (sz <= 5) and moves closer to quota
            err_v_if = abs((got_v + sz) - want_v)
            err_v_no = abs(got_v - want_v)
            err_t_if = abs((got_t + sz) - want_t)
            err_t_no = abs(got_t - want_t)

            gain_v = err_v_no - err_v_if
            gain_t = err_t_no - err_t_if

            if gain_v > 0 and gain_v >= gain_t and (val_n + sz) <= target_val + 2:
                val_cls.append(c)
                got_v += sz
                val_n += sz
            elif gain_t > 0 and (test_n + sz) <= target_test + 2:
                test_cls.append(c)
                got_t += sz
                test_n += sz
            else:
                train_cls.append(c)

        rem_val_err = want_v - got_v
        rem_test_err = want_t - got_t

    # Second pass: fine-tune exact target_val and target_test using singletons
    def move_singleton(src_list, dst_list, count_needed):
        moved = 0
        # Shuffle indices to keep randomness
        idxs = [i for i, c in enumerate(src_list) if len(c['items']) == 1]
        rng.shuffle(idxs)
        picked = set(idxs[:count_needed])
        kept_src = []
        for i, c in enumerate(src_list):
            if i in picked:
                dst_list.append(c)
                moved += 1
            else:
                kept_src.append(c)
        src_list[:] = kept_src
        return moved

    if val_n > target_val:
        val_n -= move_singleton(val_cls, train_cls, val_n - target_val)
    elif val_n < target_val:
        val_n += move_singleton(train_cls, val_cls, target_val - val_n)

    if test_n > target_test:
        test_n -= move_singleton(test_cls, train_cls, test_n - target_test)
    elif test_n < target_test:
        test_n += move_singleton(train_cls, test_cls, target_test - test_n)

    assert sum(len(c['items']) for c in val_cls) == target_val
    assert sum(len(c['items']) for c in test_cls) == target_test
    assert sum(len(c['items']) for c in train_cls) == total_n - target_val - target_test
    return train_cls, val_cls, test_cls


def main():
    dry_run = '--dry-run' in sys.argv

    # 1. Load metadata
    v3_by_dst = {}
    with open(V3_MASTER_CSV, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            v3_by_dst[r['final_dst_rel']] = r

    with open(V4_4F_CSV, encoding='utf-8') as f:
        v4_rows = list(csv.DictReader(f))

    rescue_data = json.loads(RESCUE_JSON.read_text(encoding='utf-8'))
    rescued = rescue_data.get('rescued', {})

    kept = []
    used_rescued = set()
    for r in v4_rows:
        orig_top = r['top_folder']
        if orig_top in ('train', 'val', 'test'):
            is_rescued = 0
            rescue_tag = ''
        elif r['reject_bucket'] == '04_low_fade_lt195':
            k = '%s/%s' % (r['source'], r['filename'])
            if k not in rescued:
                continue
            used_rescued.add(k)
            is_rescued = 1
            rescue_tag = rescued[k]
        else:
            continue

        src_file = V4_ROOT / r['path_rel']
        assert src_file.is_file(), 'Missing source file in V4: %s' % src_file
        v3m = v3_by_dst[r['staging_rel']]
        assert not v3m.get('v3_leak_tag'), 'Leak tag present: %s' % r['path_rel']

        kept.append({
            'src_abs': str(src_file),
            'source': r['source'],
            'filename': r['filename'],
            'rel_path': '%s/%s' % (r['source'], r['filename']),
            'fade_384': '%.4f' % float(r['fade_384']),
            'musiq': '%.2f' % float(r['musiq']),
            'v3_scene_cluster_id': r['v3_scene_cluster_id'],
            'v3_cropped': r['v3_cropped'],
            'v4_cropped': r['v4_cropped'],
            'rescued_from_lowfade': str(is_rescued),
            'rescue_tag': rescue_tag,
            'orig_v4_folder': orig_top if not is_rescued else 'reject/04_low_fade_lt195',
            'sha256_16': v3m['sha256_16'],
            'dhash64': v3m['dhash64'],
        })

    assert len(used_rescued) == len(rescued), 'Unmatched rescue keys!'
    total_n = len(kept)
    print('[LOAD] Total 100%% human-verified images: %d (V4 active=%d + rescued=%d)' % (
        total_n, total_n - len(used_rescued), len(used_rescued)))
    assert total_n == 1515, 'Expected 1515, got %d' % total_n

    # Verify globally unique rel_path and sha256_16
    assert len({x['rel_path'] for x in kept}) == total_n, 'Duplicate rel_path!'
    assert len({x['sha256_16'] for x in kept}) == total_n, 'Duplicate sha256_16!'

    # 2. Group by scene cluster
    cl_map = defaultdict(list)
    for x in kept:
        cid = x['v3_scene_cluster_id'] or ('SINGLE_' + x['rel_path'])
        cl_map[cid].append(x)

    mega_clusters = []
    splittable_clusters = []
    for cid, items in sorted(cl_map.items()):
        entry = {'cid': cid, 'items': items}
        if len(items) > 10:
            mega_clusters.append(entry)
        else:
            splittable_clusters.append(entry)

    mega_n = sum(len(c['items']) for c in mega_clusters)
    print('[CLUSTERS] total=%d, mega(>10, locked to train)=%d (%d imgs), splittable=%d (%d imgs)' % (
        len(cl_map), len(mega_clusters), mega_n, len(splittable_clusters), total_n - mega_n))

    # Exact 8:1:1 targets
    target_train = int(round(total_n * 0.8))  # 1212
    rem = total_n - target_train               # 303
    target_val = rem // 2                      # 151
    target_test = rem - target_val             # 152
    assert target_train + target_val + target_test == total_n

    tr_s, va_s, te_s = allocate_stratified_clusters(
        splittable_clusters, target_val=target_val, target_test=target_test, seed=SEED
    )
    split_clusters = {
        'train': mega_clusters + tr_s,
        'val': va_s,
        'test': te_s,
    }

    records = []
    by_split = {'train': [], 'val': [], 'test': []}
    for sp in ('train', 'val', 'test'):
        for cl in split_clusters[sp]:
            for x in cl['items']:
                rec = dict(x)
                rec['split'] = sp
                records.append(rec)
                by_split[sp].append(rec)

    # 3. Verify counts, ratios, zero cluster overlap, zero sha256 overlap
    assert len(by_split['train']) == target_train
    assert len(by_split['val']) == target_val
    assert len(by_split['test']) == target_test

    cl_sets = {sp: {x['v3_scene_cluster_id'] for x in by_split[sp] if x['v3_scene_cluster_id']} for sp in ('train', 'val', 'test')}
    sha_sets = {sp: {x['sha256_16'] for x in by_split[sp]} for sp in ('train', 'val', 'test')}
    assert not (cl_sets['train'] & cl_sets['val'])
    assert not (cl_sets['train'] & cl_sets['test'])
    assert not (cl_sets['val'] & cl_sets['test'])
    assert not (sha_sets['train'] & sha_sets['val'])
    assert not (sha_sets['train'] & sha_sets['test'])
    assert not (sha_sets['val'] & sha_sets['test'])

    print('[SPLIT] train=%d (%.2f%%), val=%d (%.2f%%), test=%d (%.2f%%), cluster_overlap=0, sha_overlap=0' % (
        len(by_split['train']), 100.0 * len(by_split['train']) / total_n,
        len(by_split['val']), 100.0 * len(by_split['val']) / total_n,
        len(by_split['test']), 100.0 * len(by_split['test']) / total_n,
    ))
    for sp in ('train', 'val', 'test'):
        fvals = [float(x['fade_384']) for x in by_split[sp]]
        mvals = [float(x['musiq']) for x in by_split[sp]]
        fq = quantiles(fvals)
        mq = quantiles(mvals)
        sc = Counter(x['source'] for x in by_split[sp])
        resc_n = sum(int(x['rescued_from_lowfade']) for x in by_split[sp])
        print('  [%5s] n=%4d rescued=%2d FADE(mean=%.3f p50=%.3f p10-90=%.2f-%.2f) MUSIQ(mean=%.1f) top5=%s' % (
            sp, len(by_split[sp]), resc_n, fq['mean'], fq['p50'], fq['p10'], fq['p90'], mq['mean'], sc.most_common(5)))

    if dry_run:
        print('[DRY-RUN] Passed all checks! Exiting without writing disk.')
        return

    # 4. Materialize standalone real copies (0 symlinks, nlink == 1) into staging dir
    tmp_root = REPO_ROOT / 'datasets/_MaritimeRealHazy_build_tmp'
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    for sub in ('train', 'val', 'test', 'manifests/review_audit'):
        (tmp_root / sub).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    dst_paths = []
    for rec in records:
        real_src = os.path.realpath(rec['src_abs'])
        dst = tmp_root / rec['split'] / rec['rel_path']
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(real_src, str(dst))
        dst_paths.append(str(dst))

    print('[COPY] Copied %d standalone files in %.2fs' % (len(dst_paths), time.time() - t0))

    # 5. Verify readability, 0 symlinks, nlink == 1, 0 zero-byte files
    symlinks = 0
    nlink_gt1 = 0
    zero_bytes = 0
    total_bytes = 0
    for p_str in dst_paths:
        p = Path(p_str)
        if p.is_symlink():
            symlinks += 1
        st = p.stat()
        if st.st_nlink > 1:
            nlink_gt1 += 1
        if st.st_size == 0:
            zero_bytes += 1
        total_bytes += st.st_size

    bad = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for p_str, ok, w, h in pool.map(check_readable, dst_paths):
            if not ok:
                bad.append(p_str)

    print('[VERIFY] count=%d symlinks=%d nlink>1=%d zero_bytes=%d unreadable=%d size=%.1f MB' % (
        len(dst_paths), symlinks, nlink_gt1, zero_bytes, len(bad), total_bytes / (1024.0 * 1024.0)))
    assert len(dst_paths) == 1515 and symlinks == 0 and nlink_gt1 == 0 and zero_bytes == 0 and not bad

    # 6. Write clean manifests
    mani_dir = tmp_root / 'manifests'
    for sp in ('train', 'val', 'test'):
        rels = sorted(x['rel_path'] for x in by_split[sp])
        (mani_dir / ('%s.txt' % sp)).write_text('\n'.join(rels) + '\n', encoding='utf-8')

    fieldnames = [
        'split', 'rel_path', 'source', 'filename', 'fade_384', 'musiq',
        'v3_scene_cluster_id', 'v3_cropped', 'v4_cropped',
        'rescued_from_lowfade', 'rescue_tag', 'orig_v4_folder',
        'sha256_16', 'dhash64',
    ]
    records_sorted = sorted(records, key=lambda x: (x['split'], x['rel_path']))
    with open(mani_dir / 'split_manifest.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records_sorted:
            w.writerow({k: r[k] for k in fieldnames})

    # Preserve priors JSON & human review history
    for fn in ('real_haze_priors_v4.json',):
        src_p = V4_ROOT / 'manifests' / fn
        if src_p.is_file():
            shutil.copy2(str(src_p), str(mani_dir / fn))
    for fn in (
        'v4_curated_manual_review.json',
        'v4_chosen801_manual_review.json',
        'v4_lowfade1223_rescue_review.json',
        'v4_final_4folder_summary.json',
    ):
        src_p = V4_ROOT / 'manifests' / fn
        if src_p.is_file():
            shutil.copy2(str(src_p), str(mani_dir / 'review_audit' / fn))

    summary = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'dataset_name': 'MaritimeRealHazy',
        'seed': SEED,
        'ratio_target': '8:1:1 (cluster-aware stratified)',
        'total_images': total_n,
        'total_size_mb': round(total_bytes / (1024.0 * 1024.0), 2),
        'symlinks': 0,
        'hardlinks_shared': 0,
        'unreadable_files': 0,
        'cluster_overlap_across_splits': 0,
        'sha256_overlap_across_splits': 0,
        'owh_real_test_leakage': 0,
        'splits': {
            sp: {
                'count': len(by_split[sp]),
                'ratio_pct': round(100.0 * len(by_split[sp]) / total_n, 2),
                'clusters': len(cl_sets[sp]),
                'rescued_from_lowfade': sum(int(x['rescued_from_lowfade']) for x in by_split[sp]),
                'fade_384': quantiles([float(x['fade_384']) for x in by_split[sp]]),
                'musiq': quantiles([float(x['musiq']) for x in by_split[sp]]),
                'sources': dict(Counter(x['source'] for x in by_split[sp]).most_common()),
            }
            for sp in ('train', 'val', 'test')
        },
        'mega_clusters_locked_in_train': [
            {'cluster_id': c['cid'], 'size': len(c['items']), 'source': c['items'][0]['source']}
            for c in mega_clusters
        ],
    }
    (mani_dir / 'split_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )

    # 7. Atomically move into datasets/MaritimeRealHazy
    if OUT_ROOT.exists():
        backup = REPO_ROOT / ('datasets/_MaritimeRealHazy_prev_%d' % int(time.time()))
        shutil.move(str(OUT_ROOT), str(backup))
    shutil.move(str(tmp_root), str(OUT_ROOT))
    print('[DONE] Built standalone dataset at %s (train=%d, val=%d, test=%d, %.1f MB, 0 symlinks)!' % (
        OUT_ROOT, target_train, target_val, target_test, total_bytes / (1024.0 * 1024.0)))


if __name__ == '__main__':
    main()
