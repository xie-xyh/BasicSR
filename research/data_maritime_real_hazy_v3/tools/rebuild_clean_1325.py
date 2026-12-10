#!/usr/bin/env python3
"""Remove the 190 manually rejected images from datasets/MaritimeRealHazy (no reject/ folder,
no symlinks), randomly shuffle & cluster-stratify the remaining 1,325 100% verified images
into exact 8:1:1 splits (train=1,060, val=132, test=133), rebuild train_balanced.txt,
and verify 0 symlinks, 0 unreadable, 0 cluster overlap, 0 SHA-256 overlap.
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

REPO = Path('/home/xieyuhang/Learn/BasicSR')
ROOT = REPO / 'datasets/MaritimeRealHazy'
MANI = ROOT / 'manifests'
OLD_CSV = MANI / 'split_manifest.csv'
REV_JSON = MANI / 'final1515_manual_review.json'

SEED = 20261211


def check_readable(p_str: str):
    im = cv2.imread(p_str, cv2.IMREAD_COLOR)
    ok = (im is not None) and (im.shape[0] >= 16) and (im.shape[1] >= 16)
    return p_str, ok


def quantiles(vals):
    s = sorted(vals)
    n = len(s)
    if not n:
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
    rng = random.Random(seed)
    all_fades = sorted(float(r['fade_384']) for cl in clusters for r in cl['items'])
    t1 = all_fades[len(all_fades) // 3]
    t2 = all_fades[(2 * len(all_fades)) // 3]

    def fade_bin(cl):
        mf = sum(float(r['fade_384']) for r in cl['items']) / len(cl['items'])
        return 'light' if mf < t1 else ('moderate' if mf < t2 else 'dense')

    strata = defaultdict(list)
    for cl in clusters:
        src = Counter(r['source'] for r in cl['items']).most_common(1)[0][0]
        strata['%s__%s' % (src, fade_bin(cl))].append(cl)

    total_n = sum(len(cl['items']) for cl in clusters)
    val_rate = target_val / float(total_n)
    test_rate = target_test / float(total_n)

    val_cls, test_cls, train_cls = [], [], []
    val_n = test_n = 0
    rem_val_err = rem_test_err = 0.0

    keys = sorted(strata.keys())
    rng.shuffle(keys)
    for sk in keys:
        cls_in = list(strata[sk])
        rng.shuffle(cls_in)
        sn = sum(len(c['items']) for c in cls_in)
        want_v = sn * val_rate + rem_val_err
        want_t = sn * test_rate + rem_test_err
        got_v = got_t = 0
        for c in cls_in:
            sz = len(c['items'])
            gv = abs(got_v - want_v) - abs((got_v + sz) - want_v)
            gt = abs(got_t - want_t) - abs((got_t + sz) - want_t)
            if gv > 0 and gv >= gt and (val_n + sz) <= target_val + 2:
                val_cls.append(c); got_v += sz; val_n += sz
            elif gt > 0 and (test_n + sz) <= target_test + 2:
                test_cls.append(c); got_t += sz; test_n += sz
            else:
                train_cls.append(c)
        rem_val_err = want_v - got_v
        rem_test_err = want_t - got_t

    def move_singletons(src_list, dst_list, k):
        idxs = [i for i, c in enumerate(src_list) if len(c['items']) == 1]
        rng.shuffle(idxs)
        picked = set(idxs[:k])
        kept_src = []
        moved = 0
        for i, c in enumerate(src_list):
            if i in picked:
                dst_list.append(c); moved += 1
            else:
                kept_src.append(c)
        src_list[:] = kept_src
        return moved

    if val_n > target_val:
        val_n -= move_singletons(val_cls, train_cls, val_n - target_val)
    elif val_n < target_val:
        val_n += move_singletons(train_cls, val_cls, target_val - val_n)

    if test_n > target_test:
        test_n -= move_singletons(test_cls, train_cls, test_n - target_test)
    elif test_n < target_test:
        test_n += move_singletons(train_cls, test_cls, target_test - test_n)

    assert sum(len(c['items']) for c in val_cls) == target_val
    assert sum(len(c['items']) for c in test_cls) == target_test
    assert sum(len(c['items']) for c in train_cls) == total_n - target_val - target_test
    return train_cls, val_cls, test_cls


def main():
    rows = list(csv.DictReader(open(OLD_CSV, encoding='utf-8')))
    rej = json.loads(REV_JSON.read_text(encoding='utf-8')).get('rejected', {})

    kept = []
    matched_rej = set()
    for r in rows:
        old_id = '%s/%s' % (r['split'], r['rel_path'])
        if old_id in rej:
            matched_rej.add(old_id)
            continue
        src_p = ROOT / old_id
        assert src_p.is_file(), 'Missing file: %s' % src_p
        rec = dict(r)
        rec['old_abs'] = str(src_p)
        kept.append(rec)

    assert len(matched_rej) == len(rej), 'Unmatched rej keys: %d vs %d' % (len(matched_rej), len(rej))
    total_n = len(kept)
    print('[LOAD] prev=%d rejected=%d kept=%d' % (len(rows), len(rej), total_n))
    assert total_n == len(rows) - len(rej)

    # Cluster grouping
    cl_map = defaultdict(list)
    for x in kept:
        cid = x['v3_scene_cluster_id'] or ('SINGLE_' + x['rel_path'])
        cl_map[cid].append(x)

    mega = [{'cid': cid, 'items': items} for cid, items in sorted(cl_map.items()) if len(items) > 10]
    splittable = [{'cid': cid, 'items': items} for cid, items in sorted(cl_map.items()) if len(items) <= 10]

    target_train = int(round(total_n * 0.8))
    rem = total_n - target_train
    target_val = rem // 2
    target_test = rem - target_val
    assert target_train + target_val + target_test == total_n

    tr_s, va_s, te_s = allocate_stratified_clusters(splittable, target_val, target_test, SEED)
    by_split = {'train': [], 'val': [], 'test': []}
    records = []
    for sp, clist in [('train', mega + tr_s), ('val', va_s), ('test', te_s)]:
        for cl in clist:
            for x in cl['items']:
                rec = dict(x)
                rec['split'] = sp
                by_split[sp].append(rec)
                records.append(rec)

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

    # Build cleanly into tmp dir using standalone copies (0 symlinks, nlink == 1)
    tmp_root = REPO / 'datasets/_MaritimeRealHazy_1325_tmp'
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    for sub in ('train', 'val', 'test', 'manifests/review_audit'):
        (tmp_root / sub).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    dst_paths = []
    for rec in records:
        dst = tmp_root / rec['split'] / rec['rel_path']
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(os.path.realpath(rec['old_abs']), str(dst))
        dst_paths.append(str(dst))

    bad = []
    symlinks = nlink_gt1 = zero_b = total_b = 0
    for ps in dst_paths:
        p = Path(ps)
        if p.is_symlink():
            symlinks += 1
        st = p.stat()
        if st.st_nlink > 1:
            nlink_gt1 += 1
        if st.st_size == 0:
            zero_b += 1
        total_b += st.st_size
    with ThreadPoolExecutor(max_workers=3) as pool:
        for ps, ok in pool.map(check_readable, dst_paths):
            if not ok:
                bad.append(ps)
    print('[VERIFY] count=%d symlinks=%d nlink>1=%d zero=%d bad=%d size=%.1f MB (%.2fs)' % (
        len(dst_paths), symlinks, nlink_gt1, zero_b, len(bad), total_b / (1024 * 1024), time.time() - t0))
    assert len(dst_paths) == total_n and symlinks == 0 and nlink_gt1 == 0 and zero_b == 0 and not bad

    # Write manifests
    new_mani = tmp_root / 'manifests'
    for sp in ('train', 'val', 'test'):
        rels = sorted(x['rel_path'] for x in by_split[sp])
        (new_mani / ('%s.txt' % sp)).write_text('\n'.join(rels) + '\n', encoding='utf-8')

    # Balanced train list for Stage-2 LoRA
    minor_sources = {
        'foggy_shipinsseg_realfog', 'wsodd', 'small_shipinsseg', 'marishipinsseg',
        'marine_obj_insseg', 'lars_v1', 'mvtd_keyframes', 'shore_livecams',
        'mcships_lite', 'ots_sea_clean', 'waterscenes_mini', 'ots_sea_real',
    }
    bal = []
    for r in by_split['train']:
        fade = float(r['fade_384'])
        if r['v3_scene_cluster_id'] == 'v3sc_00415':
            w = 1
        else:
            w = 3 if fade >= 3.0 else (2 if fade >= 2.2 else 1)
            if r['source'] in minor_sources:
                w = min(4, w + 1)
        bal.extend([r['rel_path']] * w)
    random.Random(SEED).shuffle(bal)
    (new_mani / 'train_balanced.txt').write_text('\n'.join(bal) + '\n', encoding='utf-8')
    print('[BALANCED] train_balanced.txt entries=%d' % len(bal))

    fieldnames = [
        'split', 'rel_path', 'source', 'filename', 'fade_384', 'musiq',
        'v3_scene_cluster_id', 'v3_cropped', 'v4_cropped',
        'rescued_from_lowfade', 'rescue_tag', 'orig_v4_folder',
        'sha256_16', 'dhash64',
    ]
    records_sorted = sorted(records, key=lambda x: (x['split'], x['rel_path']))
    with open(new_mani / 'split_manifest.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records_sorted:
            w.writerow({k: r[k] for k in fieldnames})

    # Preserve priors & audit JSONs
    if (MANI / 'real_haze_priors_v4.json').is_file():
        shutil.copy2(str(MANI / 'real_haze_priors_v4.json'), str(new_mani / 'real_haze_priors_v4.json'))
    if (MANI / 'review_audit').is_dir():
        for fp in (MANI / 'review_audit').iterdir():
            if fp.is_file():
                shutil.copy2(str(fp), str(new_mani / 'review_audit' / fp.name))
    shutil.copy2(str(REV_JSON), str(new_mani / 'review_audit' / 'final1515_manual_review.json'))

    summary = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'dataset_name': 'MaritimeRealHazy',
        'seed': SEED,
        'ratio_target': '8:1:1 (cluster-aware stratified)',
        'total_images': total_n,
        'rejected_removed': len(rej),
        'total_size_mb': round(total_b / (1024 * 1024), 2),
        'symlinks': 0,
        'hardlinks_shared': 0,
        'unreadable_files': 0,
        'cluster_overlap_across_splits': 0,
        'sha256_overlap_across_splits': 0,
        'splits': {
            sp: {
                'count': len(by_split[sp]),
                'ratio_pct': round(100.0 * len(by_split[sp]) / total_n, 2),
                'clusters': len(cl_sets[sp]),
                'fade_384': quantiles([float(x['fade_384']) for x in by_split[sp]]),
                'musiq': quantiles([float(x['musiq']) for x in by_split[sp]]),
                'sources': dict(Counter(x['source'] for x in by_split[sp]).most_common()),
            }
            for sp in ('train', 'val', 'test')
        },
        'train_balanced_entries': len(bal),
    }
    (new_mani / 'split_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    # Atomic swap
    trash = REPO / ('datasets/_MaritimeRealHazy_old_%d' % int(time.time()))
    shutil.move(str(ROOT), str(trash))
    shutil.move(str(tmp_root), str(ROOT))
    shutil.rmtree(trash)
    print('[DONE] Clean MaritimeRealHazy rebuilt: train=%d val=%d test=%d (total=%d, 0 symlinks, no reject/)' % (
        len(by_split['train']), len(by_split['val']), len(by_split['test']), total_n))


if __name__ == '__main__':
    main()
