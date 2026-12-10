#!/usr/bin/env python3
"""Atomically reorganize datasets/MaritimeRealHazy_V4 into 4 clean folders:
  - train/   (1,238 = 440 train_chosen kept + 798 train_curated clean kept)
  - val/     (97 = 120 - 23 chosen801 recheck rejected)
  - test/    (124 = 150 - 26 chosen801 recheck rejected)
  - reject/  (4,378 across 5 organized sub-buckets)
      01_manual_review_1593_rej/{no_haze,blur}/<source>/<file>   (795)
      02_v3_v4_prior_rejected/<orig_bucket>/<source>/<file>      (2,146)
      03_cluster_leak_excluded/<source>/<file>                   (74)
      04_low_fade_lt195/<source>/<file>                          (1,223)
      05_chosen801_recheck_rej/{val,test,train_chosen}/<src>/<f> (140)

Verifies exact 5,837 accounting, 0 collisions, 0 broken links, 0 zero-byte files,
and 0 scene-cluster overlap across train/val/test (and between 04_low_fade_lt195 and val/test)
BEFORE atomically swapping directories.
"""
import csv
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path('/home/xieyuhang/Learn/BasicSR')
V3_ROOT = REPO_ROOT / 'datasets/MaritimeRealHazy_V3_Staging'
V4_ROOT = REPO_ROOT / 'datasets/MaritimeRealHazy_V4'
MANI_DIR = V4_ROOT / 'manifests'

V3_MASTER_CSV = V3_ROOT / 'manifests/all_candidates_final_3folders.csv'
V4_SPLIT_CSV = MANI_DIR / 'split_manifest_v4.csv'
REV_1593_JSON = MANI_DIR / 'v4_curated_manual_review.json'
REV_801_JSON = MANI_DIR / 'v4_chosen801_manual_review.json'

REASON_DIR_MAP = {
    '无雾': 'no_haze',
    '糊图': 'blur',
    '水印': 'watermark',
    '假雾': 'fake_fog',
    '非海面': 'non_maritime',
}


def link_file(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    real_src = Path(os.path.realpath(str(src)))
    if not real_src.is_file():
        raise FileNotFoundError('Missing resolved source file: %s (from %s)' % (real_src, src))
    try:
        os.link(str(real_src), str(dst))
    except OSError:
        os.symlink(str(real_src), str(dst))


def main():
    dry_run = '--dry-run' in sys.argv

    # 1. Load manifests and review JSONs
    with open(V3_MASTER_CSV, encoding='utf-8') as f:
        v3_rows = list(csv.DictReader(f))
    with open(V4_SPLIT_CSV, encoding='utf-8') as f:
        v4_split_rows = list(csv.DictReader(f))

    rev_1593 = json.loads(REV_1593_JSON.read_text(encoding='utf-8')).get('rejected', {})
    rev_801 = json.loads(REV_801_JSON.read_text(encoding='utf-8')).get('rejected', {})

    print('[LOAD] v3_master=%d, v4_split=%d, rev_1593_rej=%d, rev_801_rej=%d' % (
        len(v3_rows), len(v4_split_rows), len(rev_1593), len(rev_801)))
    assert len(v3_rows) == 5837, 'Expected 5837 rows in V3 master, got %d' % len(v3_rows)

    split_by_staging = {}
    for r in v4_split_rows:
        st_rel = r['staging_rel']
        assert st_rel not in split_by_staging, 'Duplicate staging_rel in v4_split: %s' % st_rel
        split_by_staging[st_rel] = r

    # 2. Classify all 5,837 images
    records = []
    seen_dst = set()
    used_rev_1593 = set()
    used_rev_801 = set()

    for r in v3_rows:
        staging_rel = r['final_dst_rel']
        final_top = r['final_top']
        src = r['source']
        fname = os.path.basename(staging_rel)
        fade_val = float(r.get('fade_384') or 0.0)
        musiq_val = float(r.get('musiq') or 0.0)
        cluster_id = r.get('v3_scene_cluster_id', '')
        v3_crop = str(r.get('v3_cropped', '0'))
        v4_crop = str(r.get('v4_cropped', '0'))

        sp_row = split_by_staging.get(staging_rel)
        top_folder = ''
        reject_bucket = ''
        path_rel = ''
        manual_reason = ''
        orig_split = sp_row['split'] if sp_row else ''

        if final_top == 'rejected':
            # staging_rel looks like: rejected/<subbucket>/<source>/<filename>
            parts = staging_rel.split('/')
            assert parts[0] == 'rejected' and len(parts) >= 4, 'Unexpected rejected path: %s' % staging_rel
            sub_after_rej = '/'.join(parts[1:])
            top_folder = 'reject'
            reject_bucket = '02_v3_v4_prior_rejected'
            path_rel = 'reject/02_v3_v4_prior_rejected/%s' % sub_after_rej
            manual_reason = r.get('final_reason', 'v3_v4_prior_rejected')
        elif sp_row is None:
            # Clean/chosen in V3_Staging but excluded from V4 split due to val/test cluster overlap
            top_folder = 'reject'
            reject_bucket = '03_cluster_leak_excluded'
            path_rel = 'reject/03_cluster_leak_excluded/%s/%s' % (src, fname)
            manual_reason = 'cluster_overlap_with_val_or_test'
        else:
            rel_v4 = sp_row['rel_v4']
            sp = sp_row['split']
            in_cur = sp_row['in_curated'] == '1'
            if final_top == 'chosen':
                orig_folder = 'train_chosen' if sp == 'train' else sp
                key801 = '%s/%s' % (orig_folder, rel_v4)
                if key801 in rev_801:
                    used_rev_801.add(key801)
                    top_folder = 'reject'
                    reject_bucket = '05_chosen801_recheck_rej'
                    path_rel = 'reject/05_chosen801_recheck_rej/%s/%s' % (orig_folder, rel_v4)
                    manual_reason = rev_801[key801]
                else:
                    top_folder = 'train' if sp == 'train' else sp
                    path_rel = '%s/%s' % (top_folder, rel_v4)
                    manual_reason = 'kept_chosen801'
            elif final_top == 'clean':
                assert sp == 'train', 'Unexpected non-train clean row: %s' % staging_rel
                if not in_cur:
                    top_folder = 'reject'
                    reject_bucket = '04_low_fade_lt195'
                    path_rel = 'reject/04_low_fade_lt195/%s' % rel_v4
                    manual_reason = 'low_fade_lt195'
                else:
                    if rel_v4 in rev_1593:
                        used_rev_1593.add(rel_v4)
                        rsn = rev_1593[rel_v4]
                        rsn_dir = REASON_DIR_MAP.get(rsn, 'other')
                        top_folder = 'reject'
                        reject_bucket = '01_manual_review_1593_rej'
                        path_rel = 'reject/01_manual_review_1593_rej/%s/%s' % (rsn_dir, rel_v4)
                        manual_reason = rsn
                    else:
                        top_folder = 'train'
                        path_rel = 'train/%s' % rel_v4
                        manual_reason = 'kept_curated1593'
            else:
                raise ValueError('Unknown final_top: %s' % final_top)

        assert path_rel not in seen_dst, 'Destination collision: %s' % path_rel
        seen_dst.add(path_rel)

        src_abs = V3_ROOT / staging_rel
        assert src_abs.exists(), 'Missing V3_Staging file: %s' % src_abs

        records.append({
            'top_folder': top_folder,
            'reject_bucket': reject_bucket,
            'path_rel': path_rel,
            'source': src,
            'filename': fname,
            'fade_384': '%.4f' % fade_val,
            'musiq': '%.2f' % musiq_val,
            'v3_scene_cluster_id': cluster_id,
            'v3_cropped': v3_crop,
            'v4_cropped': v4_crop,
            'orig_final_top': final_top,
            'orig_split': orig_split,
            'manual_reason': manual_reason,
            'staging_rel': staging_rel,
        })

    # Verify every single manual rejection key was matched
    unmatched_1593 = set(rev_1593.keys()) - used_rev_1593
    unmatched_801 = set(rev_801.keys()) - used_rev_801
    assert not unmatched_1593, 'Unmatched 1593 review keys: %d (%s)' % (len(unmatched_1593), list(unmatched_1593)[:5])
    assert not unmatched_801, 'Unmatched 801 review keys: %d (%s)' % (len(unmatched_801), list(unmatched_801)[:5])

    # 3. Verify counts and zero cluster leakage
    top_cnt = Counter(x['top_folder'] for x in records)
    rej_cnt = Counter(x['reject_bucket'] for x in records if x['top_folder'] == 'reject')
    train_origin_cnt = Counter(x['manual_reason'] for x in records if x['top_folder'] == 'train')

    print('[COUNTS] top_folder:', dict(top_cnt))
    print('[COUNTS] train_origin:', dict(train_origin_cnt))
    print('[COUNTS] reject_buckets:', dict(sorted(rej_cnt.items())))

    assert len(records) == 5837
    assert top_cnt['train'] == 1238, 'train=%d' % top_cnt['train']
    assert top_cnt['val'] == 97, 'val=%d' % top_cnt['val']
    assert top_cnt['test'] == 124, 'test=%d' % top_cnt['test']
    assert top_cnt['reject'] == 4378, 'reject=%d' % top_cnt['reject']
    assert rej_cnt['01_manual_review_1593_rej'] == 795
    assert rej_cnt['02_v3_v4_prior_rejected'] == 2146
    assert rej_cnt['03_cluster_leak_excluded'] == 74
    assert rej_cnt['04_low_fade_lt195'] == 1223
    assert rej_cnt['05_chosen801_recheck_rej'] == 140

    cl_train = {x['v3_scene_cluster_id'] for x in records if x['top_folder'] == 'train' and x['v3_scene_cluster_id']}
    cl_val = {x['v3_scene_cluster_id'] for x in records if x['top_folder'] == 'val' and x['v3_scene_cluster_id']}
    cl_test = {x['v3_scene_cluster_id'] for x in records if x['top_folder'] == 'test' and x['v3_scene_cluster_id']}
    cl_04 = {x['v3_scene_cluster_id'] for x in records if x['reject_bucket'] == '04_low_fade_lt195' and x['v3_scene_cluster_id']}

    assert not (cl_train & cl_val), 'Cluster overlap train & val!'
    assert not (cl_train & cl_test), 'Cluster overlap train & test!'
    assert not (cl_val & cl_test), 'Cluster overlap val & test!'
    assert not (cl_04 & cl_val), 'Cluster overlap 04_low_fade & val!'
    assert not (cl_04 & cl_test), 'Cluster overlap 04_low_fade & test!'
    print('[VERIFY] Zero scene-cluster overlap across train/val/test AND between 04_low_fade_lt195 and val/test!')

    # Inspect FADE tiers of 04_low_fade_lt195
    f04 = [float(x['fade_384']) for x in records if x['reject_bucket'] == '04_low_fade_lt195']
    print('[04_LOW_FADE] total=%d, min=%.3f, max=%.3f, >=1.75:%d, [1.55,1.75):%d, <1.55:%d' % (
        len(f04), min(f04), max(f04),
        sum(v >= 1.75 for v in f04),
        sum(1.55 <= v < 1.75 for v in f04),
        sum(v < 1.55 for v in f04),
    ))

    if dry_run:
        print('[DRY-RUN] All assertions passed! Exiting without modifying disk.')
        return

    # 4. Build cleanly in staging temp directory
    tmp_root = V4_ROOT / '_rebuild_4folders_tmp'
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    for d in ('train', 'val', 'test', 'reject'):
        (tmp_root / d).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for rec in records:
        src_abs = V3_ROOT / rec['staging_rel']
        dst_abs = tmp_root / rec['path_rel']
        link_file(src_abs, dst_abs)

    # Verify disk counts, zero broken links, zero 0-byte files inside tmp_root
    disk_total = 0
    broken = 0
    zero_bytes = 0
    per_top_disk = Counter()
    for d in ('train', 'val', 'test', 'reject'):
        for root, _, files in os.walk(tmp_root / d):
            for fn in files:
                p = Path(root) / fn
                disk_total += 1
                per_top_disk[d] += 1
                if not p.is_file():
                    broken += 1
                elif p.stat().st_size == 0:
                    zero_bytes += 1

    print('[TMP_VERIFY] disk_total=%d, broken=%d, zero_bytes=%d, per_top=%s (%.2fs)' % (
        disk_total, broken, zero_bytes, dict(per_top_disk), time.time() - t0))
    assert disk_total == 5837 and broken == 0 and zero_bytes == 0
    assert per_top_disk['train'] == 1238
    assert per_top_disk['val'] == 97
    assert per_top_disk['test'] == 124
    assert per_top_disk['reject'] == 4378

    # 5. Atomic swap old folders -> _old_v4_trash, move new 4 folders into place
    trash_dir = V4_ROOT / '_old_v4_trash'
    if trash_dir.exists():
        shutil.rmtree(trash_dir)
    trash_dir.mkdir(parents=True, exist_ok=True)

    old_dirs = [
        'train', 'val', 'test', 'reject',
        'train_chosen', 'train_curated', 'train_all', 'rejected',
        '.review_thumbs', '.review_thumbs_chosen801',
    ]
    for name in old_dirs:
        p = V4_ROOT / name
        if p.exists():
            shutil.move(str(p), str(trash_dir / name))

    for name in ('train', 'val', 'test', 'reject'):
        shutil.move(str(tmp_root / name), str(V4_ROOT / name))

    shutil.rmtree(tmp_root)
    shutil.rmtree(trash_dir)

    # 6. Archive superseded split txt files into manifests/archive_pre_4folder/
    arch_dir = MANI_DIR / 'archive_pre_4folder'
    arch_dir.mkdir(parents=True, exist_ok=True)
    for old_m in (
        'train_all.txt', 'train_balanced_curated.txt', 'train_chosen.txt',
        'train_curated.txt', 'rejected_consolidated_summary.json',
    ):
        src_m = MANI_DIR / old_m
        if src_m.is_file():
            shutil.move(str(src_m), str(arch_dir / old_m))

    # Write fresh manifests
    fieldnames = [
        'top_folder', 'reject_bucket', 'path_rel', 'source', 'filename',
        'fade_384', 'musiq', 'v3_scene_cluster_id', 'v3_cropped', 'v4_cropped',
        'orig_final_top', 'orig_split', 'manual_reason', 'staging_rel',
    ]
    csv_out = MANI_DIR / 'v4_final_4folder_manifest.csv'
    with open(csv_out, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)

    for sp in ('train', 'val', 'test'):
        rels = sorted(x['path_rel'] for x in records if x['top_folder'] == sp)
        (MANI_DIR / ('%s.txt' % sp)).write_text('\n'.join(rels) + '\n', encoding='utf-8')

    # Source breakdown per active split
    src_breakdown = {
        sp: dict(Counter(x['source'] for x in records if x['top_folder'] == sp).most_common())
        for sp in ('train', 'val', 'test')
    }
    summary = {
        'updated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'grand_total': len(records),
        'folders': {
            'train': top_cnt['train'],
            'val': top_cnt['val'],
            'test': top_cnt['test'],
            'reject': top_cnt['reject'],
        },
        'train_origin': dict(train_origin_cnt),
        'reject_buckets': dict(sorted(rej_cnt.items())),
        'chosen801_recheck_rejected_by_split': dict(Counter(
            x['orig_split'] for x in records if x['reject_bucket'] == '05_chosen801_recheck_rej'
        )),
        'low_fade_lt195_tiers': {
            'ge_1p75': sum(v >= 1.75 for v in f04),
            '1p55_to_1p75': sum(1.55 <= v < 1.75 for v in f04),
            'lt_1p55': sum(v < 1.55 for v in f04),
            'min_fade': round(min(f04), 4),
            'max_fade': round(max(f04), 4),
        },
        'cluster_overlap_train_val_test': 0,
        'cluster_overlap_lowfade04_val_test': 0,
        'broken_links': 0,
        'zero_byte_files': 0,
        'active_source_breakdown': src_breakdown,
    }
    (MANI_DIR / 'v4_final_4folder_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print('[DONE] Rebuilt V4 cleanly into train(1238)/val(97)/test(124)/reject(4378) = 5837!')


if __name__ == '__main__':
    main()
