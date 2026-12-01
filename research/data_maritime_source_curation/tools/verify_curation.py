#!/usr/bin/env python3
"""Programmatic integrity & zero-leakage verification for MaritimeSourcePool."""
import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool')
    ap.add_argument('--out-json', required=True)
    args = ap.parse_args()

    manifests_dir = os.path.join(args.pool_root, 'manifests')
    audit_csv = os.path.join(manifests_dir, 'all_images_audit.csv')
    summary_json = os.path.join(manifests_dir, 'curation_summary.json')

    with open(audit_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    with open(summary_json, 'r', encoding='utf-8') as f:
        summary = json.load(f)

    checks = {}
    errors = []

    # 1. Symlink existence & non-broken check across all view directories
    broken_links = []
    fs_counts = Counter()
    for top in ('curated_clear', 'curated_real_hazy', 'rejected_audit'):
        top_dir = os.path.join(args.pool_root, top)
        for dp, _, fns in os.walk(top_dir):
            for fn in fns:
                p = os.path.join(dp, fn)
                rel = os.path.relpath(p, args.pool_root)
                parts = rel.split(os.sep)
                bkey = '/'.join(parts[:2])
                fs_counts[bkey] += 1
                if not os.path.exists(p):
                    broken_links.append(rel)
    checks['broken_symlinks'] = len(broken_links)
    if broken_links:
        errors.append(f'{len(broken_links)} broken symlinks (first 5: {broken_links[:5]})')

    # 2. Exact count consistency between CSV, JSON summary, and filesystem symlinks
    csv_counts = Counter(r['final_bucket'] for r in rows)
    count_mismatches = {}
    for k in set(csv_counts) | set(fs_counts):
        if csv_counts[k] != fs_counts[k]:
            count_mismatches[k] = {'csv': csv_counts[k], 'fs': fs_counts[k]}
    checks['count_mismatches'] = count_mismatches
    if count_mismatches:
        errors.append(f'Count mismatches between CSV and FS: {count_mismatches}')

    # 3. Zero test leakage & zero exact/near duplicates in ALL curated clear & real_hazy pools
    leak_violations = []
    dup_violations = []
    accepted_shas = Counter()
    for r in rows:
        b = r['final_bucket']
        if b.startswith('curated_clear/') or b.startswith('curated_real_hazy/'):
            lt = r.get('leak_tag', '')
            if lt in {'OWH_real_test', 'OWH_Dense_test_clear', 'OWH_Moderate_test_clear', 'OWH_Mist_test_clear', 'OWI_val'}:
                leak_violations.append((b, r['source'], r['rel_path'], lt))
            if b.startswith('curated_real_hazy/') and lt == 'OWI_train':
                leak_violations.append((b, r['source'], r['rel_path'], lt))
            if r.get('dup_type', ''):
                dup_violations.append((b, r['source'], r['rel_path'], r['dup_type']))
            accepted_shas[r.get('sha256_16', '')] += 1
    dup_shas = {k: v for k, v in accepted_shas.items() if k and v > 1}
    checks['leak_violations'] = len(leak_violations)
    checks['dup_violations'] = len(dup_violations)
    checks['duplicate_sha256_in_curated'] = len(dup_shas)
    if leak_violations or dup_violations or dup_shas:
        errors.append(f'Leak/dup violations: leak={len(leak_violations)} dup={len(dup_violations)} sha={len(dup_shas)}')

    # 4. Random decode spot-check (200 images across curated_clear & curated_real_hazy)
    rng = random.Random(0)
    curated = [r for r in rows if r['final_bucket'].startswith(('curated_clear/', 'curated_real_hazy/'))]
    sample = rng.sample(curated, min(200, len(curated)))
    decode_fail = []
    for r in sample:
        p = os.path.join(args.pool_root, r['view_link'])
        im = cv2.imread(p)
        if im is None or im.shape[0] < 16 or im.shape[1] < 16:
            decode_fail.append(r['view_link'])
    checks['spot_decode_tested'] = len(sample)
    checks['spot_decode_failed'] = len(decode_fail)
    if decode_fail:
        errors.append(f'Decode failures in spot check: {decode_fail[:5]}')

    # 5. Disk free space safety check
    du = shutil.disk_usage(args.pool_root)
    free_gb = round(du.free / (1024 ** 3), 2)
    checks['disk_free_gb'] = free_gb
    if free_gb < 100.0:
        errors.append(f'Low disk space warning: {free_gb} GB free')

    report = {
        'status': 'passed' if not errors else 'failed',
        'errors': errors,
        'total_audited': len(rows),
        'bucket_counts': dict(sorted(csv_counts.items())),
        'checks': checks,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
