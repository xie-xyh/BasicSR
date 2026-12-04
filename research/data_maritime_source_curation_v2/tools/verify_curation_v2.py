#!/usr/bin/env python3
"""Programmatic integrity & zero-leakage verification gate for `datasets/MaritimeSourcePool_V2/`."""
import argparse
import csv
import json
import os
import random
from collections import Counter

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2')
    ap.add_argument('--out-json', default='/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation_v2/verification_v2_report.json')
    ap.add_argument('--sample-decode', type=int, default=200)
    args = ap.parse_args()

    man_dir = os.path.join(args.pool_root, 'manifests')
    audit_csv = os.path.join(man_dir, 'all_images_audit_v2.csv')
    sum_json = os.path.join(man_dir, 'curation_v2_summary.json')
    crop_csv = os.path.join(man_dir, 'border_crop_plan.csv')

    with open(audit_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    with open(sum_json, 'r', encoding='utf-8') as f:
        summary = json.load(f)

    errors = []

    # 1. Count all symlinks on disk across clear_for_synthesis / real_hazy / rejected_audit
    disk_buckets = Counter()
    broken_links = []
    all_links = []
    for top in ('clear_for_synthesis', 'real_hazy', 'rejected_audit'):
        root_d = os.path.join(args.pool_root, top)
        if not os.path.isdir(root_d):
            errors.append(f'Missing top dir: {top}')
            continue
        for dp, _, fns in os.walk(root_d):
            for fn in fns:
                fp = os.path.join(dp, fn)
                rel = os.path.relpath(fp, args.pool_root)
                # bucket is everything before /<source>/<filename>
                parts = rel.split(os.sep)
                bkey = os.sep.join(parts[:-2])
                disk_buckets[bkey] += 1
                all_links.append(fp)
                if not os.path.exists(fp):
                    broken_links.append(rel)

    csv_buckets = Counter(r['v2_final_bucket'] for r in rows)
    json_buckets = summary.get('bucket_totals', {})

    count_mismatches = {}
    for k in sorted(set(disk_buckets) | set(csv_buckets) | set(json_buckets)):
        d_c, c_c, j_c = disk_buckets.get(k, 0), csv_buckets.get(k, 0), json_buckets.get(k, 0)
        if not (d_c == c_c == j_c):
            count_mismatches[k] = {'disk': d_c, 'csv': c_c, 'json': j_c}
    if count_mismatches:
        errors.append(f'Bucket count mismatches: {len(count_mismatches)}')
    if broken_links:
        errors.append(f'Broken symlinks: {len(broken_links)}')

    # 2. Zero test leakage, zero duplicates, zero confirmed synthetic twins in kept pools
    kept_clear = {'clear_for_synthesis/clean_ready', 'clear_for_synthesis/border_crop_needed',
                  'clear_for_synthesis/manual_review_borderline', 'clear_for_synthesis/holdout_downstream_eval'}
    kept_real = {'real_hazy/verified_clean', 'real_hazy/verified_border_crop'}
    test_leaks = {'OWH_real_test', 'OWH_Dense_test_clear', 'OWH_Moderate_test_clear', 'OWH_Mist_test_clear', 'OWI_val'}

    leak_violations = 0
    dup_violations = 0
    twin_violations = 0
    ocr_missing_in_kept = 0
    sha_seen = set()
    sha_dups = 0
    for r in rows:
        b = r['v2_final_bucket']
        if b in kept_clear or b in kept_real or b.startswith('real_hazy/manual_review_suspicious/'):
            lt = r.get('v2_leak_tag', '')
            if lt in test_leaks or (b in kept_real and lt == 'OWI_train'):
                leak_violations += 1
            if r.get('v2_dup_type', ''):
                dup_violations += 1
            twin_flag = str(r.get('v2_twin_clear_confirmed', '0')) == '1'
            twin_ncc = float(r.get('v2_twin_ncc') or 0.0)
            twin_match = r.get('v2_twin_match', '')
            twin_src = twin_match.split('/')[0] if '/' in twin_match else ''
            is_hard_twin = twin_flag and twin_ncc >= 0.87 and twin_src not in ('', r['source'], 'small_shipinsseg')
            is_soft_twin = twin_flag and (not is_hard_twin) and twin_src not in ('', r['source'], 'small_shipinsseg')
            if is_hard_twin or (is_soft_twin and b in (kept_clear | kept_real)):
                twin_violations += 1
            if (b in kept_clear or b in kept_real) and str(r.get('ocr_ok', '0')) != '1':
                ocr_missing_in_kept += 1
            sh = r.get('sha256_16', '')
            if sh in sha_seen:
                sha_dups += 1
            elif sh:
                sha_seen.add(sh)
    if leak_violations:
        errors.append(f'Test/OWI leakage violations: {leak_violations}')
    if dup_violations or sha_dups:
        errors.append(f'Duplicate violations: dup_flag={dup_violations}, sha={sha_dups}')
    if twin_violations:
        errors.append(f'Confirmed synthetic twin leaked into kept/review pools: {twin_violations}')
    if ocr_missing_in_kept:
        errors.append(f'Kept images missing OCR watermark check: {ocr_missing_in_kept}')

    # 3. Verify border_crop_plan.csv geometry
    crop_bad = 0
    crop_rows = 0
    if os.path.isfile(crop_csv):
        with open(crop_csv, 'r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                crop_rows += 1
                x1, y1, x2, y2 = int(r['x1']), int(r['y1']), int(r['x2']), int(r['y2'])
                ow, oh = int(r['orig_w']), int(r['orig_h'])
                if not (0 <= x1 < x2 <= ow and 0 <= y1 < y2 <= oh and min(x2 - x1, y2 - y1) >= 440):
                    crop_bad += 1
    if crop_bad:
        errors.append(f'Invalid border crop geometries: {crop_bad}')

    # 4. Random decode check
    rng = random.Random(42)
    kept_links = [
        os.path.join(args.pool_root, r['v2_view_link'])
        for r in rows
        if r['v2_final_bucket'] in kept_clear or r['v2_final_bucket'] in kept_real
    ]
    sample_n = min(args.sample_decode, len(kept_links))
    sampled = rng.sample(kept_links, sample_n) if sample_n > 0 else []
    decode_ok = 0
    decode_fail = []
    for p in sampled:
        im = cv2.imread(p)
        if im is not None and im.ndim == 3 and im.shape[0] >= 448 and im.shape[1] >= 448:
            decode_ok += 1
        else:
            decode_fail.append(p)
    if decode_fail:
        errors.append(f'Decode failures in random sample: {len(decode_fail)}')

    report = {
        'status': 'passed' if not errors else 'failed',
        'errors': errors,
        'total_audited': len(rows),
        'total_symlinks_on_disk': len(all_links),
        'broken_symlinks': len(broken_links),
        'count_mismatches': count_mismatches,
        'leak_violations': leak_violations,
        'dup_violations': dup_violations,
        'sha_dups_in_kept': sha_dups,
        'twin_violations': twin_violations,
        'ocr_missing_in_kept': ocr_missing_in_kept,
        'border_crop_rows': crop_rows,
        'border_crop_invalid': crop_bad,
        'random_decode_checked': sample_n,
        'random_decode_passed': decode_ok,
        'bucket_totals': dict(sorted(csv_buckets.items())),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
