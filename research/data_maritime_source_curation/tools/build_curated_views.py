#!/usr/bin/env python3
"""Apply transparent multi-stage maritime curation & real-hazy harvesting rules to
`merged_audit.csv` and materialize traceable per-source symlink trees + manifests.

Re-running with different CLI thresholds rebuilds all symlink trees & manifests in ~3 seconds
without re-running any GPU inference!
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict


def fval(row, key, default=0.0):
    v = row.get(key, '')
    if v == '' or v is None:
        return default
    try:
        return float(v)
    except Exception:
        return default


def safe_link_name(rel_path: str) -> str:
    # Preserve original folder hierarchy in filename so zero collisions & 100% traceable
    return rel_path.replace(os.sep, '__').replace('/', '__')


def assign_holdout_group(source: str, rel_path: str) -> str:
    """Group frames by scene/sequence/prefix for leak-free holdout splitting."""
    norm = rel_path.replace('\\', '/')
    parts = norm.split('/')
    if source == 'lars_v1':
        # e.g. images/val/davimar_seq_01_00012.jpg -> sequence prefix before last underscore
        stem = os.path.splitext(parts[-1])[0]
        toks = stem.split('_')
        return '_'.join(toks[:-1]) if len(toks) > 1 else stem
    if source in ('modd2_keyframes', 'mvtd_keyframes', 'multiaqua_sample'):
        stem = os.path.splitext(parts[-1])[0]
        return stem.split('__')[0]
    if len(parts) >= 2:
        return parts[-2]
    stem = os.path.splitext(parts[-1])[0]
    return stem[:6]


def is_holdout_scene(source: str, rel_path: str) -> bool:
    """Deterministic scene-level downstream holdout (~10% of LaRS val / clean sequences)."""
    norm = rel_path.replace('\\', '/')
    if source == 'lars_v1':
        # Hold out LaRS official val split (has pixel-level masks!) strictly for downstream evaluation!
        return '/val/' in f'/{norm}' or norm.startswith('val/')
    return False


HAZY_ONLY_SOURCES = {
    'foggy_shipinsseg_realfog',
    'owh_accv2020_natural_test',
    'ots_sea_real',
}


def classify_row(row, cfg):
    """Return (final_bucket, primary_reason, all_reasons_list)."""
    reasons = []
    src = row['source']
    readable = int(fval(row, 'readable', 0))
    if readable != 1:
        return 'rejected_audit/corrupt_or_unreadable', 'corrupt_or_unreadable', ['corrupt_or_unreadable']

    min_side = fval(row, 'min_side', 0)
    ar = fval(row, 'aspect_ratio', 1.0)
    border = fval(row, 'black_border_frac', 0.0)
    luma_mean = fval(row, 'luma_mean', 0.5)
    luma_std = fval(row, 'luma_std', 0.15)
    very_dark = fval(row, 'very_dark_frac', 0.0)
    overexp = fval(row, 'overexp_frac', 0.0)
    sky_sat = fval(row, 'sky_sat_mean', 0.15)
    sky_br = fval(row, 'sky_b_minus_r', 0.0)
    sky_overexp = fval(row, 'sky_overexp_frac', 0.0)
    sharp = fval(row, 'top20_sharpness', 0.0)
    fade = fval(row, 'fade_384', -1.0)
    ship_max = fval(row, 'ship_max_ratio', 0.0)
    ship_union = fval(row, 'ship_union_ratio', 0.0)
    non_mar = fval(row, 'non_maritime_obj_ratio', 0.0)
    p_mar = fval(row, 'p_maritime', 0.5)
    p_night = fval(row, 'p_night', 0.0)
    p_rain = fval(row, 'p_rain', 0.0)
    p_hazy_zs = fval(row, 'p_hazy_zs', 0.0)
    p_ovc = fval(row, 'p_overcast_vs_sunny', 0.5)
    p_hq = fval(row, 'p_natural_hq', 0.5)
    p_hazy_16 = fval(row, 'p_hazy_016d', -1.0)
    musiq = fval(row, 'musiq', 50.0)
    leak_tag = row.get('leak_tag', '')
    dup_type = row.get('dup_type', '')

    # Exclude known synthetic hazy folders (e.g. OTS_SEA hazy/ if present — keep ONLY clear/real!)
    rel_lower = row.get('rel_path', '').replace('\\', '/').lower()
    if src == 'ots_sea' and ('/hazy/' in f'/{rel_lower}' or 'haze' in rel_lower.split('/')[0]):
        return 'rejected_audit/synthetic_hazy_source', 'synthetic_hazy_source', ['synthetic_hazy_source']

    # Exclude non-RGB sensor streams in MULTIAQUA (grayscale fisheye & purple raw polarization camera)
    if src == 'multiaqua_sample' and ('stereo_front_left' in rel_lower or 'polarization_camera' in rel_lower):
        return 'rejected_audit/non_rgb_sensor_stream', 'non_rgb_sensor_stream', ['non_rgb_sensor_stream']

    # 1. Test leakage & deduplication
    test_leak_tags = {'OWH_real_test', 'OWH_Dense_test_clear', 'OWH_Moderate_test_clear', 'OWH_Mist_test_clear', 'OWI_val'}
    if leak_tag in test_leak_tags:
        return 'rejected_audit/duplicate_or_test_leakage', f'leak:{leak_tag}', [f'leak:{leak_tag}']
    if dup_type:
        return 'rejected_audit/duplicate_or_test_leakage', dup_type, [dup_type]

    # 2. Resolution & geometry (enforce landscape/square orientation ar >= min_ar to drop stock portraits)
    if min_side < cfg.min_side or ar < cfg.min_ar or ar > cfg.max_ar:
        return 'rejected_audit/low_resolution', 'low_resolution_or_aspect', ['low_resolution_or_aspect']
    if border > cfg.max_border_frac:
        return 'rejected_audit/low_quality_or_blur', 'heavy_letterbox_border', ['heavy_letterbox_border']

    # 3. Night / dark twilight exclusion
    if p_night > cfg.max_p_night or luma_mean < cfg.min_luma or very_dark > cfg.max_very_dark:
        return 'rejected_audit/night_or_dark', 'night_or_dark', ['night_or_dark']

    # 4. Severe rain / wet lens exclusion
    if p_rain > cfg.max_p_rain:
        return 'rejected_audit/rain_or_glare', 'rain_or_wet_lens', ['rain_or_wet_lens']

    # 5. Branch A: Real Maritime Hazy Harvesting!
    # Checked with slightly relaxed p_maritime (>= 0.30) because thick sea fog obscures water texture.
    # Uses domain-invariant (fade_384, p_hazy_zs) — NOT OWH-overfit p_hazy_016d!
    is_high_hazy = (
        (fade >= cfg.real_hazy_fade_high and p_hazy_zs >= cfg.real_hazy_p_zs_mid)
        or (fade >= cfg.real_hazy_fade_mid and p_hazy_zs >= cfg.real_hazy_p_zs_high)
        or (fade >= 3.00 and p_hazy_zs >= 0.42)
    )
    is_mild_hazy = (not is_high_hazy) and (
        (fade >= cfg.mild_hazy_fade and p_hazy_zs >= cfg.real_hazy_p_zs_mid)
        or (p_hazy_zs >= 0.52 and fade >= 1.20)
        or (fade >= 2.25 and p_hazy_zs >= 0.38)
    )

    if is_high_hazy or is_mild_hazy:
        if p_mar < cfg.real_hazy_min_p_maritime or non_mar > cfg.max_non_maritime_obj:
            return 'rejected_audit/non_maritime_or_indoor', 'non_maritime_hazy', ['non_maritime_hazy']
        # Must not overlap with OWI_train either (100% brand-new real hazy supplement!)
        if leak_tag == 'OWI_train':
            return 'rejected_audit/duplicate_or_test_leakage', 'overlap_OWI_train', ['overlap_OWI_train']
        if musiq < cfg.real_hazy_min_musiq or luma_std < 0.035:
            return 'rejected_audit/low_quality_or_blur', 'low_quality_hazy', ['low_quality_hazy']
        if ship_max > cfg.real_hazy_max_ship:
            return 'rejected_audit/ship_dominated_closeup', 'ship_dominated_hazy', ['ship_dominated_hazy']
        if is_high_hazy:
            return 'curated_real_hazy/high_conf_real_hazy', 'harvested_real_hazy', ['harvested_real_hazy']
        return 'curated_real_hazy/mild_hazy_review', 'harvested_mild_hazy', ['harvested_mild_hazy']

    # Never route explicit real-fog source datasets into curated_clear!
    if src in HAZY_ONLY_SOURCES:
        if leak_tag == 'OWI_train':
            return 'rejected_audit/duplicate_or_test_leakage', 'overlap_OWI_train', ['overlap_OWI_train']
        if ship_max > cfg.real_hazy_max_ship:
            return 'rejected_audit/ship_dominated_closeup', 'ship_dominated_hazy_src', ['ship_dominated_hazy_src']
        if p_mar >= cfg.real_hazy_min_p_maritime and musiq >= cfg.real_hazy_min_musiq and p_hazy_zs >= 0.32:
            return 'curated_real_hazy/mild_hazy_review', 'hazy_source_mild_review', ['hazy_source_mild_review']
        return 'rejected_audit/low_quality_or_blur', 'hazy_source_excluded_from_clear', ['hazy_source_excluded_from_clear']

    # 6. Non-maritime / indoor / satellite / land-vehicle / selfie exclusion for clear branch
    if p_mar < cfg.min_p_maritime or non_mar > cfg.max_non_maritime_obj:
        return 'rejected_audit/non_maritime_or_indoor', 'non_maritime_scene', ['non_maritime_scene']

    # 7. Branch B: Clean Haze-Free Maritime Source Curation
    # 7a. Ship dominance check (YOLO11m)
    if ship_max > cfg.clear_max_ship_single or ship_union > cfg.clear_max_ship_union:
        return 'rejected_audit/ship_dominated_closeup', 'ship_dominated_closeup', ['ship_dominated_closeup']

    # 7b. Quality, sharpness & glare/overexposure checks
    if overexp > cfg.max_overexp_frac or luma_mean > cfg.max_luma:
        return 'rejected_audit/rain_or_glare', 'severe_overexposure_or_glare', ['severe_overexposure_or_glare']
    if musiq < cfg.clear_min_musiq or sharp < cfg.clear_min_sharpness or p_hq < cfg.clear_min_p_hq:
        return 'rejected_audit/low_quality_or_blur', 'low_quality_or_blur', ['low_quality_or_blur']

    # 7c. Residual haze safety margin (2D boundary protecting clean overcast open sea while blocking mild haze!)
    is_residual_haze = (
        (p_hazy_zs > cfg.clear_max_p_hazy_zs)
        or (fade > cfg.clear_max_fade)
        or (fade > 1.70 and p_hazy_zs > 0.38)
    )
    if is_residual_haze:
        if leak_tag == 'OWI_train':
            return 'rejected_audit/duplicate_or_test_leakage', 'overlap_OWI_train', ['overlap_OWI_train']
        return 'curated_real_hazy/mild_hazy_review', 'borderline_residual_haze', ['borderline_residual_haze']

    # 7d. Downstream evaluation holdout isolation (e.g. LaRS val scenes with pixel masks)
    if is_holdout_scene(src, row['rel_path']):
        return 'curated_clear/holdout_downstream_eval', 'downstream_holdout_clear', ['downstream_holdout_clear']

    # 7e. Lighting stratification: Tier A (Overcast / Cloudy / Soft Neutral Daylight - PRIMARY)
    #     vs Tier B (Bright Blue-Sky Sunny - SECONDARY/OPTIONAL)
    # Note: white/gray overcast skies can have high top-30% luminance (sky_overexp) with near-zero saturation
    # and high p_overcast; only treat sky_overexp as sunny glare when NOT strongly overcast!
    is_bright_sunny = (
        (sky_sat > cfg.tierA_max_sky_sat and sky_br > cfg.tierA_max_sky_br)
        or (p_ovc < cfg.tierA_min_p_overcast)
        or (sky_sat > cfg.tierA_hard_sky_sat)
        or (sky_overexp > cfg.tierA_max_sky_overexp and p_ovc < 0.65)
        or (sky_overexp > 0.65)
    )
    if not is_bright_sunny:
        return 'curated_clear/tierA_overcast_neutral', 'accepted_tierA_overcast_neutral', ['accepted_tierA_overcast_neutral']
    return 'curated_clear/tierB_bright_sunny', 'accepted_tierB_bright_sunny', ['accepted_tierB_bright_sunny']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--merged-csv', required=True)
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool')
    # Geometry & quality
    ap.add_argument('--min-side', type=int, default=448)
    ap.add_argument('--min-ar', type=float, default=0.90)
    ap.add_argument('--max-ar', type=float, default=2.60)
    ap.add_argument('--max-border-frac', type=float, default=0.35)
    # Day/rain/maritime
    ap.add_argument('--max-p-night', type=float, default=0.45)
    ap.add_argument('--min-luma', type=float, default=0.20)
    ap.add_argument('--max-luma', type=float, default=0.86)
    ap.add_argument('--max-very-dark', type=float, default=0.45)
    ap.add_argument('--max-p-rain', type=float, default=0.58)
    ap.add_argument('--min-p-maritime', type=float, default=0.36)
    ap.add_argument('--real-hazy-min-p-maritime', type=float, default=0.30)
    ap.add_argument('--max-non-maritime-obj', type=float, default=0.25)
    # Ship dominance (YOLO11m)
    ap.add_argument('--clear-max-ship-single', type=float, default=0.32)
    ap.add_argument('--clear-max-ship-union', type=float, default=0.42)
    ap.add_argument('--real-hazy-max-ship', type=float, default=0.45)
    # Clear quality (rely primarily on objective MUSIQ + sharpness + border; light p_hq floor for artifacts)
    ap.add_argument('--max-overexp-frac', type=float, default=0.25)
    ap.add_argument('--clear-min-musiq', type=float, default=50.0)
    ap.add_argument('--clear-min-sharpness', type=float, default=0.0010)
    ap.add_argument('--clear-min-p-hq', type=float, default=0.10)
    # Haze separation (calibrated on domain-invariant FADE_384 + CLIP-RN101 Zero-Shot)
    ap.add_argument('--clear-max-fade', type=float, default=2.05)
    ap.add_argument('--clear-max-p-hazy-zs', type=float, default=0.44)
    ap.add_argument('--real-hazy-fade-high', type=float, default=2.15)
    ap.add_argument('--real-hazy-fade-mid', type=float, default=1.65)
    ap.add_argument('--mild-hazy-fade', type=float, default=1.45)
    ap.add_argument('--real-hazy-p-zs-high', type=float, default=0.55)
    ap.add_argument('--real-hazy-p-zs-mid', type=float, default=0.47)
    ap.add_argument('--real-hazy-min-musiq', type=float, default=35.0)
    # Overcast/neutral (Tier A) vs bright sunny (Tier B)
    ap.add_argument('--tierA-max-sky-sat', type=float, default=0.22)
    ap.add_argument('--tierA-hard-sky-sat', type=float, default=0.28)
    ap.add_argument('--tierA-max-sky-br', type=float, default=0.14)
    ap.add_argument('--tierA-min-p-overcast', type=float, default=0.45)
    ap.add_argument('--tierA-max-sky-overexp', type=float, default=0.30)
    args = ap.parse_args()

    with open(args.merged_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    print(f'[views] Loaded {len(rows)} rows from {args.merged_csv}', flush=True)

    # Clean existing symlink view directories only (NEVER touch raw_sources or _archives!)
    for top in ('curated_clear', 'curated_real_hazy', 'rejected_audit'):
        d = os.path.join(args.pool_root, top)
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    manifests_dir = os.path.join(args.pool_root, 'manifests')
    os.makedirs(manifests_dir, exist_ok=True)

    bucket_counts = Counter()
    source_bucket = defaultdict(Counter)
    bucket_rows = defaultdict(list)

    for row in rows:
        bucket, reason, _ = classify_row(row, args)
        row['final_bucket'] = bucket
        row['decision_reason'] = reason
        bucket_counts[bucket] += 1
        source_bucket[row['source']][bucket] += 1
        bucket_rows[bucket].append(row)

        # Create traceable relative symlink inside <pool_root>/<bucket>/<source>/<safe_name>
        dst_dir = os.path.join(args.pool_root, bucket, row['source'])
        os.makedirs(dst_dir, exist_ok=True)
        link_name = safe_link_name(row['rel_path'])
        dst_path = os.path.join(dst_dir, link_name)
        src_abs = row['abs_path']
        if os.path.lexists(dst_path):
            # Disambiguate if rare collision
            stem, ext = os.path.splitext(link_name)
            dst_path = os.path.join(dst_dir, f"{stem}_{row.get('sha256_16','')[:6]}{ext}")
        rel_target = os.path.relpath(src_abs, dst_dir)
        os.symlink(rel_target, dst_path)
        row['view_link'] = os.path.relpath(dst_path, args.pool_root)

    # Save master audit CSV
    out_audit_csv = os.path.join(manifests_dir, 'all_images_audit.csv')
    fieldnames = list(rows[0].keys()) if rows else []
    with open(out_audit_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Save per-bucket text manifests (relative to pool_root, sorted)
    manifest_map = {
        'curated_clear_tierA_overcast_neutral.txt': 'curated_clear/tierA_overcast_neutral',
        'curated_clear_tierB_bright_sunny.txt': 'curated_clear/tierB_bright_sunny',
        'curated_clear_holdout_downstream_eval.txt': 'curated_clear/holdout_downstream_eval',
        'curated_real_hazy_high_conf.txt': 'curated_real_hazy/high_conf_real_hazy',
        'curated_real_hazy_mild_review.txt': 'curated_real_hazy/mild_hazy_review',
    }
    for fn, bkey in manifest_map.items():
        lines = sorted(r['view_link'] for r in bucket_rows.get(bkey, []))
        with open(os.path.join(manifests_dir, fn), 'w', encoding='utf-8') as f:
            for ln in lines:
                f.write(ln + '\n')

    summary = {
        'total_images_audited': len(rows),
        'thresholds': vars(args),
        'bucket_totals': dict(sorted(bucket_counts.items())),
        'per_source_breakdown': {s: dict(sorted(c.items())) for s, c in sorted(source_bucket.items())},
    }
    summary_path = os.path.join(manifests_dir, 'curation_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print('\n=== CURATION SUMMARY ===')
    for k, v in sorted(bucket_counts.items()):
        print(f'  {k:46s}: {v:6d}')
    print('\n=== PER-SOURCE KEY BUCKETS ===')
    hdr = f"{'source':24s} | {'total':>6s} | {'tierA':>6s} | {'tierB':>6s} | {'hold':>5s} | {'hazyH':>5s} | {'hazyM':>5s} | {'ship':>6s} | {'qual':>5s} | {'dup/lk':>6s}"
    print(hdr)
    print('-' * len(hdr))
    for s in sorted(source_bucket.keys()):
        c = source_bucket[s]
        tot = sum(c.values())
        print(
            f"{s:24s} | {tot:6d} | "
            f"{c['curated_clear/tierA_overcast_neutral']:6d} | "
            f"{c['curated_clear/tierB_bright_sunny']:6d} | "
            f"{c['curated_clear/holdout_downstream_eval']:5d} | "
            f"{c['curated_real_hazy/high_conf_real_hazy']:5d} | "
            f"{c['curated_real_hazy/mild_hazy_review']:5d} | "
            f"{c['rejected_audit/ship_dominated_closeup']:6d} | "
            f"{c['rejected_audit/low_quality_or_blur']:5d} | "
            f"{c['rejected_audit/duplicate_or_test_leakage']:6d}"
        )


if __name__ == '__main__':
    main()
