#!/usr/bin/env python3
"""Build traceable symlink directory views for `datasets/MaritimeSourcePool_V2/`.

Combines V1 signals + V2 SigLIP-SO400M-384 + V2 Objective Physics + Content-Based Synthetic Twin
Checks + Strict Dual-Backbone Dedup + YOLO-Aware RapidOCR Watermark/OSD Localization into cleanly
separated clear-for-synthesis, real-hazy, manual-review, and rejected-audit trees.

Re-running with adjusted CLI thresholds rebuilds all symlink trees & manifests in ~3 seconds
without re-running any GPU/OCR inference.
"""
import argparse
import csv
import json
import os
import re
import shutil
from collections import Counter, defaultdict

_REPEAT_CHAR_RE = re.compile(r'(.)\1{2,}')
_CJK_OR_DIGIT_RE = re.compile(r'[\u4e00-\u9fff0-9©@]|www\.|\.com|\.cn|\.net', re.IGNORECASE)

HAZY_ONLY_RAW_SOURCES = {
    'foggy_shipinsseg_realfog',
    'owh_accv2020_natural_test',
    'ots_sea_real',
}


def fval(row, key, default=0.0):
    v = row.get(key, '')
    if v == '' or v is None:
        return default
    try:
        return float(v)
    except Exception:
        return default


def safe_link_name(rel_path: str) -> str:
    return rel_path.replace(os.sep, '__').replace('/', '__')


def is_holdout_scene(source: str, rel_path: str) -> bool:
    norm = rel_path.replace('\\', '/')
    if source == 'lars_v1':
        return '/val/' in f'/{norm}' or norm.startswith('val/')
    return False


def classify_row_v2(row: dict, cfg):
    """Return (final_bucket, primary_reason, review_note)."""
    src = row['source']
    rel_l = row.get('rel_path', '').replace('\\', '/').lower()

    # =========================================================================
    # Gate 0: Readability, RGB sensor stream, resolution & extreme borders
    # =========================================================================
    if int(fval(row, 'readable', 0)) != 1:
        return 'rejected_audit/01_corrupt_or_non_rgb', 'corrupt_or_unreadable', ''
    if src == 'multiaqua_sample' and ('stereo_front_left' in rel_l or 'polarization_camera' in rel_l):
        return 'rejected_audit/01_corrupt_or_non_rgb', 'non_rgb_sensor_stream', ''

    min_side = fval(row, 'min_side', 0.0)
    ar = fval(row, 'aspect_ratio', 1.0)
    if min_side < cfg.min_side or ar < cfg.min_ar or ar > cfg.max_ar:
        return 'rejected_audit/02_low_resolution_or_aspect', 'low_resolution_or_aspect', ''

    # If SigLIP or physics failed unexpectedly
    if str(row.get('siglip_ok', '0')) != '1' or str(row.get('phys_ok', '0')) != '1':
        return 'rejected_audit/01_corrupt_or_non_rgb', 'v2_feature_unreadable', ''

    raw_wm_zone = row.get('wm_zone_status', '') or 'clean'
    top_bar = fval(row, 'top_bar_frac', 0.0)
    bot_bar = fval(row, 'bot_bar_frac', 0.0)
    left_bar = fval(row, 'left_bar_frac', 0.0)
    right_bar = fval(row, 'right_bar_frac', 0.0)
    max_solid_bar = max(top_bar, bot_bar, left_bar, right_bar)
    ocr_border_cnt = int(fval(row, 'ocr_wm_border_count', 0))

    # Fix #A: Only modd2_keyframes has stereo-rectification white corner wedges;
    # on other sources bright white overcast sky in top corners should NOT trigger border_crop!
    if raw_wm_zone == 'border_removable' and ocr_border_cnt == 0 and max_solid_bar <= 0.004 and src != 'modd2_keyframes':
        wm_zone = 'clean'
    else:
        wm_zone = raw_wm_zone

    # Fix #B: Rely strictly on V2 solid-bar detector (NOT V1's broken black_border_frac which counted white skies)
    if (
        wm_zone == 'border_too_large'
        or top_bar > 0.14 or bot_bar > 0.14 or left_bar > 0.10 or right_bar > 0.10
    ):
        return 'rejected_audit/02_low_resolution_or_aspect', 'excessive_border_or_letterbox', ''

    # =========================================================================
    # Gate 1: Zero test leakage & strict V2 near-duplicate removal
    # =========================================================================
    leak_tag = row.get('v2_leak_tag', '')
    dup_type = row.get('v2_dup_type', '')
    test_leak_tags = {'OWH_real_test', 'OWH_Dense_test_clear', 'OWH_Moderate_test_clear', 'OWH_Mist_test_clear', 'OWI_val'}
    if leak_tag in test_leak_tags:
        return 'rejected_audit/03_duplicate_or_test_leakage', f'leak:{leak_tag}', ''
    if dup_type:
        return 'rejected_audit/03_duplicate_or_test_leakage', dup_type, ''

    # =========================================================================
    # Gate 2: Content-based confirmed synthetic fog (NO filename reliance!)
    # Cross-source high-pass edge NCC >= 0.87 (excluding small_shipinsseg sunset-filter copies of real fog)
    # =========================================================================
    twin_flag = int(fval(row, 'v2_twin_clear_confirmed', 0))
    twin_ncc = fval(row, 'v2_twin_ncc', 0.0)
    twin_match = row.get('v2_twin_match', '')
    twin_src = twin_match.split('/')[0] if '/' in twin_match else ''
    is_hard_synth_twin = (
        twin_flag == 1
        and twin_ncc >= 0.87
        and twin_src != ''
        and twin_src != src
        and twin_src != 'small_shipinsseg'
    )
    is_soft_synth_twin = (
        twin_flag == 1
        and not is_hard_synth_twin
        and twin_src != src
        and twin_src != 'small_shipinsseg'
    )
    if is_hard_synth_twin:
        return 'rejected_audit/05_synthetic_haze_confirmed', 'content_matched_clear_twin', ''

    # Pull V1 + V2 signals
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
    p_mar_v1 = fval(row, 'p_maritime', 0.5)
    p_night_v1 = fval(row, 'p_night', 0.0)
    p_rain_v1 = fval(row, 'p_rain', 0.0)
    p_hazy_v1 = fval(row, 'p_hazy_zs', 0.0)
    p_ovc_v1 = fval(row, 'p_overcast_vs_sunny', 0.5)
    p_hq_v1 = fval(row, 'p_natural_hq', 0.5)
    musiq = fval(row, 'musiq', 50.0)

    p_mar = fval(row, 'v2_p_maritime', 0.5)
    p_wm = fval(row, 'v2_p_center_watermark', 0.0)
    p_lens = fval(row, 'v2_p_lens_dirty_rain', 0.0)
    p_cgi = fval(row, 'v2_p_synthetic_cgi_art', 0.0)
    p_filt = fval(row, 'v2_p_color_filter_cast', 0.0)
    p_sun = fval(row, 'v2_p_harsh_sun_glare', 0.0)
    p_night = fval(row, 'v2_p_night_dark', 0.0)
    p_blur = fval(row, 'v2_p_blur_lowq', 0.0)
    p_fog = fval(row, 'v2_p_real_fog', 0.0)
    p_sfog = fval(row, 'v2_p_synth_fog_fake', 0.0)

    ch_diff = fval(row, 'rgb_ch_diff_mean', 20.0)
    ch_p95 = fval(row, 'rgb_ch_diff_p95', 40.0)
    g_cast = fval(row, 'green_cast_idx', 0.0)
    lab_a = fval(row, 'lab_a_mean', 0.0)
    lab_b = fval(row, 'lab_b_mean', 0.0)
    water_glint = fval(row, 'water_glint_frac', 0.0)
    smooth_hf = fval(row, 'smooth_hf', 1.0)
    airlight_bmr = fval(row, 'airlight_bmr', 0.0)
    ocr_tiled_stock = int(fval(row, 'ocr_tiled_stock_kw', 0))
    ocr_center_kw = int(fval(row, 'ocr_wm_center_kw', 0))
    ocr_center_area = fval(row, 'ocr_wm_center_area', 0.0)
    ocr_center_texts = row.get('ocr_wm_center_texts', '') or ''

    # =========================================================================
    # Gate 3: Night / very dark exclusion
    # =========================================================================
    if (
        p_night >= cfg.max_v2_night
        or p_night_v1 > cfg.max_v1_night
        or luma_mean < cfg.min_luma
        or very_dark > cfg.max_very_dark
    ):
        return 'rejected_audit/06_night_or_dark', 'night_or_dark', ''

    # =========================================================================
    # Gate 4: Center unremovable watermark & confirmed 3D CGI / artwork
    # =========================================================================
    # Guard non-keyword ASCII horizon hallucinations / tiny harbor signs when SigLIP sees no watermark
    ocr_center_hard = False
    ocr_center_suspect = False
    if ocr_tiled_stock == 1:
        ocr_center_hard = True
    elif wm_zone == 'center_unremovable':
        has_real_wm_signal = (
            ocr_center_kw >= 1
            or p_wm >= 0.42
            or bool(_CJK_OR_DIGIT_RE.search(ocr_center_texts))
            or ocr_center_area >= 0.015
        )
        is_gibberish_or_tiny_sign = (
            not has_real_wm_signal
            and (bool(_REPEAT_CHAR_RE.search(ocr_center_texts)) or ocr_center_area < 0.012)
        )
        if is_gibberish_or_tiny_sign:
            ocr_center_suspect = True
        else:
            ocr_center_hard = True

    if ocr_center_hard or p_wm >= cfg.reject_center_wm:
        reason = 'ocr_center_or_tiled_stock_watermark' if ocr_center_hard else 'siglip_center_watermark'
        return 'rejected_audit/04_center_watermark_or_cgi', reason, ''
    if p_cgi >= cfg.reject_cgi:
        return 'rejected_audit/04_center_watermark_or_cgi', 'confirmed_cgi_or_artwork', ''

    # =========================================================================
    # Gate 5: Rain & lens water-droplet / condensation smudge contamination
    # =========================================================================
    # Dense real fog naturally triggers moderate V2 lens_dirty_rain (0.52-0.64); route moderate fog to manual review instead of hard reject
    is_dense_fog_like = (fade >= 1.85 and p_fog >= 0.65)
    if is_dense_fog_like:
        is_hard_rain_lens = (p_lens >= 0.72) or (p_lens >= 0.62 and p_rain_v1 >= 0.52)
    else:
        is_hard_rain_lens = (
            p_lens >= cfg.reject_lens_dirty
            or (p_lens >= 0.50 and p_rain_v1 >= 0.50)
            or p_rain_v1 >= cfg.max_v1_rain
        )
    if is_hard_rain_lens:
        return 'rejected_audit/07_rain_or_lens_contamination', 'rain_or_dirty_lens', ''

    # =========================================================================
    # Gate 6: Monochrome B&W, heavy color filters & severe unnatural sensor cast
    # =========================================================================
    # Strict true-grayscale monochrome detector so authentic neutral gray sea fog is preserved
    is_bw_mono = (
        (ch_diff < cfg.min_ch_diff_strict and ch_p95 < 5.0)
        or (ch_diff < cfg.min_ch_diff and ch_p95 < 8.0 and fade < 1.70)
    )
    # CIE Lab quadrant physics: natural cyan/turquoise ocean has lab_a < 0 AND lab_b < 0;
    # broken green sensor white balance (e.g. MODD2) sits in the yellow-green quadrant (lab_a < -9 & lab_b > +1.0)
    is_heavy_cast = (
        (g_cast > cfg.max_green_cast and lab_b > 1.0)
        or (lab_a < cfg.min_lab_a and lab_b > 1.5)
        or (g_cast > 0.095 and p_filt >= 0.58)
        or (lab_a < -16.0 and lab_b > -0.5)
        or (lab_a > cfg.max_lab_a)
    )
    if p_filt >= cfg.reject_filter or is_bw_mono or is_heavy_cast:
        reason = 'bw_monochrome' if is_bw_mono else ('severe_color_cast' if is_heavy_cast else 'color_filter_or_vintage')
        return 'rejected_audit/08_filter_bw_or_color_cast', reason, ''

    # =========================================================================
    # Gate 7: Maritime scene authenticity (coarse shared guard)
    # =========================================================================
    if p_mar < cfg.min_v2_maritime_shared or p_mar_v1 < cfg.min_v1_maritime_shared or non_mar > cfg.max_non_maritime:
        return 'rejected_audit/10_non_maritime_or_indoor', 'non_maritime_or_indoor', ''

    # =========================================================================
    # Gate 8: Branch A — REAL HAZY HARVESTING & AUTHENTICITY VERIFICATION
    # (Judged by content/VLM/optics — NEVER given a free pass by filename/folder!)
    # =========================================================================
    # Enforce objective FADE floor (>= 1.45) so crisp grey-sky overcast photos never enter hazy branch
    is_hazy_cand = (
        (p_fog >= cfg.hazy_cand_min_p_fog and fade >= cfg.hazy_cand_min_fade)
        or (fade >= 1.45 and p_fog >= 0.60 and p_hazy_v1 >= cfg.hazy_cand_min_v1_hazy)
        or (fade >= 2.35 and p_fog >= 0.48 and p_hazy_v1 >= 0.42)
    )
    if is_hazy_cand or src in HAZY_ONLY_RAW_SOURCES:
        # Strict OWI_train zero-overlap for real hazy branch
        if leak_tag == 'OWI_train':
            return 'rejected_audit/03_duplicate_or_test_leakage', 'overlap_OWI_train', ''

        # Real hazy quality & blur floor (user: 不得是低分辨率、模糊、黑暗、图像质量低的)
        if musiq < cfg.real_hazy_min_musiq or p_blur >= cfg.real_hazy_max_blur or luma_std < 0.040:
            return 'rejected_audit/09_low_quality_or_blur', 'low_quality_or_blur_hazy', ''
        if ship_max > cfg.real_hazy_max_ship:
            return 'rejected_audit/12_ship_dominated_closeup', 'ship_dominated_hazy', ''

        # If a sample from a HAZY_ONLY_RAW_SOURCE doesn't even look hazy -> send to overcast/low-haze review (never clear!)
        if not is_hazy_cand:
            return 'real_hazy/manual_review_suspicious/suspect_overcast_or_low_haze', 'hazy_raw_source_weak_fog', 'Check if truly foggy or clear/overcast'

        # High-confidence fog core check FIRST (so flat overcast non-fog goes to overcast review, not synthetic!)
        is_high_conf_fog = (
            p_fog >= cfg.real_high_min_p_fog
            and fade >= cfg.real_high_min_fade
            and p_hazy_v1 >= cfg.real_high_min_v1_hazy
            and p_sun < cfg.real_max_harsh_sun
        )
        # Hard suspicion overrides (CGI / soft twin / dirty lens / faint watermark / green tint / monochrome CCTV)
        if (
            is_soft_synth_twin
            or p_cgi >= cfg.real_suspect_cgi
            or (is_high_conf_fog and p_sfog >= cfg.real_suspect_sfog)
            or (smooth_hf < 0.30 and abs(airlight_bmr) < 0.005)
        ):
            return 'real_hazy/manual_review_suspicious/suspect_synthetic_or_cgi', 'suspect_synthetic_fog_or_cgi', 'Check if synthetic fog, PS edit, or CGI'

        if (
            p_lens >= cfg.real_suspect_lens
            or p_blur >= cfg.real_suspect_blur
        ):
            return 'real_hazy/manual_review_suspicious/suspect_lens_smudge_or_blur', 'suspect_lens_smudge_or_soft', 'Check for lens condensation smear, raindrop, or blur'

        is_near_mono_cctv = (ch_diff < 3.8 and ch_p95 <= 8.5)
        if (
            ocr_center_suspect
            or p_wm >= cfg.real_suspect_wm
            or p_filt >= cfg.real_suspect_filter
            or is_near_mono_cctv
            or (lab_a < cfg.warn_min_lab_a and lab_b > 0.5 and g_cast > 0.025)
            or (g_cast > cfg.warn_max_green_cast and lab_b > 0.5)
        ):
            return 'real_hazy/manual_review_suspicious/suspect_watermark_or_color_cast', 'suspect_wm_or_sensor_cast', 'Check for faint center watermark, monochrome CCTV, or green sensor tint'

        if not is_high_conf_fog:
            return 'real_hazy/manual_review_suspicious/suspect_overcast_or_low_haze', 'mild_or_overcast_borderline', 'Check if genuine sea fog vs flat overcast/empty sea'

        if wm_zone == 'border_removable':
            return 'real_hazy/verified_border_crop', 'verified_real_hazy_border_crop', 'Apply border_crop_plan.csv to remove edge watermark/OSD'
        return 'real_hazy/verified_clean', 'verified_real_hazy_clean', ''

    # =========================================================================
    # Gate 9: Branch B — CLEAR FOR SYNTHESIS (Strict 8-Criteria Filtering)
    # =========================================================================
    # 9a. Tighter maritime check for clear synthesis base
    if p_mar < cfg.clear_min_v2_maritime or p_mar_v1 < cfg.clear_min_v1_maritime:
        return 'rejected_audit/10_non_maritime_or_indoor', 'non_maritime_clear', ''

    # 9b. Ship dominance check (#7)
    if ship_max > cfg.clear_max_ship_single or ship_union > cfg.clear_max_ship_union:
        return 'rejected_audit/12_ship_dominated_closeup', 'ship_dominated_closeup', ''

    # 9c. Quality, blur & sharpness check (#6)
    if (
        musiq < cfg.clear_min_musiq
        or sharp < cfg.clear_min_sharpness
        or p_blur >= cfg.clear_max_blur
        or p_hq_v1 < cfg.clear_min_v1_hq
    ):
        return 'rejected_audit/09_low_quality_or_blur', 'low_quality_or_blur_clear', ''

    # 9d. Strict haze-free safety margin (#4: 本身是雾天)
    # Protect crisp clear overcast scenes (fade <= 1.30) while blocking genuine mist/residual haze
    is_residual_haze = (
        fade > cfg.clear_max_fade
        or (fade > 1.45 and p_fog > cfg.clear_max_v2_fog)
        or (fade > 1.30 and p_hazy_v1 > cfg.clear_max_v1_hazy)
        or (p_fog > 0.72 and p_hazy_v1 > 0.55)
    )
    if is_residual_haze:
        if leak_tag == 'OWI_train':
            return 'rejected_audit/03_duplicate_or_test_leakage', 'overlap_OWI_train', ''
        return 'real_hazy/manual_review_suspicious/suspect_overcast_or_low_haze', 'residual_haze_blocked_from_clear', 'Residual mist/haze excluded from clear base'

    # 9e. Harsh sunlight / glare / non-fog-consistent lighting (#5: 强光、明显不符合雾天常识)
    # Guard overexp & mild blue sky so bright uniform overcast sky is NOT mistaken for sun glare
    is_harsh_sun = (
        p_sun >= cfg.clear_reject_harsh_sun
        or (overexp > cfg.clear_max_overexp and p_ovc_v1 < 0.72)
        or (overexp > 0.38 and p_sun >= 0.35)
        or luma_mean > cfg.clear_max_luma
        or water_glint > cfg.clear_max_water_glint
        or (sky_sat > cfg.clear_reject_sky_sat and sky_br > cfg.clear_reject_sky_br and p_sun >= 0.32)
        or sky_sat > cfg.clear_hard_sky_sat
        or p_ovc_v1 < cfg.clear_min_v1_overcast
        or (sky_overexp > 0.35 and p_ovc_v1 < 0.58)
    )
    if is_harsh_sun:
        return 'rejected_audit/11_harsh_sunlight_or_glare', 'harsh_sun_glare_or_vivid_blue_sky', ''

    # 9f. Downstream evaluation holdout (LaRS val with pixel masks)
    if is_holdout_scene(src, row['rel_path']):
        return 'clear_for_synthesis/holdout_downstream_eval', 'downstream_holdout_clear', ''

    # 9g. Borderline clear manual review (mild sun/glare, mild tint, mild watermark/lens watch, medium ship)
    warn_reasons = []
    if p_sun >= cfg.clear_warn_harsh_sun or sky_sat > cfg.clear_warn_sky_sat or p_ovc_v1 < 0.45:
        warn_reasons.append('mild_daylight_or_blue_sky')
    if (lab_a < cfg.warn_min_lab_a and lab_b > 0.5 and g_cast > 0.025) or (g_cast > cfg.warn_max_green_cast and lab_b > 0.5) or p_filt >= cfg.clear_warn_filter:
        warn_reasons.append('mild_color_cast_or_filter')
    if ocr_center_suspect or p_wm >= cfg.clear_warn_wm or p_lens >= cfg.clear_warn_lens or p_cgi >= cfg.clear_warn_cgi:
        warn_reasons.append('mild_wm_lens_or_cgi_watch')
    if ship_max > cfg.clear_warn_ship_single:
        warn_reasons.append('medium_ship_028_032')

    if warn_reasons:
        return 'clear_for_synthesis/manual_review_borderline', '+'.join(warn_reasons[:2]), 'Inspect borderline clear sample before synthesis'

    if wm_zone == 'border_removable':
        return 'clear_for_synthesis/border_crop_needed', 'accepted_clear_border_crop', 'Apply border_crop_plan.csv to remove edge watermark/OSD'
    return 'clear_for_synthesis/clean_ready', 'accepted_clear_clean_ready', ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--merged-csv', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/manifests/v2_merged_dedup.csv')
    ap.add_argument('--ocr-csv', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/manifests/v2_ocr.csv')
    ap.add_argument('--pool-root', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2')
    # Gate 0: Geometry
    ap.add_argument('--min-side', type=int, default=448)
    ap.add_argument('--min-ar', type=float, default=0.90)
    ap.add_argument('--max-ar', type=float, default=2.60)
    ap.add_argument('--max-border-frac', type=float, default=0.35)
    # Gate 3: Night / dark
    ap.add_argument('--max-v2-night', type=float, default=0.46)
    ap.add_argument('--max-v1-night', type=float, default=0.45)
    ap.add_argument('--min-luma', type=float, default=0.20)
    ap.add_argument('--max-very-dark', type=float, default=0.45)
    # Gate 4: Watermark / CGI (Round-2 calibrated against Plate 10)
    ap.add_argument('--reject-center-wm', type=float, default=0.68)
    ap.add_argument('--reject-cgi', type=float, default=0.74)
    # Gate 5: Rain / dirty lens (Round-2 calibrated against Plate 12)
    ap.add_argument('--reject-lens-dirty', type=float, default=0.58)
    ap.add_argument('--max-v1-rain', type=float, default=0.76)
    # Gate 6: Filter / B&W / color cast (Round-2 calibrated against Plate 13)
    ap.add_argument('--reject-filter', type=float, default=0.82)
    ap.add_argument('--min-ch-diff-strict', type=float, default=1.8)
    ap.add_argument('--min-ch-diff', type=float, default=3.0)
    ap.add_argument('--max-green-cast', type=float, default=0.060)
    ap.add_argument('--min-lab-a', type=float, default=-10.0)
    ap.add_argument('--max-lab-a', type=float, default=12.0)
    ap.add_argument('--warn-min-lab-a', type=float, default=-6.5)
    ap.add_argument('--warn-max-green-cast', type=float, default=0.042)
    # Gate 7: Maritime
    ap.add_argument('--min-v2-maritime-shared', type=float, default=0.82)
    ap.add_argument('--min-v1-maritime-shared', type=float, default=0.28)
    ap.add_argument('--max-non-maritime', type=float, default=0.25)
    # Gate 8: Real hazy branch (Round-2 calibrated against Plates 04-09, 12-13)
    ap.add_argument('--hazy-cand-min-p-fog', type=float, default=0.55)
    ap.add_argument('--hazy-cand-min-fade', type=float, default=1.65)
    ap.add_argument('--hazy-cand-min-v1-hazy', type=float, default=0.50)
    ap.add_argument('--real-hazy-min-musiq', type=float, default=42.0)
    ap.add_argument('--real-hazy-max-blur', type=float, default=0.74)
    ap.add_argument('--real-hazy-max-ship', type=float, default=0.42)
    ap.add_argument('--real-high-min-p-fog', type=float, default=0.62)
    ap.add_argument('--real-high-min-fade', type=float, default=2.05)
    ap.add_argument('--real-high-min-v1-hazy', type=float, default=0.45)
    ap.add_argument('--real-max-harsh-sun', type=float, default=0.32)
    ap.add_argument('--real-suspect-sfog', type=float, default=0.66)
    ap.add_argument('--real-suspect-cgi', type=float, default=0.50)
    ap.add_argument('--real-suspect-lens', type=float, default=0.54)
    ap.add_argument('--real-suspect-blur', type=float, default=0.69)
    ap.add_argument('--real-suspect-wm', type=float, default=0.50)
    ap.add_argument('--real-suspect-filter', type=float, default=0.62)
    # Gate 9: Clear synthesis branch (Round-2 calibrated against Plates 01-03, 09, 14)
    ap.add_argument('--clear-min-v2-maritime', type=float, default=0.87)
    ap.add_argument('--clear-min-v1-maritime', type=float, default=0.36)
    ap.add_argument('--clear-max-ship-single', type=float, default=0.32)
    ap.add_argument('--clear-max-ship-union', type=float, default=0.42)
    ap.add_argument('--clear-warn-ship-single', type=float, default=0.28)
    ap.add_argument('--clear-min-musiq', type=float, default=52.0)
    ap.add_argument('--clear-min-sharpness', type=float, default=0.0012)
    ap.add_argument('--clear-max-blur', type=float, default=0.59)
    ap.add_argument('--clear-min-v1-hq', type=float, default=0.12)
    ap.add_argument('--clear-max-fade', type=float, default=1.85)
    ap.add_argument('--clear-max-v1-hazy', type=float, default=0.46)
    ap.add_argument('--clear-max-v2-fog', type=float, default=0.55)
    ap.add_argument('--clear-reject-harsh-sun', type=float, default=0.44)
    ap.add_argument('--clear-warn-harsh-sun', type=float, default=0.38)
    ap.add_argument('--clear-max-overexp', type=float, default=0.20)
    ap.add_argument('--clear-max-luma', type=float, default=0.85)
    ap.add_argument('--clear-max-water-glint', type=float, default=0.018)
    ap.add_argument('--clear-reject-sky-sat', type=float, default=0.28)
    ap.add_argument('--clear-reject-sky-br', type=float, default=0.14)
    ap.add_argument('--clear-hard-sky-sat', type=float, default=0.38)
    ap.add_argument('--clear-warn-sky-sat', type=float, default=0.22)
    ap.add_argument('--clear-min-v1-overcast', type=float, default=0.35)
    ap.add_argument('--clear-warn-filter', type=float, default=0.62)
    ap.add_argument('--clear-warn-wm', type=float, default=0.50)
    ap.add_argument('--clear-warn-lens', type=float, default=0.50)
    ap.add_argument('--clear-warn-cgi', type=float, default=0.50)
    args = ap.parse_args()

    with open(args.merged_csv, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    print(f'[views_v2] Loaded {len(rows)} rows from {args.merged_csv}', flush=True)

    ocr_map = {}
    ocr_keys = []
    if os.path.isfile(args.ocr_csv):
        with open(args.ocr_csv, 'r', encoding='utf-8') as f:
            orows = list(csv.DictReader(f))
        if orows:
            ocr_keys = [k for k in orows[0].keys() if k != 'abs_path']
            ocr_map = {r['abs_path']: r for r in orows}
        print(f'[views_v2] Attached OCR watermark/OSD boxes for {len(ocr_map)} rows', flush=True)

    for r in rows:
        o = ocr_map.get(r['abs_path'])
        if o is not None:
            for k in ocr_keys:
                r[k] = o[k]
        else:
            for k in ocr_keys:
                r.setdefault(k, '')

    # Clean only V2 symlink view directories (NEVER touch raw_sources or manifests!)
    for top in ('clear_for_synthesis', 'real_hazy', 'rejected_audit'):
        d = os.path.join(args.pool_root, top)
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    manifests_dir = os.path.join(args.pool_root, 'manifests')
    os.makedirs(manifests_dir, exist_ok=True)

    bucket_counts = Counter()
    source_bucket = defaultdict(Counter)
    bucket_rows = defaultdict(list)
    crop_plan_rows = []

    for row in rows:
        bucket, reason, note = classify_row_v2(row, args)
        row['v2_final_bucket'] = bucket
        row['v2_decision_reason'] = reason
        row['v2_review_note'] = note
        bucket_counts[bucket] += 1
        source_bucket[row['source']][bucket] += 1
        bucket_rows[bucket].append(row)

        dst_dir = os.path.join(args.pool_root, bucket, row['source'])
        os.makedirs(dst_dir, exist_ok=True)
        link_name = safe_link_name(row['rel_path'])
        dst_path = os.path.join(dst_dir, link_name)
        if os.path.lexists(dst_path):
            stem, ext = os.path.splitext(link_name)
            dst_path = os.path.join(dst_dir, f"{stem}_{row.get('sha256_16','')[:6]}{ext}")
        rel_target = os.path.relpath(row['abs_path'], dst_dir)
        os.symlink(rel_target, dst_path)
        row['v2_view_link'] = os.path.relpath(dst_path, args.pool_root)

        if bucket in ('clear_for_synthesis/border_crop_needed', 'real_hazy/verified_border_crop'):
            w = int(fval(row, 'width', 0))
            h = int(fval(row, 'height', 0))
            ct = fval(row, 'crop_top_frac', 0.0)
            cb = fval(row, 'crop_bot_frac', 0.0)
            cl = fval(row, 'crop_left_frac', 0.0)
            cr = fval(row, 'crop_right_frac', 0.0)
            crop_plan_rows.append({
                'v2_final_bucket': bucket,
                'source': row['source'],
                'v2_view_link': row['v2_view_link'],
                'abs_path': row['abs_path'],
                'orig_w': w,
                'orig_h': h,
                'x1': int(round(w * cl)),
                'y1': int(round(h * ct)),
                'x2': int(round(w * (1.0 - cr))),
                'y2': int(round(h * (1.0 - cb))),
                'cropped_w': row.get('cropped_w', ''),
                'cropped_h': row.get('cropped_h', ''),
                'ocr_wm_border_texts': row.get('ocr_wm_border_texts', ''),
                'top_bar_frac': row.get('top_bar_frac', ''),
                'bot_bar_frac': row.get('bot_bar_frac', ''),
                'left_bar_frac': row.get('left_bar_frac', ''),
                'right_bar_frac': row.get('right_bar_frac', ''),
                'corner_white_frac': row.get('corner_white_frac', ''),
            })

    out_audit_csv = os.path.join(manifests_dir, 'all_images_audit_v2.csv')
    fieldnames = list(rows[0].keys()) if rows else []
    with open(out_audit_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    crop_csv = os.path.join(manifests_dir, 'border_crop_plan.csv')
    if crop_plan_rows:
        with open(crop_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(crop_plan_rows[0].keys()))
            w.writeheader()
            w.writerows(crop_plan_rows)

    manifest_map = {
        'clear_clean_ready.txt': 'clear_for_synthesis/clean_ready',
        'clear_border_crop_needed.txt': 'clear_for_synthesis/border_crop_needed',
        'clear_manual_review_borderline.txt': 'clear_for_synthesis/manual_review_borderline',
        'clear_holdout_downstream_eval.txt': 'clear_for_synthesis/holdout_downstream_eval',
        'real_hazy_verified_clean.txt': 'real_hazy/verified_clean',
        'real_hazy_verified_border_crop.txt': 'real_hazy/verified_border_crop',
        'real_hazy_review_suspect_synth_cgi.txt': 'real_hazy/manual_review_suspicious/suspect_synthetic_or_cgi',
        'real_hazy_review_suspect_lens_blur.txt': 'real_hazy/manual_review_suspicious/suspect_lens_smudge_or_blur',
        'real_hazy_review_suspect_wm_cast.txt': 'real_hazy/manual_review_suspicious/suspect_watermark_or_color_cast',
        'real_hazy_review_suspect_overcast.txt': 'real_hazy/manual_review_suspicious/suspect_overcast_or_low_haze',
    }
    for fn, bkey in manifest_map.items():
        lines = sorted(r['v2_view_link'] for r in bucket_rows.get(bkey, []))
        with open(os.path.join(manifests_dir, fn), 'w', encoding='utf-8') as f:
            for ln in lines:
                f.write(ln + '\n')

    summary = {
        'total_images_audited': len(rows),
        'thresholds': vars(args),
        'bucket_totals': dict(sorted(bucket_counts.items())),
        'per_source_breakdown': {s: dict(sorted(c.items())) for s, c in sorted(source_bucket.items())},
        'border_crop_total': len(crop_plan_rows),
    }
    sum_path = os.path.join(manifests_dir, 'curation_v2_summary.json')
    with open(sum_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print('\n=== CURATION V2 SUMMARY ===')
    for k, v in sorted(bucket_counts.items()):
        print(f'  {k:64s}: {v:6d}')
    print('\n=== PER-SOURCE KEY BUCKETS (V2) ===')
    hdr = f"{'source':24s} | {'tot':>5s} | {'clrOK':>5s} | {'clrCr':>5s} | {'clrRv':>5s} | {'hzOK':>4s} | {'hzCr':>4s} | {'hzRv':>4s} | {'wmCG':>4s} | {'synT':>4s} | {'sun':>5s} | {'dup':>5s}"
    print(hdr)
    print('-' * len(hdr))
    for s in sorted(source_bucket.keys()):
        c = source_bucket[s]
        tot = sum(c.values())
        hz_rv = sum(v for k, v in c.items() if k.startswith('real_hazy/manual_review_suspicious/'))
        print(
            f"{s:24s} | {tot:5d} | "
            f"{c['clear_for_synthesis/clean_ready']:5d} | "
            f"{c['clear_for_synthesis/border_crop_needed']:5d} | "
            f"{c['clear_for_synthesis/manual_review_borderline']:5d} | "
            f"{c['real_hazy/verified_clean']:4d} | "
            f"{c['real_hazy/verified_border_crop']:4d} | "
            f"{hz_rv:4d} | "
            f"{c['rejected_audit/04_center_watermark_or_cgi']:4d} | "
            f"{c['rejected_audit/05_synthetic_haze_confirmed']:4d} | "
            f"{c['rejected_audit/11_harsh_sunlight_or_glare']:5d} | "
            f"{c['rejected_audit/03_duplicate_or_test_leakage']:5d}"
        )


if __name__ == '__main__':
    main()
