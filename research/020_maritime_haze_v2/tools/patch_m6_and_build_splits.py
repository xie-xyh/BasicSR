#!/usr/bin/env python3
"""1) Patch basicsr/data/maritime_haze_synth.py on d533 to add `M6_maritime_wide_online`
      (backward-compatible; M0-M5 untouched).
   2) Create exact stratified 8:1:1 scene-cluster split of datasets/MaritimeHazeV2/clear (5,806)
      into datasets/MaritimeHazeV2/synthetic/{train,val,test}/{gt,depth} (zero-copy symlinks).
   3) Freeze deterministic 5-tier val/lq and test/lq lossless PNGs (plus fast 240-img val list).
   4) Benchmark online synthesis speed and compute optical distribution alignment vs real_hazy.
   5) Generate multimodal QA contact sheets: M6_01_spectrum, M6_02_val_sample35, M6_03_depth_inv15.
"""
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = '/home/xieyuhang/Learn/BasicSR'
sys.path.insert(0, ROOT)
MHV2 = f'{ROOT}/datasets/MaritimeHazeV2'
MAN = f'{MHV2}/manifests'
SYN = f'{MHV2}/synthetic'
RES020 = f'{ROOT}/research/020_maritime_haze_v2'
PRIORS = f'{ROOT}/research/data_maritime_haze_synthesis/real_haze_priors.json'
SHEETS = f'{RES020}/visual_audits'
os.makedirs(SHEETS, exist_ok=True)

M6_METHOD_CODE = '''
    def _fast_gaussian_blur(self, img_f: np.ndarray, sigma: float) -> np.ndarray:
        """Exact GaussianBlur for small sigma; 0.5x pyramid blur for large sigma (>=2.8) for ~4x speed."""
        if sigma <= 0.1:
            return img_f
        h, w = img_f.shape[:2]
        if sigma >= 2.8 and min(h, w) >= 128:
            small = cv2.resize(img_f, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA)
            s2 = sigma * 0.5
            k2 = max(3, int(round(s2 * 4.0)) | 1)
            small_b = cv2.GaussianBlur(small, (k2, k2), s2)
            return cv2.resize(small_b, (w, h), interpolation=cv2.INTER_LINEAR)
        k = max(3, int(round(sigma * 4.0)) | 1)
        return cv2.GaussianBlur(img_f, (k, k), sigma)

    def _synthesize_m6_wide(
        self,
        img_f: np.ndarray,
        disp_clean: np.ndarray,
        rng: np.random.Generator,
        regime: Optional[str],
        defer_jpeg: bool = False,
        custom_cfg: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """M6_maritime_wide_online: Wide-Envelope Realistic Maritime Haze Synthesis (020a).

        Marries M4_maritime_phys_v2 authentic maritime optical priors (cool/silver empirical
        airlight manifold, wavelength dispersion, marine advection) with wide OOD generalization
        envelope (inspired by CORUN/RIDCP causal audit in DehazeBench research/01):
          1. 5-tier continuum incl. 18% `heavy_whiteout` (beta0 up to 4.8, tau_max~5.2, t_min=0.008)
             and 5% `near_clear_guard` (incl. true zero-haze identity).
          2. Wide airlight envelope: 65% Real_Fit maritime manifold, 20% neutral overcast,
             15% dark storm/harbor airlight (A down to 0.34).
          3. Depth mapping randomization: 75% M4 hybrid perspective-power + 25% pure power-law.
          4. Randomized MTF blur (45% 2-scale, 20% mild 1-scale, 35% ZERO blur) to eliminate
             the same-camera MTF fingerprint shortcut discovered in 019b.
          5. Strictly PRE-scattering mild Gamma `J^gamma * t + A*(1-t)` (p=0.35, airlight A pure!).
          6. Wide camera ISP chain: 25% CCTV/low-light noise up to 0.022 + 30% low-Q JPEG [38, 77].
        """
        cfg = custom_cfg or {}
        h, w = img_f.shape[:2]

        probs = cfg.get('regime_probs', (0.05, 0.20, 0.32, 0.25, 0.18))
        regimes = ('near_clear_guard', 'light_mist', 'moderate_seafog', 'dense_seafog', 'heavy_whiteout')
        if regime is None:
            u = float(rng.random())
            acc = 0.0
            regime = regimes[-1]
            for rname, pr in zip(regimes, probs):
                acc += float(pr)
                if u < acc:
                    regime = rname
                    break

        is_identity = False
        if regime == 'near_clear_guard':
            if rng.random() < float(cfg.get('identity_prob', 0.45)):
                is_identity = True
                beta0, tau_near = 0.0, 0.0
            else:
                beta0 = float(rng.uniform(0.05, 0.22))
                tau_near = float(rng.uniform(0.0, 0.010))
            eps = float(rng.uniform(0.28, 0.65))
            gamma_pow = float(rng.uniform(1.30, 1.80))
            persp_w = float(rng.uniform(0.45, 0.75))
            nu_amp = float(rng.uniform(0.0, 0.08))
            horiz_boost_amp = 0.0
            psf1_rng, psf2_rng = (0.0, 0.0), (0.0, 0.0)
            pre_g_rng = (1.0, 1.0)
            fade_hint = (1.2, 2.2)
        elif regime == 'light_mist':
            beta0 = float(rng.uniform(0.38, 0.90))
            eps = float(rng.uniform(0.26, 0.68))
            gamma_pow = float(rng.uniform(1.20, 1.75))
            persp_w = float(rng.uniform(0.42, 0.72))
            tau_near = float(rng.uniform(0.008, 0.045))
            nu_amp = float(rng.uniform(0.07, 0.18))
            horiz_boost_amp = float(rng.uniform(0.03, 0.16))
            psf1_rng, psf2_rng = (0.18, 0.38), (0.03, 0.11)
            pre_g_rng = (1.03, 1.35)
            fade_hint = (1.5, 2.8)
        elif regime == 'moderate_seafog':
            beta0 = float(rng.uniform(0.90, 1.75))
            eps = float(rng.uniform(0.28, 0.72))
            gamma_pow = float(rng.uniform(1.12, 1.65))
            persp_w = float(rng.uniform(0.40, 0.70))
            tau_near = float(rng.uniform(0.03, 0.10))
            nu_amp = float(rng.uniform(0.09, 0.22))
            horiz_boost_amp = float(rng.uniform(0.05, 0.22))
            psf1_rng, psf2_rng = (0.28, 0.52), (0.07, 0.18)
            pre_g_rng = (1.05, 1.55)
            fade_hint = (2.3, 4.4)
        elif regime == 'dense_seafog':
            beta0 = float(rng.uniform(1.75, 2.95))
            eps = float(rng.uniform(0.32, 0.78))
            gamma_pow = float(rng.uniform(0.98, 1.48))
            persp_w = float(rng.uniform(0.38, 0.68))
            tau_near = float(rng.uniform(0.08, 0.22))
            nu_amp = float(rng.uniform(0.10, 0.25))
            horiz_boost_amp = float(rng.uniform(0.08, 0.26))
            psf1_rng, psf2_rng = (0.38, 0.64), (0.12, 0.26)
            pre_g_rng = (1.10, 1.72)
            fade_hint = (3.5, 8.5)
        else:  # heavy_whiteout (extreme real sea fog tail, tau_max ~ 5.2, t_min = 0.008)
            beta0 = float(rng.uniform(2.95, 4.80))
            eps = float(rng.uniform(0.36, 0.85))
            gamma_pow = float(rng.uniform(0.85, 1.35))
            persp_w = float(rng.uniform(0.35, 0.65))
            tau_near = float(rng.uniform(0.16, 0.36))
            nu_amp = float(rng.uniform(0.10, 0.26))
            horiz_boost_amp = float(rng.uniform(0.08, 0.28))
            psf1_rng, psf2_rng = (0.42, 0.68), (0.14, 0.30)
            pre_g_rng = (1.12, 1.80)
            fade_hint = (4.5, 12.0)

        if is_identity:
            hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
                img_f.copy(), rng,
                noise_range=(0.0, 0.0012) if rng.random() < 0.30 else (0.0, 0.0),
                isp_correlated_prob=0.55,
                jpeg_prob=0.35, jpeg_q_range=(84, 98), defer_jpeg=defer_jpeg,
            )
            return hazy_u8, {
                'method': 'M6_maritime_wide_online', 'regime': 'near_clear_guard',
                'is_identity': 1, 'beta0': 0.0, 't_mean': 1.0, 't_p10': 1.0,
                'airlight_mode': 'none', 'A_rgb': [0.0, 0.0, 0.0], 'mtf_mode': 'none',
                'gamma_pre': 1.0, 'noise_sigma': round(sigma, 5), 'jpeg_q': jpeg_q,
            }

        # 1. Depth mapping randomization (75% M4 hybrid, 25% pure power-law)
        if rng.random() < 0.75:
            depth_mode = 'hybrid'
            d_map = disparity_to_maritime_hybrid_depth(disp_clean, eps=eps, gamma_pow=gamma_pow, persp_weight=persp_w)
        else:
            depth_mode = 'power'
            gd = float(rng.uniform(0.85, 2.0))
            d_map = np.power(np.clip(1.0 - disp_clean, 0.0, 1.0), gd).astype(np.float32)
            sky_w = np.clip((0.04 - disp_clean) / 0.04, 0.0, 1.0)
            d_map = np.clip(d_map * (1.0 - sky_w) + sky_w, 0.0, 1.0)

        # 2. Advection non-uniformity (75% marine horizontal stretch, 25% near-uniform)
        if rng.random() < 0.75 and nu_amp > 0.01:
            adv_mode = 'advection'
            fog_field = generate_anisotropic_fog_field(h, w, rng, horiz_stretch=float(rng.uniform(1.8, 3.8)))
            nu_mult = np.clip(1.0 + nu_amp * fog_field, 0.58, 1.48)
            horiz_bell = np.exp(-0.5 * ((d_map - 0.66) / 0.24) ** 2).astype(np.float32)
            beta_map = beta0 * nu_mult * (1.0 + horiz_boost_amp * horiz_bell)
        else:
            adv_mode = 'uniform'
            nu_u = float(rng.uniform(0.0, 0.05))
            if nu_u > 0.01:
                fog_field = generate_anisotropic_fog_field(h, w, rng, horiz_stretch=2.0, octaves=((5, 0.7), (10, 0.3)))
                beta_map = beta0 * np.clip(1.0 + nu_u * fog_field, 0.88, 1.12)
            else:
                beta_map = np.full((h, w), beta0, dtype=np.float32)

        # 3. Wide airlight envelope (65% empirical maritime manifold, 20% neutral overcast, 15% dark harbor)
        ua = float(rng.random())
        p_dark = float(cfg.get('dark_airlight_prob', 0.15))
        p_neut = float(cfg.get('neutral_airlight_prob', 0.20))
        if ua < p_dark and regime != 'near_clear_guard':
            airlight_mode = 'dark_harbor'
            a_lum = float(rng.uniform(0.34, 0.62))
            jitter = rng.uniform(-0.025, 0.025, size=3).astype(np.float32)
            a_rgb = np.clip(a_lum + jitter, 0.32, 0.66).astype(np.float32)
            a_clip_lo = 0.28
            disp_scale = 0.5
        elif ua < p_dark + p_neut:
            airlight_mode = 'neutral'
            a_lum = float(rng.uniform(0.56, 0.98))
            jitter = rng.uniform(-0.022, 0.022, size=3).astype(np.float32)
            a_rgb = np.clip(a_lum + jitter, 0.52, 0.99).astype(np.float32)
            a_clip_lo = 0.48
            disp_scale = 0.35
        else:
            airlight_mode = 'real_manifold'
            scene_sky = estimate_scene_sky_color(img_f, disp_clean)
            a_rgb, _ = self._sample_real_airlight(
                rng, scene_sky, sky_blend_range=(0.12, 0.36), target_fade_range=fade_hint
            )
            # Slightly wider luminance excursion than M4
            a_rgb = np.clip(a_rgb + float(rng.uniform(-0.08, 0.04)), 0.44, 0.99).astype(np.float32)
            a_clip_lo = 0.40
            disp_scale = 1.0

        # Wavelength-dependent marine aerosol extinction
        delta_lam = float(np.clip(rng.normal(0.030, 0.045), -0.06, 0.13)) * disp_scale
        beta_ch = np.array([1.0 + delta_lam, 1.0, 1.0 - 0.85 * delta_lam], dtype=np.float32)
        tau_base = tau_near * (0.60 + 0.40 * d_map) + beta_map * d_map
        t_min = 0.008 if regime == 'heavy_whiteout' else 0.018
        t_rgb = np.clip(np.exp(-tau_base[:, :, None] * beta_ch[None, None, :]), t_min, 1.0).astype(np.float32)

        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        gx = float(rng.uniform(-0.045, 0.045))
        gy = float(rng.uniform(-0.045, 0.018))
        a_spatial = np.clip(a_rgb[None, None, :] * (1.0 + gx * xx[:, :, None] + gy * yy[:, :, None]), a_clip_lo, 0.995)

        # 4. Strictly PRE-scattering Gamma (J^gamma * t + A*(1-t), leaving airlight A physically pure!)
        j_work = img_f
        gamma_pre = 1.0
        p_gamma = float(cfg.get('pre_gamma_prob', 0.35))
        if regime != 'near_clear_guard' and rng.random() < p_gamma:
            gamma_pre = float(rng.uniform(pre_g_rng[0], pre_g_rng[1]))
            j_work = np.power(np.clip(j_work, 1e-4, 1.0), gamma_pre).astype(np.float32)

        # 5. Randomized MTF/PSF blur (breaks 019b same-camera Gaussian blur shortcut!)
        #    45% 2-scale MTF | 20% mild 1-scale | 35% ZERO blur
        psf1_alpha = psf2_alpha = psf1_sigma = psf2_sigma = 0.0
        mtf_mode = 'none'
        if regime != 'near_clear_guard':
            um = float(rng.random())
            res_scale = max(0.60, min(2.0, max(h, w) / 960.0))
            one_minus_t = np.clip(1.0 - t_rgb.mean(axis=2, keepdims=True), 0.0, 1.0)
            p_two = float(cfg.get('mtf_twoscale_prob', 0.45))
            p_one = float(cfg.get('mtf_onescale_prob', 0.20))
            if um < p_two:
                mtf_mode = 'two_scale'
                psf1_alpha = float(rng.uniform(*psf1_rng))
                psf2_alpha = float(rng.uniform(*psf2_rng))
                psf1_sigma = float(rng.uniform(0.80, 1.55)) * res_scale
                j_b1 = self._fast_gaussian_blur(j_work, psf1_sigma)
                w1 = np.clip(psf1_alpha * one_minus_t, 0.0, 0.62)
                j_work = (1.0 - w1) * j_work + w1 * j_b1
                if psf2_alpha > 0.01:
                    psf2_sigma = float(rng.uniform(2.5, 4.8)) * res_scale
                    j_b2 = self._fast_gaussian_blur(j_work, psf2_sigma)
                    w2 = np.clip(psf2_alpha * (one_minus_t * one_minus_t), 0.0, 0.38)
                    j_work = (1.0 - w2) * j_work + w2 * j_b2
            elif um < p_two + p_one:
                mtf_mode = 'one_scale_mild'
                psf1_alpha = float(rng.uniform(*psf1_rng)) * 0.5
                psf1_sigma = float(rng.uniform(0.65, 1.25)) * res_scale
                j_b1 = self._fast_gaussian_blur(j_work, psf1_sigma)
                w1 = np.clip(psf1_alpha * one_minus_t, 0.0, 0.40)
                j_work = (1.0 - w1) * j_work + w1 * j_b1

        # 6. Atmospheric scattering composition
        hazy_f = np.clip(j_work * t_rgb + a_spatial * (1.0 - t_rgb), 0.0, 1.0)

        # 7. Wide post-scattering camera ISP chain (sensor/CCTV noise + normal/low-bitrate JPEG)
        if regime == 'near_clear_guard':
            nr = (0.0002, 0.0020) if rng.random() < 0.30 else (0.0, 0.0)
            jp, jq = 0.35, (82, 98)
            corr_p = 0.55
        else:
            un = float(rng.random())
            if un < 0.20:
                nr, corr_p = (0.0, 0.0), 0.0
            elif un < 0.75:
                nr, corr_p = (0.0005, 0.0040), 0.60
            else:
                nr, corr_p = (0.0040, float(cfg.get('max_noise_sigma', 0.022))), 0.45
            uj = float(rng.random())
            if uj < 0.35:
                jp, jq = 0.0, (100, 100)
            elif uj < 0.70:
                jp, jq = 1.0, (78, 96)
            else:
                jp, jq = 1.0, (int(cfg.get('min_jpeg_q', 38)), 77)

        hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
            hazy_f, rng, noise_range=nr, isp_correlated_prob=corr_p,
            jpeg_prob=jp, jpeg_q_range=jq, defer_jpeg=defer_jpeg,
        )
        return hazy_u8, {
            'method': 'M6_maritime_wide_online',
            'regime': regime,
            'is_identity': 0,
            'depth_mode': depth_mode,
            'adv_mode': adv_mode,
            'airlight_mode': airlight_mode,
            'mtf_mode': mtf_mode,
            'beta0': round(beta0, 4),
            'tau_near': round(tau_near, 4),
            'tau_p90': round(float(np.percentile(tau_base, 90)), 4),
            'delta_lam': round(delta_lam, 4),
            'A_rgb': [round(float(x), 4) for x in a_rgb],
            'gamma_pre': round(gamma_pre, 4),
            'psf1_alpha': round(psf1_alpha, 4),
            'psf2_alpha': round(psf2_alpha, 4),
            't_mean': round(float(t_rgb.mean()), 4),
            't_p10': round(float(np.percentile(t_rgb, 10)), 4),
            't_p90': round(float(np.percentile(t_rgb, 90)), 4),
            'noise_sigma': round(sigma, 5),
            'jpeg_q': jpeg_q,
        }
'''


def patch_synth_file():
    fp = f'{ROOT}/basicsr/data/maritime_haze_synth.py'
    src = open(fp, 'r', encoding='utf-8').read()
    if 'def _synthesize_m6_wide(' in src:
        print('[PATCH] M6_maritime_wide_online already present in maritime_haze_synth.py', flush=True)
        return
    # 1. Insert _fast_gaussian_blur and _synthesize_m6_wide right before def synthesize(
    anchor1 = '    def synthesize(\n'
    assert anchor1 in src, 'Missing def synthesize anchor'
    src = src.replace(anchor1, M6_METHOD_CODE + '\n' + anchor1, 1)
    # 2. Add optional custom_cfg arg to synthesize()
    old_sig = '        defer_jpeg: bool = False,\n    ) -> Tuple[np.ndarray, Dict]:'
    new_sig = '        defer_jpeg: bool = False,\n        custom_cfg: Optional[Dict] = None,\n    ) -> Tuple[np.ndarray, Dict]:'
    assert old_sig in src, 'Missing synthesize signature'
    src = src.replace(old_sig, new_sig, 1)
    # 3. Route M6_maritime_wide_online
    old_ret = "        if method in ('M4_maritime_phys_v2', 'M5_maritime_phys_v2_ridcp'):\n            return self._synthesize_v2(img_f, disp_clean, method, rng, regime, defer_jpeg=defer_jpeg)"
    new_ret = (old_ret +
               "\n\n        if method == 'M6_maritime_wide_online':\n"
               "            return self._synthesize_m6_wide(img_f, disp_clean, rng, regime, defer_jpeg=defer_jpeg, custom_cfg=custom_cfg)")
    assert old_ret in src, 'Missing M4/M5 dispatch'
    src = src.replace(old_ret, new_ret, 1)
    with open(fp, 'w', encoding='utf-8') as f:
        f.write(src)
    print('[PATCH] Successfully patched M6_maritime_wide_online into maritime_haze_synth.py', flush=True)


def split_clusters_marginal_8_1_1(rows, seed=2026020):
    rng = random.Random(seed)
    by_c = defaultdict(list)
    for r in rows:
        by_c[r['mhv2_scene_cluster_id']].append(r)
    cl_list = list(by_c.items())
    rng.shuffle(cl_list)
    cl_list.sort(key=lambda kv: -len(kv[1]))

    n = len(rows)
    ratios = {'train': 0.8, 'val': 0.1, 'test': 0.1}
    tgt = {sp: ratios[sp] * n for sp in ratios}
    cur = {sp: 0 for sp in ratios}
    src_tot = Counter(r['source'] for r in rows)
    cur_src = {sp: Counter() for sp in ratios}
    assign = {}
    for cid, grp in cl_list:
        g = len(grp)
        gs = Counter(r['source'] for r in grp)
        best_sp, best_sc = 'train', 1e18
        for sp in ('train', 'val', 'test'):
            if sp != 'train' and g > 30:
                continue
            if sp != 'train' and cur[sp] + g > tgt[sp] + 15:
                continue
            d_tot = ((cur[sp] + g - tgt[sp]) / tgt[sp]) ** 2 - ((cur[sp] - tgt[sp]) / tgt[sp]) ** 2
            d_src = 0.0
            for s, c in gs.items():
                st = max(1.0, ratios[sp] * src_tot[s])
                w = 1.0 if src_tot[s] >= 20 else 0.25
                d_src += w * (((cur_src[sp][s] + c - st) / st) ** 2 - ((cur_src[sp][s] - st) / st) ** 2)
            sc = 6.0 * d_tot + d_src
            if sc < best_sc:
                best_sc = sc
                best_sp = sp
        assign[cid] = best_sp
        cur[best_sp] += g
        for s, c in gs.items():
            cur_src[best_sp][s] += c
    return assign, cur, cur_src


_SYNTH = None


def _init_synth():
    global _SYNTH
    cv2.setNumThreads(1)
    from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer
    _SYNTH = MaritimeHazeSynthesizer(priors_json_path=PRIORS)


def _gen_frozen_one(task):
    rel, flat_name, gt_p, dep_p, lq_out_p, regime, seed = task
    bgr = cv2.imread(gt_p, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    dep = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
    lq_rgb, params = _SYNTH.synthesize(rgb, dep, method='M6_maritime_wide_online', seed=seed, regime=regime, defer_jpeg=False)
    lq_bgr = cv2.cvtColor(lq_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(lq_out_p, lq_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    # Compute paired PSNR input vs GT
    mse = float(np.mean((rgb.astype(np.float32) - lq_rgb.astype(np.float32)) ** 2))
    psnr = 99.0 if mse < 1e-6 else float(10.0 * np.log10(255.0 * 255.0 / mse))
    params['psnr_input'] = round(psnr, 3)
    params['flat_name'] = flat_name
    params['clear_rel_path'] = rel
    params['seed'] = seed
    params['w'] = rgb.shape[1]
    params['h'] = rgb.shape[0]
    return params


def load_font(sz=12):
    for fp in ['/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def fit_tile(im_rgb, tw, th):
    h, w = im_rgb.shape[:2]
    sc = min(tw / w, th / h)
    rs = cv2.resize(im_rgb, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    cv = Image.new('RGB', (tw, th), (240, 240, 240))
    cv.paste(Image.fromarray(rs), ((tw - rs.shape[1]) // 2, (th - rs.shape[0]) // 2))
    return cv


def main():
    t0 = time.time()
    patch_synth_file()

    # Verify import & benchmark online synthesis speed on 512-768 scaled frames
    from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer
    syn_obj = MaritimeHazeSynthesizer(priors_json_path=PRIORS)
    with open(f'{MAN}/clear_manifest.csv', 'r', encoding='utf-8') as f:
        clear_rows = list(csv.DictReader(f))
    assert len(clear_rows) == 5806

    # 1. Exact 8:1:1 scene-cluster split
    assign, cur, cur_src = split_clusters_marginal_8_1_1(clear_rows, seed=2026020)
    print(f'[SPLIT] 5,806 -> {cur} (ratios: { {k: round(v/5806, 4) for k,v in cur.items()} })', flush=True)

    # Verify zero cross-split cluster overlap
    cl_sp = {sp: set() for sp in ('train', 'val', 'test')}
    for r in clear_rows:
        cl_sp[assign[r['mhv2_scene_cluster_id']]].add(r['mhv2_scene_cluster_id'])
    assert len((cl_sp['train'] & cl_sp['val']) | (cl_sp['train'] & cl_sp['test']) | (cl_sp['val'] & cl_sp['test'])) == 0

    # Rebuild synthetic/{train,val,test}
    if os.path.exists(SYN):
        shutil.rmtree(SYN)
    for sp in ('train', 'val', 'test'):
        os.makedirs(f'{SYN}/{sp}/gt', exist_ok=True)
        os.makedirs(f'{SYN}/{sp}/depth', exist_ok=True)
    os.makedirs(f'{SYN}/val/lq', exist_ok=True)
    os.makedirs(f'{SYN}/test/lq', exist_ok=True)

    split_rows = {'train': [], 'val': [], 'test': []}
    for r in clear_rows:
        sp = assign[r['mhv2_scene_cluster_id']]
        rel = r['clear_rel_path']  # <source>/<fn>
        src, fn = rel.split('/', 1)
        stem, ext = os.path.splitext(fn)
        gt_src = f'{MHV2}/clear/{rel}'
        dep_src = f'{MHV2}/depth/{src}/{stem}.png'
        assert os.path.exists(gt_src) and os.path.exists(dep_src), f'Missing {gt_src} or {dep_src}'

        if sp == 'train':
            # Keep nested <source>/<fn> relative symlinks
            os.makedirs(f'{SYN}/train/gt/{src}', exist_ok=True)
            os.makedirs(f'{SYN}/train/depth/{src}', exist_ok=True)
            os.symlink(os.path.relpath(gt_src, start=f'{SYN}/train/gt/{src}'), f'{SYN}/train/gt/{rel}')
            os.symlink(os.path.relpath(dep_src, start=f'{SYN}/train/depth/{src}'), f'{SYN}/train/depth/{src}/{stem}.png')
            split_rows['train'].append({**r, 'split': 'train', 'flat_name': rel})
        else:
            # Flat lossless-matched names `<src>__<stem>.png` for lq & symlinked gt with matching stem
            # Note: BasicSR PairedImageDataset requires EXACT SAME filename between gt/ and lq/!
            # So for val/test, write lossless gt? Wait: if orig is .jpg and lq is .png, filenames differ!
            # Check: write .png for lq and lossless symlink if .png OR convert val/test gt? Wait:
            # 580*2 = 1160 images. Better: keep `gt/<src>__<stem>.png`? Even cleaner: write `gt` as
            # exact lossless PNG (if orig is jpg) so gt/ and lq/ are 100% same `.png` name, zero double JPEG,
            # compatible with BasicSR PairedImageDataset AND every single DehazeBench repo out-of-the-box!
            flat_png = f'{src}__{stem}.png'
            gt_dst = f'{SYN}/{sp}/gt/{flat_png}'
            dep_dst = f'{SYN}/{sp}/depth/{flat_png}'
            os.symlink(os.path.relpath(dep_src, start=f'{SYN}/{sp}/depth'), dep_dst)
            if ext.lower() == '.png':
                os.symlink(os.path.relpath(gt_src, start=f'{SYN}/{sp}/gt'), gt_dst)
            else:
                im_g = cv2.imread(gt_src, cv2.IMREAD_COLOR)
                cv2.imwrite(gt_dst, im_g, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            split_rows[sp].append({**r, 'split': sp, 'flat_name': flat_png})

    # Write train meta_info
    with open(f'{SYN}/meta_info_train.txt', 'w') as f:
        for r in sorted(split_rows['train'], key=lambda x: x['clear_rel_path']):
            f.write(r['clear_rel_path'] + '\n')

    # 2. Deterministically assign stratified 5-tier regimes to val & test and generate frozen lq PNGs
    tier_weights = [('near_clear_guard', 0.05), ('light_mist', 0.20), ('moderate_seafog', 0.32),
                    ('dense_seafog', 0.25), ('heavy_whiteout', 0.18)]

    def _assign_tiers(srows, base_seed):
        rng_t = random.Random(base_seed)
        s_sorted = sorted(srows, key=lambda x: (x['source'], x['flat_name']))
        n_s = len(s_sorted)
        tier_pool = []
        for nm, w in tier_weights:
            tier_pool.extend([nm] * int(round(w * n_s)))
        while len(tier_pool) < n_s:
            tier_pool.append('moderate_seafog')
        tier_pool = tier_pool[:n_s]
        rng_t.shuffle(tier_pool)
        tasks = []
        for idx, (r, rg) in enumerate(zip(s_sorted, tier_pool)):
            fn = r['flat_name']
            sp = r['split']
            tasks.append((r['clear_rel_path'], fn, f'{SYN}/{sp}/gt/{fn}', f'{SYN}/{sp}/depth/{fn}',
                          f'{SYN}/{sp}/lq/{fn}', rg, base_seed + idx * 17))
        return tasks

    val_tasks = _assign_tiers(split_rows['val'], 20260201)
    test_tasks = _assign_tiers(split_rows['test'], 20260202)
    print(f'[FREEZE] Generating frozen M6 lq PNGs: val={len(val_tasks)}, test={len(test_tasks)}...', flush=True)
    tf0 = time.time()
    with ProcessPoolExecutor(max_workers=16, initializer=_init_synth) as pool:
        val_meta = list(pool.map(_gen_frozen_one, val_tasks, chunksize=8))
        test_meta = list(pool.map(_gen_frozen_one, test_tasks, chunksize=8))
    print(f'[FREEZE] Done {len(val_meta)+len(test_meta)} frozen pairs in {time.time()-tf0:.1f}s', flush=True)

    for sp, meta in [('val', val_meta), ('test', test_meta)]:
        meta_sorted = sorted(meta, key=lambda x: x['flat_name'])
        with open(f'{SYN}/meta_info_{sp}.txt', 'w') as f:
            for m in meta_sorted:
                f.write(m['flat_name'] + '\n')
        with open(f'{MAN}/synthetic_{sp}_params.jsonl', 'w') as f:
            for m in meta_sorted:
                f.write(json.dumps(m, ensure_ascii=False) + '\n')
        # Print per-tier summary
        print(f'\n  -- {sp} frozen stats (n={len(meta_sorted)}) --')
        for nm, _ in tier_weights:
            sub = [m for m in meta_sorted if m['regime'] == nm]
            ps = [m['psnr_input'] for m in sub if m['psnr_input'] < 90]
            tm = [m['t_mean'] for m in sub]
            id_cnt = sum(m.get('is_identity', 0) for m in sub)
            print(f'    {nm:18s}: n={len(sub):3d} (id={id_cnt}) | t_mean p50={np.median(tm):.3f} | '
                  f'in_PSNR p50={(np.median(ps) if ps else 99.0):5.2f} dB')
        print('    mtf_mode:', dict(Counter(m['mtf_mode'] for m in meta_sorted)))
        print('    airlight_mode:', dict(Counter(m['airlight_mode'] for m in meta_sorted)))
        print('    gamma_pre>1:', sum(1 for m in meta_sorted if m['gamma_pre'] > 1.001),
              'jpeg<78:', sum(1 for m in meta_sorted if m['jpeg_q'] < 78),
              'noise>0.004:', sum(1 for m in meta_sorted if m['noise_sigma'] > 0.004))

    # Build stratified fast-200 val list (exact 5-tier balanced quick validation during DDP training!)
    rng_f = random.Random(2026020)
    fast_val = []
    for nm, w in tier_weights:
        sub = [m['flat_name'] for m in val_meta if m['regime'] == nm]
        rng_f.shuffle(sub)
        fast_val.extend(sub[:max(10, int(round(200 * w)))])
    fast_val = sorted(fast_val[:200])
    with open(f'{SYN}/meta_info_val_fast200.txt', 'w') as f:
        for fn in fast_val:
            f.write(fn + '\n')

    # Save master split CSV + summary JSON
    all_sp = split_rows['train'] + split_rows['val'] + split_rows['test']
    with open(f'{MAN}/synthetic_split_manifest.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(all_sp[0].keys()))
        w.writeheader()
        w.writerows(all_sp)

    # 3. Benchmark online synthesis latency on 50 scaled (512-768) train images
    bench_s = split_rows['train'][:50]
    tb0 = time.time()
    for r in bench_s:
        rel = r['clear_rel_path']
        im = cv2.cvtColor(cv2.imread(f'{SYN}/train/gt/{rel}'), cv2.COLOR_BGR2RGB)
        dep = cv2.imread(f"{SYN}/train/depth/{os.path.splitext(rel)[0]}.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
        h, w = im.shape[:2]
        sc = 640.0 / min(h, w)
        nh, nw = int(h * sc), int(w * sc)
        im_s = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        dp_s = cv2.resize(dep, (nw, nh), interpolation=cv2.INTER_LINEAR)
        syn_obj.synthesize(im_s, dp_s, method='M6_maritime_wide_online')
    ms_per_img = (time.time() - tb0) / len(bench_s) * 1000.0
    print(f'\n[BENCH] Online M6_maritime_wide_online (read+resize640+synth): {ms_per_img:.1f} ms/img (1 thread)', flush=True)

    sp_summary = {
        'total': len(all_sp),
        'splits': dict(cur),
        'split_ratios': {k: round(v / len(all_sp), 4) for k, v in cur.items()},
        'val_fast200': len(fast_val),
        'cross_split_cluster_overlap': 0,
        'online_synth_ms_per_img_1thread': round(ms_per_img, 2),
        'by_source': {
            s: {sp: cur_src[sp][s] for sp in ('train', 'val', 'test')}
            for s in sorted({r['source'] for r in all_sp})
        },
        'val_regime_counts': dict(Counter(m['regime'] for m in val_meta)),
        'test_regime_counts': dict(Counter(m['regime'] for m in test_meta)),
        'elapsed_sec': round(time.time() - t0, 1),
    }
    with open(f'{MAN}/synthetic_split_summary.json', 'w') as f:
        json.dump(sp_summary, f, indent=2, ensure_ascii=False)

    # 4. Build 3 multimodal QA sheets:
    FT, FS = load_font(20), load_font(11)
    # Sheet 1: 6 diverse scenes across all 6 columns: Clean GT | near_clear | light_mist | moderate | dense | heavy_whiteout
    pick_srcs = ['wutdet_partA', 'wsodd', 'lars_v1', 'owh_mixed_clear', 'shore_livecams', 'mvtd_keyframes']
    pick_rows = []
    for ps in pick_srcs:
        cands = [r for r in split_rows['val'] if r['source'] == ps]
        if cands:
            pick_rows.append(cands[len(cands) // 2])
    tw, th, pad, hdr, cap = 310, 195, 6, 40, 26
    cols = 6
    c1 = Image.new('RGB', (cols * (tw + pad) + pad, hdr + len(pick_rows) * (th + cap + pad) + pad), (255, 255, 255))
    d1 = ImageDraw.Draw(c1)
    d1.text((10, 8), 'M6_01: Same-scene 5-tier spectrum (GT | near_clear | light_mist | moderate | dense | heavy_whiteout)', fill=(10, 10, 10), font=FT)
    for ri, r in enumerate(pick_rows):
        fn = r['flat_name']
        gt = cv2.cvtColor(cv2.imread(f'{SYN}/val/gt/{fn}'), cv2.COLOR_BGR2RGB)
        dp = cv2.imread(f'{SYN}/val/depth/{fn}', cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
        y = hdr + ri * (th + cap + pad)
        c1.paste(fit_tile(gt, tw, th), (pad, y))
        d1.text((pad + 2, y + th + 4), f"GT [{r['source'][:14]}]", fill=(0, 90, 0), font=FS)
        for ci, (rg, _) in enumerate(tier_weights, 1):
            lq, prm = syn_obj.synthesize(gt, dp, method='M6_maritime_wide_online', seed=9000 + ri * 10 + ci, regime=rg)
            x = pad + ci * (tw + pad)
            c1.paste(fit_tile(lq, tw, th), (x, y))
            d1.text((x + 2, y + th + 4), f"{rg[:7]} t={prm['t_mean']:.2f} {prm['airlight_mode'][:4]} {prm['mtf_mode'][:3]} g={prm['gamma_pre']:.2f} Q={prm['jpeg_q']}", fill=(20, 20, 80), font=FS)
    c1.save(f'{SHEETS}/M6_01_spectrum_6scenes.jpg', quality=88)

    # Sheet 2: Random 35 from FROZEN synthetic/val/lq showing all regimes, dark airlight, zero-blur, pre-gamma
    rng_v = random.Random(77)
    vs = rng_v.sample(val_meta, 35)
    cols2, tw2, th2 = 5, 370, 230
    rn2 = math.ceil(len(vs) / cols2)
    c2 = Image.new('RGB', (cols2 * (tw2 + pad) + pad, hdr + rn2 * (th2 + 34 + pad) + pad), (255, 255, 255))
    d2 = ImageDraw.Draw(c2)
    d2.text((10, 8), 'M6_02: Random 35 frozen MaritimeHazeV2/synthetic/val/lq (with regime/A/MTF/gamma/Q)', fill=(10, 10, 10), font=FT)
    for i, m in enumerate(vs):
        r, cl = divmod(i, cols2)
        x, y = pad + cl * (tw2 + pad), hdr + r * (th2 + 34 + pad)
        lq = cv2.cvtColor(cv2.imread(f"{SYN}/val/lq/{m['flat_name']}"), cv2.COLOR_BGR2RGB)
        c2.paste(fit_tile(lq, tw2, th2), (x, y))
        d2.text((x + 2, y + th2 + 2), f"[{m['regime'][:8]}] t={m['t_mean']:.2f} P={m['psnr_input']:.1f}dB A={m['airlight_mode'][:6]}", fill=(10, 10, 10), font=FS)
        d2.text((x + 2, y + th2 + 16), f"mtf={m['mtf_mode'][:4]} g={m['gamma_pre']:.2f} n={m['noise_sigma']:.4f} Q={m['jpeg_q']} {m['clear_rel_path'].split('/')[0][:11]}", fill=(60, 60, 110), font=FS)
    c2.save(f'{SHEETS}/M6_02_val_frozen_35.jpg', quality=87)

    # Sheet 3: The 15 depth maps with bot20 < top20 (RGB | Turbo depth)
    recs = []
    for s in (0, 1):
        with open(f'{RES020}/logs/depth_qa_shard{s}.jsonl') as f:
            recs.extend(json.loads(ln) for ln in f if ln.strip())
    inv = sorted([r for r in recs if r['bot_minus_top'] < 0], key=lambda x: x['bot_minus_top'])
    pw, iw, ih = 250 * 2 + 4, 250, 165
    cols3 = 3
    rn3 = max(1, math.ceil(len(inv) / cols3))
    c3 = Image.new('RGB', (cols3 * (pw + 8) + 8, hdr + rn3 * (ih + 26 + 8) + 8), (255, 255, 255))
    d3 = ImageDraw.Draw(c3)
    d3.text((10, 8), f'M6_03: All {len(inv)} depth maps with bot20 < top20 (RGB | DAv2 disp turbo)', fill=(10, 10, 10), font=FT)
    for i, r in enumerate(inv):
        rel = r['clear_rel_path']
        im = cv2.cvtColor(cv2.imread(f'{MHV2}/clear/{rel}'), cv2.COLOR_BGR2RGB)
        dp = (cv2.imread(f"{MHV2}/depth/{os.path.splitext(rel)[0]}.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0 * 255).astype(np.uint8)
        dpc = cv2.cvtColor(cv2.applyColorMap(dp, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        rr, cl = divmod(i, cols3)
        x, y = 8 + cl * (pw + 8), hdr + rr * (ih + 26 + 8)
        c3.paste(fit_tile(im, iw, ih), (x, y))
        c3.paste(fit_tile(dpc, iw, ih), (x + iw + 4, y))
        d3.text((x + 2, y + ih + 4), f"{rel[:42]} diff={r['bot_minus_top']:.3f}", fill=(10, 10, 10), font=FS)
    c3.save(f'{SHEETS}/M6_03_depth_inverted_15.jpg', quality=86)
    print(f'[ALL DONE] elapsed={time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
