#!/usr/bin/env python3
"""Apply clean, minimal, 100% backward-compatible V4/022 patches to BasicSR.
Creates .bak_pre022 backups first only if absent, checks idempotency, py_compiles all touched files.
"""
import os, py_compile, shutil

ROOT = '/home/xieyuhang/Learn/BasicSR'


def backup_once(rel):
    p = os.path.join(ROOT, rel)
    b = p + '.bak_pre022'
    if not os.path.isfile(b):
        shutil.copy2(p, b)
    return p


def patch_synth():
    p = backup_once('basicsr/data/maritime_haze_synth.py')
    src = open(p, encoding='utf-8').read()
    if '_synthesize_m6_1_clean' not in src:
        method_code = '''
    def _sample_m61_post_isp(self, rng: np.random.Generator, cfg: Dict):
        """Symmetric realistic camera ISP noise + JPEG (shared identically by hazy & near_clear!)."""
        p_n_zero = float(cfg.get('post_noise_zero_prob', 0.55))
        p_n_mild = float(cfg.get('post_noise_mild_prob', 0.40))
        max_mild = float(cfg.get('post_noise_mild_max', 0.0028))
        max_mod = float(cfg.get('post_noise_mod_max', 0.0075))
        un = float(rng.random())
        if un < p_n_zero:
            nr, corr_p = (0.0, 0.0), 0.0
        elif un < p_n_zero + p_n_mild:
            nr, corr_p = (0.0003, max_mild), 0.55
        else:
            nr, corr_p = (max_mild, max_mod), 0.45

        p_j_zero = float(cfg.get('jpeg_zero_prob', 0.65))
        p_j_hi = float(cfg.get('jpeg_hi_prob', 0.25))
        min_jq = int(cfg.get('min_jpeg_q', 52))
        uj = float(rng.random())
        if uj < p_j_zero:
            jp, jq = 0.0, (100, 100)
        elif uj < p_j_zero + p_j_hi:
            jp, jq = 1.0, (80, 96)
        else:
            jp, jq = 1.0, (min_jq, 79)
        return nr, corr_p, jp, jq

    def _synthesize_m6_1_clean(
        self,
        img_f: np.ndarray,
        disp_clean: np.ndarray,
        rng: np.random.Generator,
        regime: Optional[str],
        defer_jpeg: bool = False,
        custom_cfg: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """M6_1_maritime_clean_online (022): Wide optical fog envelope + clean calibrated ISP.

        Fixes 3 root-cause issues verified in 020a (M6) audit:
          1. Fixes RGB Angstrom wavelength-dispersion sign bug: blue scatters >= green >= red
             (`beta_ch = [1 - 0.85*d, 1, 1 + d]` instead of inverted `[1 + d, 1, 1 - 0.85*d]`).
          2. Eliminates `near_clear_guard` ISP shortcut leak: exact SAME post-scattering noise
             and JPEG distribution applied to near-clear and hazy regimes; default 0% pure identity.
          3. Decouples destructive high-frequency corruption from optical haze: drops 4.8px 2-scale
             MTF blur (80% zero blur, 20% mild 1-scale) and moves heavier sensor noise pre-scattering
             (attenuated by t, RIDCP/CORUN style), keeping mild calibrated post-scattering floor so
             BASR inverse scattering (gain > 1) stays active without plastic over-smoothing.
        """
        h, w = img_f.shape[:2]
        cfg = custom_cfg or {}

        regimes = ('near_clear_guard', 'light_mist', 'moderate_haze', 'dense_seafog', 'heavy_whiteout')
        if regime is None:
            rprobs = np.asarray(cfg.get('regime_probs', [0.02, 0.21, 0.33, 0.26, 0.18]), dtype=np.float64)
            rprobs = np.maximum(rprobs, 0.0)
            rprobs = rprobs / rprobs.sum()
            regime = str(rng.choice(regimes, p=rprobs))

        is_identity = False
        if regime == 'near_clear_guard':
            if rng.random() < float(cfg.get('identity_prob', 0.0)):
                is_identity = True
                beta0 = 0.0
                eps, gamma_pow, persp_w, tau_near = 0.5, 1.2, 0.5, 0.0
                nu_amp, horiz_boost_amp = 0.0, 0.0
                psf1_rng, pre_g_rng, fade_hint = (0.0, 0.0), (1.0, 1.0), (0.6, 1.4)
            else:
                beta0 = float(rng.uniform(0.06, 0.24))
                eps = float(rng.uniform(0.28, 0.62))
                gamma_pow = float(rng.uniform(1.15, 1.70))
                persp_w = float(rng.uniform(0.45, 0.72))
                tau_near = float(rng.uniform(0.0, 0.015))
                nu_amp = float(rng.uniform(0.0, 0.05))
                horiz_boost_amp = float(rng.uniform(0.0, 0.05))
                psf1_rng, pre_g_rng, fade_hint = (0.0, 0.0), (1.0, 1.0), (0.8, 1.8)
        elif regime == 'light_mist':
            beta0 = float(rng.uniform(0.45, 1.05))
            eps = float(rng.uniform(0.26, 0.65))
            gamma_pow = float(rng.uniform(1.10, 1.65))
            persp_w = float(rng.uniform(0.42, 0.72))
            tau_near = float(rng.uniform(0.005, 0.045))
            nu_amp = float(rng.uniform(0.04, 0.14))
            horiz_boost_amp = float(rng.uniform(0.02, 0.14))
            psf1_rng, pre_g_rng, fade_hint = (0.12, 0.28), (1.03, 1.32), (1.4, 2.7)
        elif regime == 'moderate_haze':
            beta0 = float(rng.uniform(1.05, 1.85))
            eps = float(rng.uniform(0.30, 0.72))
            gamma_pow = float(rng.uniform(1.02, 1.55))
            persp_w = float(rng.uniform(0.40, 0.70))
            tau_near = float(rng.uniform(0.03, 0.10))
            nu_amp = float(rng.uniform(0.06, 0.17))
            horiz_boost_amp = float(rng.uniform(0.04, 0.18))
            psf1_rng, pre_g_rng, fade_hint = (0.16, 0.34), (1.05, 1.52), (2.3, 4.4)
        elif regime == 'dense_seafog':
            beta0 = float(rng.uniform(1.85, 3.05))
            eps = float(rng.uniform(0.32, 0.78))
            gamma_pow = float(rng.uniform(0.95, 1.48))
            persp_w = float(rng.uniform(0.38, 0.68))
            tau_near = float(rng.uniform(0.08, 0.22))
            nu_amp = float(rng.uniform(0.07, 0.20))
            horiz_boost_amp = float(rng.uniform(0.05, 0.22))
            psf1_rng, pre_g_rng, fade_hint = (0.20, 0.40), (1.10, 1.72), (3.5, 8.5)
        else:  # heavy_whiteout (tau_max ~ 5.2, t_min = 0.008)
            beta0 = float(rng.uniform(3.05, 4.85))
            eps = float(rng.uniform(0.36, 0.85))
            gamma_pow = float(rng.uniform(0.85, 1.35))
            persp_w = float(rng.uniform(0.35, 0.65))
            tau_near = float(rng.uniform(0.16, 0.36))
            nu_amp = float(rng.uniform(0.07, 0.20))
            horiz_boost_amp = float(rng.uniform(0.06, 0.24))
            psf1_rng, pre_g_rng, fade_hint = (0.22, 0.42), (1.12, 1.80), (4.5, 12.0)

        # Sample symmetric post-ISP BEFORE branch so identity/near_clear match hazy identically!
        nr, corr_p, jp, jq = self._sample_m61_post_isp(rng, cfg)

        if is_identity:
            hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
                img_f.copy(), rng, noise_range=nr, isp_correlated_prob=corr_p,
                jpeg_prob=jp, jpeg_q_range=jq, defer_jpeg=defer_jpeg,
            )
            return hazy_u8, {
                'method': 'M6_1_maritime_clean_online', 'regime': 'near_clear_guard',
                'is_identity': 1, 'beta0': 0.0, 't_mean': 1.0, 't_p10': 1.0,
                'airlight_mode': 'none', 'A_rgb': [0.0, 0.0, 0.0], 'mtf_mode': 'none',
                'gamma_pre': 1.0, 'noise_sigma': round(sigma, 5), 'jpeg_q': jpeg_q,
            }

        # 1. Depth mapping randomization (70% maritime hybrid, 30% power-law)
        if rng.random() < 0.70:
            depth_mode = 'hybrid'
            d_map = disparity_to_maritime_hybrid_depth(disp_clean, eps=eps, gamma_pow=gamma_pow, persp_weight=persp_w)
        else:
            depth_mode = 'power'
            gd = float(rng.uniform(0.85, 2.05))
            d_map = np.power(np.clip(1.0 - disp_clean, 0.0, 1.0), gd).astype(np.float32)
            sky_w = np.clip((0.04 - disp_clean) / 0.04, 0.0, 1.0)
            d_map = np.clip(d_map * (1.0 - sky_w) + sky_w, 0.0, 1.0)

        # 2. Balanced advection non-uniformity (50% soft horizontal stretch, 50% near-uniform)
        p_adv = float(cfg.get('advection_prob', 0.50))
        if rng.random() < p_adv and nu_amp > 0.01:
            adv_mode = 'advection'
            fog_field = generate_anisotropic_fog_field(h, w, rng, horiz_stretch=float(rng.uniform(1.6, 3.4)))
            nu_mult = np.clip(1.0 + nu_amp * fog_field, 0.66, 1.38)
            horiz_bell = np.exp(-0.5 * ((d_map - 0.66) / 0.25) ** 2).astype(np.float32)
            beta_map = beta0 * nu_mult * (1.0 + horiz_boost_amp * horiz_bell)
        else:
            adv_mode = 'uniform'
            nu_u = float(rng.uniform(0.0, 0.04))
            if nu_u > 0.01:
                fog_field = generate_anisotropic_fog_field(h, w, rng, horiz_stretch=2.0, octaves=((5, 0.7), (10, 0.3)))
                beta_map = beta0 * np.clip(1.0 + nu_u * fog_field, 0.90, 1.10)
            else:
                beta_map = np.full((h, w), beta0, dtype=np.float32)

        # 3. Wide airlight envelope (60% V4 real maritime manifold, 20% neutral, 20% dark harbor)
        ua = float(rng.random())
        p_dark = float(cfg.get('dark_airlight_prob', 0.20))
        p_neut = float(cfg.get('neutral_airlight_prob', 0.20))
        if ua < p_dark and regime != 'near_clear_guard':
            airlight_mode = 'dark_harbor'
            a_lum = float(rng.uniform(0.34, 0.62))
            jitter = rng.uniform(-0.022, 0.022, size=3).astype(np.float32)
            a_rgb = np.clip(a_lum + jitter, 0.32, 0.66).astype(np.float32)
            a_clip_lo, disp_scale = 0.28, 0.45
        elif ua < p_dark + p_neut:
            airlight_mode = 'neutral'
            a_lum = float(rng.uniform(0.56, 0.97))
            jitter = rng.uniform(-0.020, 0.020, size=3).astype(np.float32)
            a_rgb = np.clip(a_lum + jitter, 0.52, 0.98).astype(np.float32)
            a_clip_lo, disp_scale = 0.48, 0.35
        else:
            airlight_mode = 'real_manifold'
            scene_sky = estimate_scene_sky_color(img_f, disp_clean)
            a_rgb, _ = self._sample_real_airlight(
                rng, scene_sky, sky_blend_range=(0.12, 0.34), target_fade_range=fade_hint
            )
            a_rgb = np.clip(a_rgb + float(rng.uniform(-0.08, 0.03)), 0.42, 0.98).astype(np.float32)
            a_clip_lo, disp_scale = 0.38, 1.0

        # Physically CORRECT RGB Angstrom extinction: blue (ch 2) scatters >= green (ch 1) >= red (ch 0)
        delta_lam = float(np.clip(rng.normal(0.018, 0.032), -0.03, 0.09)) * disp_scale
        beta_ch = np.array([1.0 - 0.85 * delta_lam, 1.0, 1.0 + delta_lam], dtype=np.float32)
        tau_base = tau_near * (0.60 + 0.40 * d_map) + beta_map * d_map
        t_min = 0.008 if regime == 'heavy_whiteout' else 0.018
        t_rgb = np.clip(np.exp(-tau_base[:, :, None] * beta_ch[None, None, :]), t_min, 1.0).astype(np.float32)

        # Optional mild 1px morphological jitter on t (CORUN-style robustness against thin mast/crane depth halos)
        if regime != 'near_clear_guard' and rng.random() < float(cfg.get('t_morph_prob', 0.25)):
            km = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            t_alt = cv2.erode(t_rgb, km, iterations=1) if rng.random() < 0.65 else cv2.dilate(t_rgb, km, iterations=1)
            bm = float(rng.uniform(0.30, 0.65))
            t_rgb = (1.0 - bm) * t_rgb + bm * t_alt

        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        gx = float(rng.uniform(-0.04, 0.04))
        gy = float(rng.uniform(-0.04, 0.018))
        a_spatial = np.clip(a_rgb[None, None, :] * (1.0 + gx * xx[:, :, None] + gy * yy[:, :, None]), a_clip_lo, 0.992)

        # 4. Pre-scattering Gamma (J^gamma * t + A*(1-t))
        j_work = img_f.copy()
        gamma_pre = 1.0
        if regime != 'near_clear_guard' and rng.random() < float(cfg.get('pre_gamma_prob', 0.35)):
            gamma_pre = float(rng.uniform(pre_g_rng[0], pre_g_rng[1]))
            j_work = np.power(np.clip(j_work, 1e-4, 1.0), gamma_pre).astype(np.float32)

        # 5. Gentle single-scale MTF blur (80% ZERO blur, 20% mild sigma <= 1.05px; NO 4.8px blur!)
        psf1_alpha = 0.0
        mtf_mode = 'none'
        if regime != 'near_clear_guard' and rng.random() < float(cfg.get('mtf_onescale_prob', 0.20)):
            mtf_mode = 'one_scale_mild'
            res_scale = max(0.60, min(1.6, max(h, w) / 960.0))
            one_minus_t = np.clip(1.0 - t_rgb.mean(axis=2, keepdims=True), 0.0, 1.0)
            psf1_alpha = float(rng.uniform(*psf1_rng))
            psf1_sigma = float(rng.uniform(0.45, 1.05)) * res_scale
            j_b1 = self._fast_gaussian_blur(j_work, psf1_sigma)
            w1 = np.clip(psf1_alpha * one_minus_t, 0.0, 0.35)
            j_work = (1.0 - w1) * j_work + w1 * j_b1

        # 6. Pre-scattering light sensor noise (attenuated by t -> keeps sky/dense fog naturally smooth!)
        pre_sigma = 0.0
        if regime != 'near_clear_guard' and rng.random() < float(cfg.get('pre_noise_prob', 0.25)):
            pre_sigma = float(rng.uniform(0.0005, float(cfg.get('pre_noise_max', 0.006))))
            j_work = np.clip(j_work + rng.normal(0.0, pre_sigma, size=j_work.shape).astype(np.float32), 0.0, 1.0)

        # 7. Atmospheric scattering composition + symmetric calibrated post-ISP
        hazy_f = np.clip(j_work * t_rgb + a_spatial * (1.0 - t_rgb), 0.0, 1.0)
        hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
            hazy_f, rng, noise_range=nr, isp_correlated_prob=corr_p,
            jpeg_prob=jp, jpeg_q_range=jq, defer_jpeg=defer_jpeg,
        )
        return hazy_u8, {
            'method': 'M6_1_maritime_clean_online',
            'regime': regime, 'is_identity': 0,
            'depth_mode': depth_mode, 'adv_mode': adv_mode,
            'airlight_mode': airlight_mode, 'mtf_mode': mtf_mode,
            'beta0': round(beta0, 4), 'tau_near': round(tau_near, 4),
            'tau_p90': round(float(np.percentile(tau_base, 90)), 4),
            'delta_lam': round(delta_lam, 4),
            'A_rgb': [round(float(x), 4) for x in a_rgb],
            'gamma_pre': round(gamma_pre, 4), 'psf1_alpha': round(psf1_alpha, 4),
            't_mean': round(float(t_rgb.mean()), 4),
            't_p10': round(float(np.percentile(t_rgb, 10)), 4),
            'pre_noise_sigma': round(pre_sigma, 5),
            'noise_sigma': round(sigma, 5), 'jpeg_q': jpeg_q,
        }
'''
        anc1 = "    def synthesize(\n"
        assert anc1 in src, 'synthesize anchor missing'
        src = src.replace(anc1, method_code + '\n' + anc1, 1)

        anc2 = "        if method == 'M6_maritime_wide_online':\n            return self._synthesize_m6_wide(img_f, disp_clean, rng, regime, defer_jpeg=defer_jpeg, custom_cfg=custom_cfg)\n"
        rep2 = anc2 + "\n        if method == 'M6_1_maritime_clean_online':\n            return self._synthesize_m6_1_clean(img_f, disp_clean, rng, regime, defer_jpeg=defer_jpeg, custom_cfg=custom_cfg)\n"
        assert anc2 in src, 'dispatch anchor missing'
        src = src.replace(anc2, rep2, 1)
        open(p, 'w', encoding='utf-8').write(src)
        print('[patch] maritime_haze_synth.py: added M6_1_maritime_clean_online')
    else:
        print('[patch] maritime_haze_synth.py: already patched')
    py_compile.compile(p, doraise=True)


def patch_sf_model():
    p = backup_once('basicsr/models/maritime_sf_model.py')
    src = open(p, encoding='utf-8').read()
    if 'self.grad_clip_norm' not in src:
        anc1 = "        self.deep_sup_fft_weight = float(ds_opt.get('fft_weight', 1.0))\n"
        rep1 = anc1 + "        self.grad_clip_norm = float(self.opt['train'].get('grad_clip_norm', 0.0))\n"
        assert anc1 in src
        src = src.replace(anc1, rep1, 1)
        anc2 = "        l_total.backward()\n        self.optimizer_g.step()\n"
        rep2 = (
            "        l_total.backward()\n"
            "        if self.grad_clip_norm > 0:\n"
            "            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)\n"
            "        self.optimizer_g.step()\n"
        )
        assert anc2 in src
        src = src.replace(anc2, rep2, 1)
        open(p, 'w', encoding='utf-8').write(src)
        print('[patch] maritime_sf_model.py: added optional grad_clip_norm')
    else:
        print('[patch] maritime_sf_model.py: already patched')
    py_compile.compile(p, doraise=True)


def patch_lora_arch():
    p = backup_once('basicsr/archs/maritime_lora_arch.py')
    src = open(p, encoding='utf-8').read()
    if 'self.strict_bounds' not in src:
        anc1 = "                 airlight_min: float = 0.60, shadow_eps: float = 0.08):\n"
        rep1 = "                 airlight_min: float = 0.60, shadow_eps: float = 0.08,\n                 strict_bounds: bool = False):\n"
        assert anc1 in src
        src = src.replace(anc1, rep1, 1)

        anc2 = "        self.shadow_eps = float(shadow_eps)\n"
        rep2 = anc2 + "        self.strict_bounds = bool(strict_bounds)\n"
        assert anc2 in src
        src = src.replace(anc2, rep2, 1)

        anc3 = (
            "        a_pos = self.max_alpha\n"
            "        a_neg = abs(self.min_alpha)\n"
            "        alpha = (a_neg + (a_pos - a_neg) * torch.sigmoid(2.0 * raw)) * torch.tanh(raw)\n"
        )
        rep3 = (
            "        a_pos = self.max_alpha\n"
            "        a_neg = max(0.0, -self.min_alpha) if self.strict_bounds else abs(self.min_alpha)\n"
            "        if self.strict_bounds:\n"
            "            # Exact strictly-bounded map: alpha(0)=0, alpha in [-max(0,-min_alpha), max_alpha]\n"
            "            # Fixes legacy sigmoid*tanh overshoot where min_alpha=0 still hit alpha=-0.094!\n"
            "            alpha = torch.where(raw >= 0.0, a_pos * torch.tanh(raw), -a_neg * torch.tanh(-raw))\n"
            "        else:\n"
            "            alpha = (a_neg + (a_pos - a_neg) * torch.sigmoid(2.0 * raw)) * torch.tanh(raw)\n"
        )
        assert anc3 in src
        src = src.replace(anc3, rep3, 1)

        anc4 = "        if self.lora_mode in ('lowfreq_physics', 'lowfreq_physics_affine', 'lowfreq_physics_veil'):\n"
        rep4 = "        if self.lora_mode in ('lowfreq_physics', 'lowfreq_physics_affine', 'lowfreq_physics_veil', 'lowfreq_physics_veil_dec2'):\n"
        assert anc4 in src
        src = src.replace(anc4, rep4, 1)

        anc5 = "                ('fcsf_low', [self.backbone.fcsf3, self.backbone.fcsf2]),\n            ])\n"
        rep5 = (
            "                ('fcsf_low', [self.backbone.fcsf3, self.backbone.fcsf2]),\n            ])\n"
            "            if self.lora_mode == 'lowfreq_physics_veil_dec2':\n"
            "                lf_targets['dec2'] = [self.backbone.dec2]\n"
        )
        assert anc5 in src
        src = src.replace(anc5, rep5, 1)

        anc6 = (
            "            elif self.lora_mode == 'lowfreq_physics_veil':\n"
            "                sa_cfg = dict(smooth_affine_opt or {})\n"
            "                self.smooth_calibrator = ResidualVeilCalibrator(\n"
            "                    in_ch=bb_kwargs.get('out_ch', 3),\n"
            "                    hidden=int(sa_cfg.get('hidden', 32)),\n"
            "                    grids=tuple(sa_cfg.get('grids', (8, 16))),\n"
            "                    max_alpha=float(sa_cfg.get('max_alpha', 0.75)),\n"
            "                    min_alpha=float(sa_cfg.get('min_alpha', -0.08)),\n"
            "                    airlight_min=float(sa_cfg.get('airlight_min', 0.60)),\n"
            "                    shadow_eps=float(sa_cfg.get('shadow_eps', 0.08)),\n"
            "                )\n"
        )
        rep6 = (
            "            elif self.lora_mode in ('lowfreq_physics_veil', 'lowfreq_physics_veil_dec2'):\n"
            "                sa_cfg = dict(smooth_affine_opt or {})\n"
            "                self.smooth_calibrator = ResidualVeilCalibrator(\n"
            "                    in_ch=bb_kwargs.get('out_ch', 3),\n"
            "                    hidden=int(sa_cfg.get('hidden', 32)),\n"
            "                    grids=tuple(sa_cfg.get('grids', (8, 16))),\n"
            "                    max_alpha=float(sa_cfg.get('max_alpha', 0.75)),\n"
            "                    min_alpha=float(sa_cfg.get('min_alpha', -0.08)),\n"
            "                    airlight_min=float(sa_cfg.get('airlight_min', 0.60)),\n"
            "                    shadow_eps=float(sa_cfg.get('shadow_eps', 0.08)),\n"
            "                    strict_bounds=bool(sa_cfg.get('strict_bounds', False)),\n"
            "                )\n"
        )
        assert anc6 in src
        src = src.replace(anc6, rep6, 1)
        open(p, 'w', encoding='utf-8').write(src)
        print('[patch] maritime_lora_arch.py: added strict_bounds + lowfreq_physics_veil_dec2')
    else:
        print('[patch] maritime_lora_arch.py: already patched')
    py_compile.compile(p, doraise=True)


def patch_lora_loss():
    p = backup_once('basicsr/losses/maritime_lora_loss.py')
    src = open(p, encoding='utf-8').read()
    if 'class DACLIPHazeGuidanceLoss' not in src:
        addition = '''

@LOSS_REGISTRY.register()
class DACLIPHazeGuidanceLoss(nn.Module):
    """Degradation-Aware CLIP (DA-CLIP ViT-B/32) unsupervised real-dehazing guidance (022).

    Drop-in replacement for `MaritimeCLIPGuidanceLoss` returning `(l_prob, l_h2c, l_art, diag)`.
    Uses DA-CLIP's decoupled visual controller (`deg_feat`) and content encoder (`img_feat`):
      - `l_prob`: minimizes `p_hazy` (or `-log(1 - p_hazy)`) over the 10 DA-CLIP degradation classes
        (zero blue-sky/sunny-prompt overfitting, zero memorization of small learned prompt pools).
      - `l_h2c`: degradation-invariant content cosine lock `1 - cos(img_f(y), img_f(z_base))`
        preventing CoA-style fake cloud/building hallucination.
      - `l_art`: penalizes increases in `noisy` (4), `motion-blurry` (0), `jpeg-compressed` (2),
        and `low-light` (3) degradation probabilities relative to `z_base`!
    """

    DEGRADATIONS = [
        'motion-blurry', 'hazy', 'jpeg-compressed', 'low-light', 'noisy',
        'raindrop', 'rainy', 'shadowed', 'snowy', 'uncompleted',
    ]

    def __init__(
        self,
        pretrained_path: str = '/home/xieyuhang/Learn/DehazeBench/checkpoints/shared/daclip_ViT-B-32.pt',
        open_clip_parent: str = '/home/xieyuhang/Learn/DehazeBench/repos/10_2024_CORUN-Colabator/corun_colabator/archs',
        prob_weight: float = 1.0,
        h2c_weight: float = 0.5,
        artifact_weight: float = 0.5,
        use_log_loss: bool = True,
        hazy_logit_weight: float = 0.0,
        num_local_crops: int = 2,
        local_crop_size: int = 224,
        temperature: float = 100.0,
        use_amp: bool = True,
    ):
        super().__init__()
        import sys as _sys
        if open_clip_parent and open_clip_parent not in _sys.path:
            _sys.path.insert(0, open_clip_parent)
        import open_clip as _open_clip

        model, _ = _open_clip.create_model_from_pretrained('daclip_ViT-B-32', pretrained=pretrained_path)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.daclip = model
        self.prob_weight = float(prob_weight)
        self.h2c_weight = float(h2c_weight)
        self.artifact_weight = float(artifact_weight)
        self.use_log_loss = bool(use_log_loss)
        self.hazy_logit_weight = float(hazy_logit_weight)
        self.num_local_crops = int(num_local_crops)
        self.local_crop_size = int(local_crop_size)
        self.temperature = float(temperature)
        self.use_amp = bool(use_amp)
        self.num_classes = len(self.DEGRADATIONS)

        tok = _open_clip.get_tokenizer('ViT-B-32')(self.DEGRADATIONS)
        with torch.no_grad():
            tf = self.daclip.encode_text(tok).float()
            tf = F.normalize(tf, dim=-1)
        self.register_buffer('deg_text_feats', tf)
        # Also encode clean vs hazy contrastive direction on deg_feat
        self.register_buffer('clip_mean', torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer('clip_std', torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.daclip.eval()
        return self

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.clamp(0.0, 1.0)
        x224 = F.interpolate(xc, size=(224, 224), mode='bicubic', align_corners=False, antialias=True)
        return (x224 - self.clip_mean) / self.clip_std

    def _encode(self, x: torch.Tensor):
        xin = self._prep(x)
        with torch.cuda.amp.autocast(enabled=self.use_amp and xin.is_cuda, dtype=torch.float16):
            img_f, deg_f = self.daclip.encode_image(xin, control=True)
        img_f = F.normalize(img_f.float(), dim=-1)
        deg_f = F.normalize(deg_f.float(), dim=-1)
        return img_f, deg_f

    def forward(self, y: torch.Tensor, x_hazy: torch.Tensor, z_base: torch.Tensor):
        _, _, h, w = y.shape
        views_y = [y]
        views_z = [z_base]
        cs = min(self.local_crop_size, h, w)
        for _ in range(self.num_local_crops):
            if h > cs and w > cs:
                top = int(torch.randint(0, h - cs + 1, (1,)).item())
                left = int(torch.randint(0, w - cs + 1, (1,)).item())
                views_y.append(y[:, :, top:top + cs, left:left + cs])
                views_z.append(z_base[:, :, top:top + cs, left:left + cs])

        vy = torch.cat(views_y, dim=0)
        vz = torch.cat(views_z, dim=0)

        img_y, deg_y = self._encode(vy)
        with torch.no_grad():
            img_z, deg_z = self._encode(vz)
            logits_z = self.temperature * (deg_z @ self.deg_text_feats.t())
            probs_z = logits_z.softmax(dim=-1)

        cos_deg_y = deg_y @ self.deg_text_feats.t()
        logits_y = self.temperature * cos_deg_y
        probs_y = logits_y.softmax(dim=-1)

        p_hazy_y = probs_y[:, 1]
        if self.use_log_loss:
            l_prob_core = (-torch.log((1.0 - p_hazy_y).clamp(min=1e-4))).mean()
        else:
            l_prob_core = p_hazy_y.mean()
        if self.hazy_logit_weight > 0.0:
            # Direct cosine suppression avoids softmax saturation when p_hazy approaches 0 or 1!
            l_prob_core = l_prob_core + self.hazy_logit_weight * cos_deg_y[:, 1].mean()
        l_prob = l_prob_core * self.prob_weight

        # Degradation-invariant content consistency vs frozen z_base
        l_h2c = (1.0 - (img_y * img_z).sum(dim=-1)).mean() * self.h2c_weight

        # Penalize ONLY increases in blur(0), jpeg(2), low-light(3), noisy(4) relative to z_base
        bad_idx = (0, 2, 3, 4)
        l_art_raw = sum(F.relu(probs_y[:, k] - probs_z[:, k]).mean() for k in bad_idx)
        l_art = l_art_raw * self.artifact_weight

        diag = {
            'diag_da_p_hazy': p_hazy_y.detach().mean(),
            'diag_da_p_hazy_base': probs_z[:, 1].detach().mean(),
            'diag_da_cos_hazy': cos_deg_y[:, 1].detach().mean(),
            'diag_da_p_noisy': probs_y[:, 4].detach().mean(),
            'diag_da_p_lowl': probs_y[:, 3].detach().mean(),
            'diag_da_p_blur': probs_y[:, 0].detach().mean(),
        }
        return l_prob, l_h2c, l_art, diag
'''
        src = src.rstrip() + '\n' + addition
        open(p, 'w', encoding='utf-8').write(src)
        print('[patch] maritime_lora_loss.py: added DACLIPHazeGuidanceLoss')
    else:
        print('[patch] maritime_lora_loss.py: already patched')
    py_compile.compile(p, doraise=True)


def patch_unpaired_ds():
    p = backup_once('basicsr/data/unpaired_real_dehaze_dataset.py')
    src = open(p, encoding='utf-8').read()
    if 'smart_crop_trials' not in src:
        anc1 = "def _random_crop_img(img: np.ndarray, crop_size: int) -> np.ndarray:\n"
        rep1 = "def _random_crop_img(img: np.ndarray, crop_size: int, smart_trials: int = 1) -> np.ndarray:\n"
        assert anc1 in src
        src = src.replace(anc1, rep1, 1)

        anc2 = (
            "    top = np.random.randint(0, h - crop_size + 1)\n"
            "    left = np.random.randint(0, w - crop_size + 1)\n"
            "    return img[top:top + crop_size, left:left + crop_size]\n"
        )
        rep2 = (
            "    if smart_trials <= 1 or (h == crop_size and w == crop_size):\n"
            "        top = np.random.randint(0, h - crop_size + 1)\n"
            "        left = np.random.randint(0, w - crop_size + 1)\n"
            "        return img[top:top + crop_size, left:left + crop_size]\n"
            "    best_crop, best_sc = None, -1.0\n"
            "    for _ in range(int(smart_trials)):\n"
            "        top = np.random.randint(0, h - crop_size + 1)\n"
            "        left = np.random.randint(0, w - crop_size + 1)\n"
            "        c = img[top:top + crop_size, left:left + crop_size]\n"
            "        # Fast strided gradient variance avoids 100% blank flat-sky crops\n"
            "        sub = c[::8, ::8].mean(axis=2)\n"
            "        sc = float(np.abs(sub[1:, :] - sub[:-1, :]).mean() + np.abs(sub[:, 1:] - sub[:, :-1]).mean() + 0.5 * sub.std())\n"
            "        if sc > best_sc:\n"
            "            best_sc, best_crop = sc, c\n"
            "    return best_crop\n"
        )
        assert anc2 in src
        src = src.replace(anc2, rep2, 1)

        anc3 = "        self.crop_size = int(opt.get('crop_size', 256))\n"
        rep3 = anc3 + "        self.smart_crop_trials = int(opt.get('smart_crop_trials', 1))\n"
        assert anc3 in src
        src = src.replace(anc3, rep3, 1)

        anc4 = "            img_lq = _random_crop_img(img_lq, self.crop_size)\n"
        rep4 = "            img_lq = _random_crop_img(img_lq, self.crop_size, smart_trials=self.smart_crop_trials)\n"
        assert anc4 in src
        src = src.replace(anc4, rep4, 1)
        open(p, 'w', encoding='utf-8').write(src)
        print('[patch] unpaired_real_dehaze_dataset.py: added smart_crop_trials')
    else:
        print('[patch] unpaired_real_dehaze_dataset.py: already patched')
    py_compile.compile(p, doraise=True)


if __name__ == '__main__':
    patch_synth()
    patch_sf_model()
    patch_lora_arch()
    patch_lora_loss()
    patch_unpaired_ds()
    print('ALL 5 PATCHES APPLIED & COMPILED OK!')
