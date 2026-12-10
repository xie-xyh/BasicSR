#!/usr/bin/env python3
"""Surgical, idempotent upgrades for 024 Overnight Stage-2 LoRA AutoResearch.

1. basicsr/archs/maritime_lora_arch.py:
   - Adds 3 physics+veil wider LoRA modes with exact 0.00e+00 step-0 identity:
       * pv_dec2_basr      : ms_lfm, aniso_lk, fcsf_low, dec2, dec2_aniso_lk, basr_head + ResidualVeilCalibrator
       * pv_full_dec_basr  : enc, ms_lfm, aniso_lk, fcsf_low, dec2, dec2_aniso_lk, fcsf1, dec1, basr_head + ResidualVeilCalibrator
       * pv_all_gated      : above + bot_seg + ResidualVeilCalibrator + enable_group_gates=True
2. basicsr/losses/maritime_lora_loss.py:
   - Adds SkySafeFogClarityLoss (detached smooth non-sky mask + shadow-safe soft-DCP + edge-gated local contrast + gentle saturation)
   - Adds DifferentiableIQALoss (pyiqa as_loss=True with anti-Goodhart target_cap hinge + every_iter cadence)
3. basicsr/models/maritime_lora_model.py:
   - Hooks up sky_clarity_opt and iqa_opt cleanly in init_training_settings() and optimize_parameters()
4. basicsr/data/online_maritime_haze_prompt_dataset.py:
   - Adds optional real_hazy_root / real_hazy_meta / real_hazy_mix_prob for 016f_2c hybrid 2-class prompt training
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[0]


def patch_file(path: Path, marker: str, target: str, replacement: str):
    text = path.read_text(encoding='utf-8')
    if marker in text:
        print(f'[SKIP] {path.name}: already patched ({marker})')
        return
    if target not in text:
        raise RuntimeError(f'[FAIL] Target not found in {path}')
    count = text.count(target)
    if count != 1:
        raise RuntimeError(f'[FAIL] Target matched {count} times in {path}')
    path.write_text(text.replace(target, replacement, 1), encoding='utf-8')
    print(f'[OK] Patched {path}')


def main():
    # 1. maritime_lora_arch.py
    arch_p = Path('basicsr/archs/maritime_lora_arch.py')
    patch_file(
        arch_p,
        marker="lora_mode == 'pv_all_gated'",
        target="        self.enable_group_gates = bool(enable_group_gates or lora_mode == 'physics_gated')",
        replacement="        self.enable_group_gates = bool(enable_group_gates or lora_mode in ('physics_gated', 'pv_all_gated'))",
    )
    patch_file(
        arch_p,
        marker="'pv_dec2_basr'",
        target="""        if self.lora_mode in ('lowfreq_physics', 'lowfreq_physics_affine', 'lowfreq_physics_veil', 'lowfreq_physics_veil_dec2'):
            # Strictly freeze ALL pixel-level high-frequency amplification paths:
            # fcsf1, dec1, dec2, dec2_aniso_lk, basr_head.head, basr_refine.
            # Adapt ONLY global / 1/4-bottleneck low-frequency atmospheric modules!
            lf_targets = OrderedDict([
                ('ms_lfm', [self.backbone.asfb1.ms_lfm.mod, self.backbone.asfb2.ms_lfm.mod]),
                ('aniso_lk', [m for m in (self.backbone.asfb1.aniso_lk, self.backbone.asfb2.aniso_lk) if m is not None]),
                ('fcsf_low', [self.backbone.fcsf3, self.backbone.fcsf2]),
            ])
            if self.lora_mode == 'lowfreq_physics_veil_dec2':
                lf_targets['dec2'] = [self.backbone.dec2]
            # Also include AxialGlobalProfile (Conv1d) if present in 015e: unfreeze its zero-init last 1x1 projections
            # or keep bottleneck Conv2d LoRA clean and strictly bounded.
            for gname, mods in lf_targets.items():
                if not mods:
                    continue
                self._group_names.append(gname)
                for m in mods:
                    _replace_convs_in_module(
                        m, rank=_r_for(gname), alpha=_a_for(gname),
                        group_name=gname, include_grouped=include_grouped,
                        dropout=lora_dropout, wrapped_list=self._lora_modules)
            if self.lora_mode == 'lowfreq_physics_affine':
                sa_cfg = dict(smooth_affine_opt or {})
                self.smooth_calibrator = SmoothAffineCalibrator(
                    in_ch=bb_kwargs.get('out_ch', 3),
                    hidden=int(sa_cfg.get('hidden', 32)),
                    grids=tuple(sa_cfg.get('grids', (8, 16))),
                    max_gain_delta=float(sa_cfg.get('max_gain_delta', 0.5)),
                    max_bias_delta=float(sa_cfg.get('max_bias_delta', 0.25)),
                )
            elif self.lora_mode in ('lowfreq_physics_veil', 'lowfreq_physics_veil_dec2'):
                sa_cfg = dict(smooth_affine_opt or {})
                self.smooth_calibrator = ResidualVeilCalibrator(
                    in_ch=bb_kwargs.get('out_ch', 3),
                    hidden=int(sa_cfg.get('hidden', 32)),
                    grids=tuple(sa_cfg.get('grids', (8, 16))),
                    max_alpha=float(sa_cfg.get('max_alpha', 0.75)),
                    min_alpha=float(sa_cfg.get('min_alpha', -0.08)),
                    airlight_min=float(sa_cfg.get('airlight_min', 0.60)),
                    shadow_eps=float(sa_cfg.get('shadow_eps', 0.08)),
                    strict_bounds=bool(sa_cfg.get('strict_bounds', False)),
                )""",
        replacement="""        if self.lora_mode in (
            'lowfreq_physics', 'lowfreq_physics_affine', 'lowfreq_physics_veil',
            'lowfreq_physics_veil_dec2', 'pv_dec2_basr', 'pv_full_dec_basr', 'pv_all_gated'
        ):
            # Physics + optional wider decoder/encoder/BASR LoRA paired with low-pass ResidualVeilCalibrator
            lf_targets = OrderedDict()
            if self.lora_mode in ('pv_full_dec_basr', 'pv_all_gated'):
                lf_targets['enc'] = [self.backbone.enc1, self.backbone.enc2]
            if self.lora_mode == 'pv_all_gated':
                lf_targets['bot_seg'] = [self.backbone.bot_seg1, self.backbone.bot_seg2, self.backbone.bot_seg3]
            lf_targets['ms_lfm'] = [self.backbone.asfb1.ms_lfm.mod, self.backbone.asfb2.ms_lfm.mod]
            lf_targets['aniso_lk'] = [m for m in (self.backbone.asfb1.aniso_lk, self.backbone.asfb2.aniso_lk) if m is not None]
            lf_targets['fcsf_low'] = [self.backbone.fcsf3, self.backbone.fcsf2]
            if self.lora_mode in ('lowfreq_physics_veil_dec2', 'pv_dec2_basr', 'pv_full_dec_basr', 'pv_all_gated'):
                lf_targets['dec2'] = [self.backbone.dec2]
            if self.lora_mode in ('pv_dec2_basr', 'pv_full_dec_basr', 'pv_all_gated'):
                if getattr(self.backbone, 'dec2_aniso_lk', None) is not None:
                    lf_targets['dec2_aniso'] = [self.backbone.dec2_aniso_lk]
            if self.lora_mode in ('pv_full_dec_basr', 'pv_all_gated'):
                lf_targets['fcsf1'] = [self.backbone.fcsf1]
                lf_targets['dec1'] = [self.backbone.dec1]
            if self.lora_mode in ('pv_dec2_basr', 'pv_full_dec_basr', 'pv_all_gated'):
                if getattr(self.backbone, 'basr_head', None) is not None:
                    lf_targets['basr'] = [self.backbone.basr_head]
            for gname, mods in lf_targets.items():
                if not mods:
                    continue
                self._group_names.append(gname)
                for m in mods:
                    _replace_convs_in_module(
                        m, rank=_r_for(gname), alpha=_a_for(gname),
                        group_name=gname, include_grouped=include_grouped,
                        dropout=lora_dropout, wrapped_list=self._lora_modules)
            if self.lora_mode == 'lowfreq_physics_affine':
                sa_cfg = dict(smooth_affine_opt or {})
                self.smooth_calibrator = SmoothAffineCalibrator(
                    in_ch=bb_kwargs.get('out_ch', 3),
                    hidden=int(sa_cfg.get('hidden', 32)),
                    grids=tuple(sa_cfg.get('grids', (8, 16))),
                    max_gain_delta=float(sa_cfg.get('max_gain_delta', 0.5)),
                    max_bias_delta=float(sa_cfg.get('max_bias_delta', 0.25)),
                )
            elif self.lora_mode in (
                'lowfreq_physics_veil', 'lowfreq_physics_veil_dec2',
                'pv_dec2_basr', 'pv_full_dec_basr', 'pv_all_gated'
            ):
                sa_cfg = dict(smooth_affine_opt or {})
                self.smooth_calibrator = ResidualVeilCalibrator(
                    in_ch=bb_kwargs.get('out_ch', 3),
                    hidden=int(sa_cfg.get('hidden', 32)),
                    grids=tuple(sa_cfg.get('grids', (8, 16))),
                    max_alpha=float(sa_cfg.get('max_alpha', 0.75)),
                    min_alpha=float(sa_cfg.get('min_alpha', -0.08)),
                    airlight_min=float(sa_cfg.get('airlight_min', 0.60)),
                    shadow_eps=float(sa_cfg.get('shadow_eps', 0.08)),
                    strict_bounds=bool(sa_cfg.get('strict_bounds', False)),
                )""",
    )

    # 2. maritime_lora_loss.py
    loss_p = Path('basicsr/losses/maritime_lora_loss.py')
    loss_text = loss_p.read_text(encoding='utf-8')
    if 'class SkySafeFogClarityLoss' not in loss_text:
        extra_losses = '''

@LOSS_REGISTRY.register()
class SkySafeFogClarityLoss(nn.Module):
    """Maritime physics-guided non-sky fog clarity loss (024 AutoResearch).

    Specifically addresses residual sea-fog haze without darkening/tinting smooth grey sky
    or injecting sandpaper grain into flat sky/water:
      1. Detached smooth non-sky mask M_nonsky(x_hazy) excludes bright, smooth upper-frame sky.
      2. Detached shadow safety mask M_notdark(z_base) forbids crushing dark ship hulls/shadows.
      3. Non-sky soft-DCP hinge pulls hazy non-sky minimum channel only down to natural floor
         `dc_target` (never below it, zero sky darkening).
      4. Structure-gated non-sky local-contrast restoration rewards crisp contrast ONLY on
         regions with real structural variance (`edge_gate(std_z) > 0`), leaving flat sky & calm
         water at ~0 gradient (zero grain!).
      5. Optional gentle non-sky saturation recovery strictly gated on already-colored pixels.
    """

    def __init__(self,
                 dcp_weight: float = 0.25,
                 dc_target: float = 0.06,
                 dc_kernel: int = 11,
                 contrast_weight: float = 0.40,
                 contrast_kernel: int = 15,
                 contrast_gain: float = 1.30,
                 max_contrast: float = 0.18,
                 edge_tau: float = 0.018,
                 sat_weight: float = 0.0,
                 sat_gain: float = 1.25,
                 max_sat: float = 0.45,
                 sky_luma_thr: float = 0.48,
                 sky_std_thr: float = 0.038,
                 sky_y_thr: float = 0.68,
                 shadow_thr: float = 0.12):
        super().__init__()
        self.dcp_weight = float(dcp_weight)
        self.dc_target = float(dc_target)
        self.dc_kernel = int(dc_kernel)
        self.contrast_weight = float(contrast_weight)
        self.contrast_kernel = int(contrast_kernel)
        self.contrast_gain = float(contrast_gain)
        self.max_contrast = float(max_contrast)
        self.edge_tau = float(edge_tau)
        self.sat_weight = float(sat_weight)
        self.sat_gain = float(sat_gain)
        self.max_sat = float(max_sat)
        self.sky_luma_thr = float(sky_luma_thr)
        self.sky_std_thr = float(sky_std_thr)
        self.sky_y_thr = float(sky_y_thr)
        self.shadow_thr = float(shadow_thr)

    @staticmethod
    def _luma(x: torch.Tensor) -> torch.Tensor:
        return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    @staticmethod
    def _local_std(gray: torch.Tensor, k: int) -> torch.Tensor:
        p = k // 2
        g_pad = F.pad(gray, (p, p, p, p), mode='reflect')
        mu = F.avg_pool2d(g_pad, k, stride=1)
        mu2 = F.avg_pool2d(g_pad * g_pad, k, stride=1)
        return torch.sqrt((mu2 - mu * mu).clamp_min(1e-6))

    @staticmethod
    def _hsv_sat(x: torch.Tensor) -> torch.Tensor:
        xc = x.clamp(0.0, 1.0)
        cmax = xc.max(dim=1, keepdim=True)[0]
        cmin = xc.min(dim=1, keepdim=True)[0]
        return (cmax - cmin) / (cmax + 1e-4)

    def forward(self, y: torch.Tensor, x_hazy: torch.Tensor, z_base: torch.Tensor):
        yc = y.clamp(0.0, 1.0)
        luma_y = self._luma(yc)

        with torch.no_grad():
            xh = x_hazy.detach().clamp(0.0, 1.0)
            zb = z_base.detach().clamp(0.0, 1.0)
            luma_x = self._luma(xh)
            luma_z = self._luma(zb)
            std_x = self._local_std(luma_x, self.contrast_kernel)
            std_z = self._local_std(luma_z, self.contrast_kernel)

            h = xh.shape[2]
            yy = torch.linspace(0.0, 1.0, h, device=xh.device, dtype=xh.dtype).view(1, 1, h, 1)
            p_bright = torch.sigmoid((luma_x - self.sky_luma_thr) / 0.08)
            p_smooth = torch.sigmoid((self.sky_std_thr - std_x) / 0.010)
            p_upper = torch.sigmoid((self.sky_y_thr - yy) / 0.08)
            p_sky = (p_bright * p_smooth * p_upper).clamp(0.0, 1.0)
            m_nonsky = (1.0 - p_sky).clamp(0.0, 1.0)
            m_notdark = torch.sigmoid((luma_z - self.shadow_thr) / 0.04)
            m_safe = m_nonsky * m_notdark
            edge_gate = torch.sigmoid((std_z - self.edge_tau) / 0.006)
            m_edge = m_nonsky * edge_gate

        l_dcp = y.new_zeros(())
        dc_mean_val = y.new_zeros(())
        if self.dcp_weight > 0.0:
            min_c = yc.min(dim=1, keepdim=True)[0]
            pk = self.dc_kernel // 2
            dc_erode = -F.max_pool2d(F.pad(-min_c, (pk, pk, pk, pk), mode='reflect'), self.dc_kernel, stride=1)
            dc_avg = F.avg_pool2d(F.pad(min_c, (2, 2, 2, 2), mode='reflect'), 5, stride=1)
            dc_soft = 0.5 * dc_erode + 0.5 * dc_avg
            # Only pull down pixels that still have veil above natural clear floor
            dc_hinge = F.relu(dc_soft - self.dc_target)
            l_dcp = ((m_safe * dc_hinge).sum() / (m_safe.sum() + 1e-4)) * self.dcp_weight
            dc_mean_val = (m_safe * dc_soft.detach()).sum() / (m_safe.sum() + 1e-4)

        l_con = y.new_zeros(())
        std_mean_val = y.new_zeros(())
        if self.contrast_weight > 0.0:
            std_y = self._local_std(luma_y, self.contrast_kernel)
            target_std = (std_z * self.contrast_gain).clamp(max=self.max_contrast)
            l_con = ((m_edge * F.relu(target_std - std_y)).sum() / (m_edge.sum() + 1e-4)) * self.contrast_weight
            std_mean_val = (m_edge * std_y.detach()).sum() / (m_edge.sum() + 1e-4)

        l_sat = y.new_zeros(())
        if self.sat_weight > 0.0:
            sat_y = self._hsv_sat(yc)
            with torch.no_grad():
                sat_z = self._hsv_sat(zb)
                m_col = m_safe * torch.sigmoid((sat_z - 0.06) / 0.02)
                target_sat = (sat_z * self.sat_gain).clamp(max=self.max_sat)
            l_sat = ((m_col * F.relu(target_sat - sat_y)).sum() / (m_col.sum() + 1e-4)) * self.sat_weight

        diag = {
            'diag_sky_frac': p_sky.mean(),
            'diag_nonsky_dc': dc_mean_val,
            'diag_nonsky_std': std_mean_val,
        }
        return l_dcp, l_con, l_sat, diag


@LOSS_REGISTRY.register()
class DifferentiableIQALoss(nn.Module):
    """Hinge-capped differentiable pyiqa NR-IQA auxiliary prior (024 AutoResearch).

    Uses a strict anti-Goodhart target cap: once an image/crop reaches realistic clear-maritime
    quality (`score >= target_cap` for higher-is-better or `score <= target_cap` for lower-is-better),
    the gradient becomes identically zero — preventing adversarial over-sharpening or artifact hacking.
    """

    def __init__(self,
                 metric_name: str = 'musiq',
                 loss_weight: float = 0.05,
                 target_cap: float = 68.0,
                 scale_divisor: float = 100.0,
                 every_iter: int = 2,
                 resize_to: int = 0):
        super().__init__()
        import os as _os
        _os.environ.setdefault('HF_HUB_OFFLINE', '1')
        import pyiqa as _pyiqa

        self.metric_name = str(metric_name)
        self.loss_weight = float(loss_weight)
        self.target_cap = float(target_cap)
        self.scale_divisor = float(scale_divisor)
        self.every_iter = max(1, int(every_iter))
        self.resize_to = int(resize_to)

        self.metric = _pyiqa.create_metric(self.metric_name, as_loss=True)
        self.lower_better = bool(getattr(self.metric, 'lower_better', False))
        for p in self.metric.parameters():
            p.requires_grad_(False)
        self.metric.eval()

    def train(self, mode=True):
        super().train(mode)
        self.metric.eval()
        return self

    def forward(self, y: torch.Tensor):
        xin = y.clamp(0.0, 1.0)
        if self.resize_to > 0 and (xin.shape[-2] != self.resize_to or xin.shape[-1] != self.resize_to):
            xin = F.interpolate(xin, size=(self.resize_to, self.resize_to), mode='bilinear', align_corners=False)
        score = self.metric(xin)
        if self.lower_better:
            hinge = F.relu(score - self.target_cap)
        else:
            hinge = F.relu(self.target_cap - score)
        loss = (hinge.mean() / max(self.scale_divisor, 1e-6)) * self.loss_weight
        return loss, score.detach().mean()
'''
        loss_p.write_text(loss_text + extra_losses, encoding='utf-8')
        print(f'[OK] Appended SkySafeFogClarityLoss & DifferentiableIQALoss to {loss_p}')
    else:
        print(f'[SKIP] {loss_p.name}: already patched')

    # 3. maritime_lora_model.py
    model_p = Path('basicsr/models/maritime_lora_model.py')
    patch_file(
        model_p,
        marker="self.cri_sky_clarity",
        target="""        self.cri_dcp = _maybe_loss('dcp_opt')
        self.cri_disp = _maybe_loss('dispersion_opt')
        self.cri_tv = _maybe_loss('tv_opt')""",
        replacement="""        self.cri_dcp = _maybe_loss('dcp_opt')
        self.cri_disp = _maybe_loss('dispersion_opt')
        self.cri_tv = _maybe_loss('tv_opt')
        # 024 AutoResearch sky-safe physics clarity + hinge-capped differentiable IQA prior
        self.cri_sky_clarity = _maybe_loss('sky_clarity_opt')
        self.cri_iqa = _maybe_loss('iqa_opt')""",
    )
    patch_file(
        model_p,
        marker="l_sky_dcp",
        target="""        if self.cri_tv is not None:
            l_tv = self.cri_tv(self.output - z_base)
            l_total = l_total + l_tv
            loss_dict['l_tv'] = l_tv""",
        replacement="""        if self.cri_tv is not None:
            l_tv = self.cri_tv(self.output - z_base)
            l_total = l_total + l_tv
            loss_dict['l_tv'] = l_tv

        # 024 Sky-safe maritime non-sky fog clarity loss
        if self.cri_sky_clarity is not None:
            l_sdcp, l_scon, l_ssat, s_diag = self.cri_sky_clarity(self.output, self.lq, z_base)
            if self.cri_sky_clarity.dcp_weight > 0:
                l_total = l_total + l_sdcp
                loss_dict['l_sky_dcp'] = l_sdcp
            if self.cri_sky_clarity.contrast_weight > 0:
                l_total = l_total + l_scon
                loss_dict['l_sky_con'] = l_scon
            if self.cri_sky_clarity.sat_weight > 0:
                l_total = l_total + l_ssat
                loss_dict['l_sky_sat'] = l_ssat
            for dk, dv in s_diag.items():
                loss_dict[dk] = dv

        # 024 Hinge-capped differentiable NR-IQA prior
        if self.cri_iqa is not None and (current_iter % self.cri_iqa.every_iter == 0):
            l_iqa, iqa_sc = self.cri_iqa(self.output)
            l_total = l_total + l_iqa
            loss_dict['l_iqa'] = l_iqa
            loss_dict['diag_iqa_score'] = iqa_sc""",
    )

    # 4. online_maritime_haze_prompt_dataset.py
    prompt_ds_p = Path('basicsr/data/online_maritime_haze_prompt_dataset.py')
    patch_file(
        prompt_ds_p,
        marker="real_hazy_mix_prob",
        target="""        self.use_hflip = bool(opt.get('use_hflip', True))
        self.eval_seed = int(opt.get('eval_seed', 20261210))""",
        replacement="""        self.use_hflip = bool(opt.get('use_hflip', True))
        self.eval_seed = int(opt.get('eval_seed', 20261210))
        self.real_hazy_mix_prob = float(opt.get('real_hazy_mix_prob', 0.0))
        self.real_hazy_paths = []
        if self.phase == 'train' and self.real_hazy_mix_prob > 0.0 and opt.get('real_hazy_root'):
            rh_root = os.path.expanduser(opt['real_hazy_root'])
            rh_meta = os.path.expanduser(opt['real_hazy_meta']) if opt.get('real_hazy_meta') else None
            if rh_meta and os.path.isfile(rh_meta):
                for ln in open(rh_meta, 'r', encoding='utf-8'):
                    rel_h = ln.strip().split()[0] if ln.strip() else ''
                    if rel_h:
                        fp = os.path.join(rh_root, rel_h)
                        if os.path.isfile(fp):
                            self.real_hazy_paths.append((rel_h, fp))""",
    )
    patch_file(
        prompt_ds_p,
        marker="Optional 016f hybrid real-hazy mixing",
        target="""        pair_idx, label = self.samples[index]
        rel, gt_path, dep_path = self.pairs[pair_idx]""",
        replacement="""        pair_idx, label = self.samples[index]
        rel, gt_path, dep_path = self.pairs[pair_idx]

        # Optional 016f hybrid real-hazy mixing on label 0 (hazy) during training
        if (self.phase == 'train' and label == 0 and self.real_hazy_paths
                and random.random() < self.real_hazy_mix_prob):
            rh_rel, rh_fp = random.choice(self.real_hazy_paths)
            bgr_rh = cv2.imread(rh_fp, cv2.IMREAD_COLOR)
            if bgr_rh is not None:
                img_rgb = cv2.cvtColor(bgr_rh, cv2.COLOR_BGR2RGB)
                h0, w0 = img_rgb.shape[:2]
                cs = self.crop_size
                if self.resize_short_side_range is not None:
                    s_lo, s_hi = self.resize_short_side_range
                    tgt_s = random.randint(int(s_lo), int(s_hi))
                    short = min(h0, w0)
                    ratio = float(tgt_s) / float(max(short, 1))
                    nh = max(cs, int(round(h0 * ratio)))
                    nw = max(cs, int(round(w0 * ratio)))
                    if max(nh, nw) > self.max_synth_long_side and min(nh, nw) > cs:
                        cr = float(self.max_synth_long_side) / float(max(nh, nw))
                        nh = max(cs, int(round(nh * cr)))
                        nw = max(cs, int(round(nw * cr)))
                    interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_CUBIC
                    img_rgb = cv2.resize(img_rgb, (nw, nh), interpolation=interp)
                elif cs > 0 and min(h0, w0) < cs:
                    ratio = float(cs) / float(max(min(h0, w0), 1))
                    img_rgb = cv2.resize(img_rgb, (max(cs, int(round(w0 * ratio))), max(cs, int(round(h0 * ratio)))), interpolation=cv2.INTER_CUBIC)
                hh, ww = img_rgb.shape[:2]
                if cs > 0 and hh >= cs and ww >= cs:
                    top = random.randint(0, hh - cs)
                    left = random.randint(0, ww - cs)
                    img_rgb = img_rgb[top:top + cs, left:left + cs]
                if self.use_hflip and random.random() < 0.5:
                    img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
                t = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1).float().div_(255.0)
                t = F.interpolate(t.unsqueeze(0), size=(self.clip_size, self.clip_size), mode='bicubic', align_corners=False, antialias=True).squeeze(0)
                t = (t - self.clip_mean) / self.clip_std
                return {'lq': t, 'label': 0, 'lq_path': f'real::{rh_rel}::c0'}""",
    )
    print('ALL PATCHES APPLIED CLEANLY!')


if __name__ == '__main__':
    main()
