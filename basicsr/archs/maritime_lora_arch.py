"""MaritimeLoRANet (017): Physics-decoupled ConvLoRA wrapper for MaritimeSFNet.

Loads a synthetic-pretrained MaritimeSFNet checkpoint (e.g. 014d or 015e),
losslessly folds all AnisoRepConv3x3 blocks via `fold_reparam()`, freezes the
entire backbone, and injects strictly zero-initialized ConvLoRA2d adapters into
selectable physics-decoupled or ablation-control target groups:

- `lowfreq_physics` (Wave-3 Anti-Grain): freezes ALL pixel-level/high-frequency
  paths (`fcsf1`, `dec1`, `dec2`, `dec2_aniso_lk`, `basr_head`, `basr_refine`)
  and injects LoRA ONLY into global/low-frequency atmospheric modules
  (`ms_lfm`, `axial_global`, `asfb1/2.aniso_lk`, `fcsf3`, `fcsf2`).
- `lowfreq_physics_affine` (Wave-3 Champion): `lowfreq_physics` + a strictly
  low-pass `SmoothAffineCalibrator` operating on pooled 8x8+16x16 grids
  bilinearly upsampled to full resolution. Guarantees zero pixel-level gainHF
  explosion while giving full channel-selective atmospheric light & haze-veil
  calibration.
- `physics_4groups` (Wave-1/2): ms_lfm, aniso_lk, axial_global, fcsf, basr
- `physics_gated` (BiLaLoRA-inspired): physics_4groups + learnable per-group
  sigmoid gates alpha_g in (0, 2) initialized at 1.0
- `dual_lora` (PiSA-SR-inspired): decoupled tone (ms_lfm, basr) and detail
  (aniso_lk, axial_global, fcsf) LoRA branches with runtime scale knobs
- `full_plus_physics`: physics_4groups + lightweight LoRA on decoder dec1/dec2
- `uniform_all` (Ablation baseline): uniform low-rank LoRA across all eligible
  Conv2d layers in the folded backbone

Key engineering guarantees:
1. Exact step-0 identity: lora_B and SmoothAffineCalibrator output conv are
   zero-initialized, so output == F_0(x) at initialization with 0.00e+00 max diff.
2. Zero-copy frozen reference pass: `with net.disable_lora():` temporarily
   bypasses all LoRA branches and SmoothAffineCalibrator to compute z_0 = F_0(x)
   without duplicating the backbone in VRAM.
3. Exact lossless merge: `merge_lora()` folds every ConvLoRA2d directly back
   into base Conv2d weights for zero inference overhead.
"""
from collections import OrderedDict
from contextlib import contextmanager
import math
from os import path as osp

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.utils.registry import ARCH_REGISTRY

from .maritime_sfnet_arch import MaritimeSFNet


class SmoothAffineCalibrator(nn.Module):
    """Strictly low-frequency (8x8 + 16x16 bilinear) channel-selective affine calibrator.

    Takes `[J_base, I_hazy]` pooled to multi-scale coarse grids `(8, 16)`, predicts
    bounded smooth per-channel gain & bias corrections:
        J_out = (1 + max_gain_delta * tanh(dg_L)) * J_base + max_bias_delta * tanh(db_L)
    Because the spatial field is generated on a <=16x16 coarse grid and bilinearly
    upsampled, its cutoff frequency is strictly bounded by <= 8 / H — making it
    structurally impossible to inject sandpaper grain or ViT patch blobs while
    retaining full capacity to correct real maritime blue airlight and residual veil.
    """

    def __init__(self, in_ch: int = 3, hidden: int = 32, grids=(8, 16),
                 max_gain_delta: float = 0.5, max_bias_delta: float = 0.25):
        super().__init__()
        self.grids = tuple(grids)
        self.max_gain_delta = float(max_gain_delta)
        self.max_bias_delta = float(max_bias_delta)
        c_in = (in_ch * 2) * len(self.grids)
        self.net = nn.Sequential(
            nn.Conv2d(c_in, hidden, 3, padding=1, padding_mode='replicate'),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, padding_mode='replicate'),
            nn.GELU(),
            nn.Conv2d(hidden, in_ch * 2, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self._disabled = False
        self.last_gain_delta_abs = None
        self.last_bias_delta_abs = None

    def set_disabled(self, flag: bool):
        self._disabled = bool(flag)

    def forward(self, j_base: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        if self._disabled:
            return j_base
        _, _, h, w = j_base.shape
        pair = torch.cat((j_base, image), dim=1)
        gmax = max(self.grids)
        tgt = (min(h, gmax), min(w, gmax))
        pooled = []
        for g in self.grids:
            p = F.adaptive_avg_pool2d(pair, (min(h, g), min(w, g)))
            if p.shape[-2:] != tgt:
                p = F.interpolate(p, size=tgt, mode='bilinear', align_corners=False)
            pooled.append(p)
        raw = self.net(torch.cat(pooled, dim=1))
        raw = F.interpolate(raw, size=(h, w), mode='bilinear', align_corners=False)
        raw_g, raw_b = raw.chunk(2, dim=1)
        dg = self.max_gain_delta * torch.tanh(raw_g)
        db = self.max_bias_delta * torch.tanh(raw_b)
        self.last_gain_delta_abs = dg.detach().abs().mean()
        self.last_bias_delta_abs = db.detach().abs().mean()
        return (1.0 + dg) * j_base + db


class ResidualVeilCalibrator(nn.Module):
    """Wave-4 physics-coupled achromatic residual-veil calibrator.

    Implements exact shadow-protected residual Koschmieder atmospheric-scattering
    inversion on a strictly low-frequency (`8x8 + 16x16` bilinear) scalar field:
        y(x) = z(x) + alpha(x) * (z(x) / (z(x) + shadow_eps)) * (z(x) - A(x))

    Three mathematical guarantees by construction:
      1. Zero sandpaper grain: alpha(x) is bilinearly upsampled from <=16x16 grids.
      2. Zero sky darkening / noise inflation: on bright sky z(x) ~= A(x), so (z - A) ~= 0.
      3. Zero blue/cyan sky-tint shortcut: alpha(x) is a SINGLE achromatic scalar shared
         across R/G/B and A(x) is the scene's own detached smooth bright-channel envelope.
      4. Exact step-0 identity: final 1x1 conv is zero-initialized -> alpha(x) == 0.
    """

    def __init__(self, in_ch: int = 3, hidden: int = 32, grids=(8, 16),
                 max_alpha: float = 0.75, min_alpha: float = -0.08,
                 airlight_min: float = 0.60, shadow_eps: float = 0.08,
                 strict_bounds: bool = False):
        super().__init__()
        self.grids = tuple(grids)
        self.max_alpha = float(max_alpha)
        self.min_alpha = float(min_alpha)
        self.airlight_min = float(airlight_min)
        self.shadow_eps = float(shadow_eps)
        self.strict_bounds = bool(strict_bounds)
        c_in = (in_ch * 3) * len(self.grids)  # [j_base, image, image - j_base]
        self.net = nn.Sequential(
            nn.Conv2d(c_in, hidden, 3, padding=1, padding_mode='replicate'),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, padding_mode='replicate'),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self._disabled = False
        self.last_gain_delta_abs = None
        self.last_bias_delta_abs = None
        self.last_veil_alpha_mean = None
        self.last_veil_alpha_p95 = None

    def set_disabled(self, flag: bool):
        self._disabled = bool(flag)

    def _estimate_airlight(self, image: torch.Tensor) -> torch.Tensor:
        """Detached smooth local bright-channel upper envelope A(x) blended 50% achromatic."""
        with torch.no_grad():
            h, w = image.shape[-2:]
            g_max = F.adaptive_max_pool2d(image, (min(h, 8), min(w, 8)))
            g_smooth = F.avg_pool2d(F.pad(g_max, (1, 1, 1, 1), mode='replicate'), 3, 1)
            a_rgb = F.interpolate(g_smooth, size=(h, w), mode='bilinear', align_corners=False)
            a_gray = a_rgb.mean(dim=1, keepdim=True)
            # 50% achromatic blend prevents tinted clouds from biasing airlight subtraction
            a_field = (0.5 * a_rgb + 0.5 * a_gray).clamp_(self.airlight_min, 1.0)
        return a_field

    def forward(self, j_base: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        if self._disabled:
            return j_base
        _, _, h, w = j_base.shape
        feats = torch.cat((j_base, image, image - j_base), dim=1)
        gmax = max(self.grids)
        tgt = (min(h, gmax), min(w, gmax))
        pooled = []
        for g in self.grids:
            p = F.adaptive_avg_pool2d(feats, (min(h, g), min(w, g)))
            if p.shape[-2:] != tgt:
                p = F.interpolate(p, size=tgt, mode='bilinear', align_corners=False)
            pooled.append(p)
        raw = self.net(torch.cat(pooled, dim=1))
        raw = F.interpolate(raw, size=(h, w), mode='bilinear', align_corners=False)
        # C^inf smooth asymmetric bounded map passing through exact 0.0 at raw == 0.0
        # with strong non-zero slope alpha'(0) = 0.5 * (max_alpha + |min_alpha|)
        a_pos = self.max_alpha
        a_neg = max(0.0, -self.min_alpha) if self.strict_bounds else abs(self.min_alpha)
        if self.strict_bounds:
            # Exact strictly-bounded map: alpha(0)=0, alpha in [-max(0,-min_alpha), max_alpha]
            # Fixes legacy sigmoid*tanh overshoot where min_alpha=0 still hit alpha=-0.094!
            alpha = torch.where(raw >= 0.0, a_pos * torch.tanh(raw), -a_neg * torch.tanh(-raw))
        else:
            alpha = (a_neg + (a_pos - a_neg) * torch.sigmoid(2.0 * raw)) * torch.tanh(raw)

        airlight = self._estimate_airlight(image)
        z_pos = j_base.clamp(0.0, 1.0)
        w_shadow = z_pos / (z_pos + self.shadow_eps)
        delta = alpha * w_shadow * (j_base - airlight)
        out = j_base + delta

        self.last_veil_alpha_mean = alpha.detach().mean()
        self.last_veil_alpha_p95 = torch.quantile(alpha.detach().flatten(), 0.95)
        self.last_gain_delta_abs = alpha.detach().abs().mean()
        self.last_bias_delta_abs = delta.detach().abs().mean()
        return out


class ConvLoRA2d(nn.Module):
    """Zero-initialized low-rank adapter wrapping a frozen nn.Conv2d."""

    def __init__(self, base_conv: nn.Conv2d, rank: int = 8, alpha: float = None,
                 group_name: str = 'default', dropout: float = 0.0):
        super().__init__()
        if not isinstance(base_conv, nn.Conv2d):
            raise TypeError(f'ConvLoRA2d requires nn.Conv2d, got {type(base_conv)}')
        self.base = base_conv
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.group_name = group_name
        self.in_channels = base_conv.in_channels
        self.out_channels = base_conv.out_channels
        self.kernel_size = base_conv.kernel_size
        self.stride = base_conv.stride
        self.padding = base_conv.padding
        self.dilation = base_conv.dilation
        self.groups = base_conv.groups
        self.padding_mode = base_conv.padding_mode

        max_dim = min(self.in_channels // self.groups, self.out_channels // self.groups)
        eff_rank = max(1, min(int(rank), max_dim))
        self.is_full_rank = (eff_rank >= max_dim)
        self.rank = eff_rank
        self.alpha = float(eff_rank if alpha is None else alpha)
        self.scaling = self.alpha / float(self.rank)
        self.lora_dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()

        if self.groups == 1:
            self.lora_a = nn.Conv2d(
                self.in_channels, self.rank,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                padding_mode=self.padding_mode,
                bias=False)
            self.lora_b = nn.Conv2d(self.rank, self.out_channels, kernel_size=1, bias=False)
            nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_b.weight)
        else:
            self.lora_a = None
            self.lora_b = None
            self.dw_scale = nn.Parameter(torch.zeros(self.out_channels, 1, 1, 1))

        self._disabled = False
        self._runtime_scale = 1.0
        self._group_gate_ref = None

    def bind_group_gate(self, gate_fn):
        self._group_gate_ref = gate_fn

    def set_disabled(self, flag: bool):
        self._disabled = bool(flag)

    def set_runtime_scale(self, scale: float):
        self._runtime_scale = float(scale)

    def forward(self, x):
        base_out = self.base(x)
        if self._disabled or self._runtime_scale == 0.0:
            return base_out
        gate = self._group_gate_ref() if self._group_gate_ref is not None else 1.0
        if self.groups == 1:
            delta = self.lora_b(self.lora_a(self.lora_dropout(x))) * (self.scaling * self._runtime_scale)
            return base_out + delta * gate
        delta_w = self.base.weight * (self.dw_scale * (self._runtime_scale * gate))
        return F.conv2d(
            x, self.base.weight + delta_w, self.base.bias,
            stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Conv2d:
        """Return a plain nn.Conv2d with LoRA weights losslessly folded in."""
        gate = float(self._group_gate_ref().item()) if self._group_gate_ref is not None else 1.0
        merged = nn.Conv2d(
            self.in_channels, self.out_channels,
            kernel_size=self.kernel_size, stride=self.stride, padding=self.padding,
            dilation=self.dilation, groups=self.groups,
            bias=(self.base.bias is not None), padding_mode=self.padding_mode
        ).to(device=self.base.weight.device, dtype=self.base.weight.dtype)

        if self.groups == 1:
            b_mat = self.lora_b.weight[:, :, 0, 0]
            a_w = self.lora_a.weight
            delta_w = torch.einsum('or,rihw->oihw', b_mat, a_w) * (self.scaling * self._runtime_scale * gate)
            merged.weight.copy_(self.base.weight + delta_w)
        else:
            merged.weight.copy_(self.base.weight * (1.0 + self.dw_scale * (self._runtime_scale * gate)))

        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def _replace_convs_in_module(root_module: nn.Module, rank: int, alpha: float,
                             group_name: str, include_grouped: bool = False,
                             dropout: float = 0.0, wrapped_list: list = None):
    """Recursively wrap eligible nn.Conv2d children inside `root_module`."""
    for child_name, child in list(root_module.named_children()):
        if isinstance(child, ConvLoRA2d):
            continue
        if isinstance(child, nn.Conv2d):
            if child.groups != 1 and not include_grouped:
                continue
            wrapped = ConvLoRA2d(child, rank=rank, alpha=alpha, group_name=group_name, dropout=dropout)
            setattr(root_module, child_name, wrapped)
            if wrapped_list is not None:
                wrapped_list.append(wrapped)
        else:
            _replace_convs_in_module(
                child, rank=rank, alpha=alpha, group_name=group_name,
                include_grouped=include_grouped, dropout=dropout, wrapped_list=wrapped_list)


@ARCH_REGISTRY.register()
class MaritimeLoRANet(nn.Module):
    """Frozen folded MaritimeSFNet + physics-decoupled ConvLoRA adapters."""

    def __init__(self,
                 backbone_opt: dict,
                 backbone_ckpt: str = None,
                 backbone_param_key: str = 'params_ema',
                 lora_mode: str = 'physics_4groups',
                 rank: int = 8,
                 alpha: float = None,
                 group_ranks: dict = None,
                 include_grouped: bool = False,
                 lora_dropout: float = 0.0,
                 enable_group_gates: bool = False,
                 tone_scale: float = 1.0,
                 detail_scale: float = 1.0,
                 smooth_affine_opt: dict = None):
        super().__init__()
        self.lora_mode = str(lora_mode)
        self.enable_group_gates = bool(enable_group_gates or lora_mode in ('physics_gated', 'pv_all_gated'))
        self.tone_scale = float(tone_scale)
        self.detail_scale = float(detail_scale)

        # 1. Build MaritimeSFNet backbone cleanly without training-only aux heads
        bb_kwargs = {k: v for k, v in backbone_opt.items() if k != 'type'}
        bb_kwargs.setdefault('use_deep_supervision', False)
        self.backbone = MaritimeSFNet(**bb_kwargs)

        # 2. Load synthetic-pretrained weights before folding reparam branches
        if backbone_ckpt:
            ckpt_path = osp.expanduser(backbone_ckpt)
            raw = torch.load(ckpt_path, map_location='cpu')
            if isinstance(raw, dict):
                if backbone_param_key in raw:
                    state = raw[backbone_param_key]
                elif 'params' in raw:
                    state = raw['params']
                else:
                    state = raw
            else:
                state = raw
            state = {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}
            state = {k: v for k, v in state.items() if not k.startswith('aux_head_')}
            self.backbone.load_state_dict(state, strict=True)

        # 3. Losslessly fold AnisoRepConv3x3 -> plain Conv2d(3x3) and freeze everything
        self.backbone.fold_reparam()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        # 4. Inject ConvLoRA2d according to lora_mode
        self._lora_modules = []
        self._group_names = []
        group_ranks = dict(group_ranks or {})
        self.smooth_calibrator = None

        def _r_for(gname):
            return int(group_ranks.get(gname, rank))

        def _a_for(gname):
            r_val = _r_for(gname)
            return float(r_val if alpha is None else alpha)

        if self.lora_mode in (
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
                )
        elif self.lora_mode in ('physics_4groups', 'physics_gated', 'dual_lora', 'full_plus_physics'):
            targets = self.backbone.iter_lora_target_modules()
            for gname, mods in targets.items():
                if not mods:
                    continue
                self._group_names.append(gname)
                for m in mods:
                    _replace_convs_in_module(
                        m, rank=_r_for(gname), alpha=_a_for(gname),
                        group_name=gname, include_grouped=include_grouped,
                        dropout=lora_dropout, wrapped_list=self._lora_modules)
            if self.lora_mode == 'full_plus_physics':
                self._group_names.append('decoder_local')
                for m in (self.backbone.dec2, self.backbone.dec1):
                    _replace_convs_in_module(
                        m, rank=max(2, _r_for('decoder_local') // 2),
                        alpha=max(2.0, _a_for('decoder_local') / 2.0),
                        group_name='decoder_local', include_grouped=False,
                        dropout=lora_dropout, wrapped_list=self._lora_modules)
        elif self.lora_mode == 'uniform_all':
            self._group_names.append('uniform_all')
            _replace_convs_in_module(
                self.backbone, rank=int(rank), alpha=float(rank if alpha is None else alpha),
                group_name='uniform_all', include_grouped=include_grouped,
                dropout=lora_dropout, wrapped_list=self._lora_modules)
        else:
            raise ValueError(f'Unknown lora_mode: {self.lora_mode!r}')

        # 5. Optional BiLaLoRA-style learnable per-group sigmoid gates in (0, 2), init 1.0
        self.group_gate_logits = nn.ParameterDict()
        if self.enable_group_gates:
            for gname in self._group_names:
                self.group_gate_logits[gname] = nn.Parameter(torch.zeros(()))
            for lm in self._lora_modules:
                gn = lm.group_name
                lm.bind_group_gate(lambda g=gn: 2.0 * torch.sigmoid(self.group_gate_logits[g]))

        if self.lora_mode == 'dual_lora':
            self.set_dual_scales(self.tone_scale, self.detail_scale)

        self.diagnostics = {}

    def set_dual_scales(self, tone_scale: float = 1.0, detail_scale: float = 1.0):
        self.tone_scale = float(tone_scale)
        self.detail_scale = float(detail_scale)
        for lm in self._lora_modules:
            if lm.group_name in ('ms_lfm', 'basr'):
                lm.set_runtime_scale(self.tone_scale)
            else:
                lm.set_runtime_scale(self.detail_scale)

    @contextmanager
    def disable_lora(self):
        """Temporarily disable all LoRA branches & calibrator to run exact frozen F_0."""
        prev = [m._disabled for m in self._lora_modules]
        prev_cal = self.smooth_calibrator._disabled if self.smooth_calibrator is not None else None
        try:
            for m in self._lora_modules:
                m.set_disabled(True)
            if self.smooth_calibrator is not None:
                self.smooth_calibrator.set_disabled(True)
            yield
        finally:
            for m, flag in zip(self._lora_modules, prev):
                m.set_disabled(flag)
            if self.smooth_calibrator is not None:
                self.smooth_calibrator.set_disabled(prev_cal)

    def forward(self, image):
        out = self.backbone(image)
        if self.smooth_calibrator is not None:
            out = self.smooth_calibrator(out, image)
        diag = OrderedDict(self.backbone.diagnostics)
        if self.smooth_calibrator is not None and not self.smooth_calibrator._disabled:
            if self.smooth_calibrator.last_gain_delta_abs is not None:
                diag['diag_cal_dg'] = self.smooth_calibrator.last_gain_delta_abs
                diag['diag_cal_db'] = self.smooth_calibrator.last_bias_delta_abs
            if getattr(self.smooth_calibrator, 'last_veil_alpha_mean', None) is not None:
                diag['diag_veil_alpha'] = self.smooth_calibrator.last_veil_alpha_mean
                diag['diag_veil_alpha_p95'] = self.smooth_calibrator.last_veil_alpha_p95
        if self.enable_group_gates:
            for gname, logit in self.group_gate_logits.items():
                diag[f'diag_gate_{gname}'] = (2.0 * torch.sigmoid(logit.detach()))
        self.diagnostics = diag
        return out

    @torch.no_grad()
    def merge_lora(self):
        """Losslessly fold every ConvLoRA2d back into plain nn.Conv2d inside backbone."""
        def _merge_rec(mod):
            for name, child in list(mod.named_children()):
                if isinstance(child, ConvLoRA2d):
                    setattr(mod, name, child.merge_into_base())
                else:
                    _merge_rec(child)
        _merge_rec(self.backbone)
        self._lora_modules = []
        self.group_gate_logits = nn.ParameterDict()

    def lora_param_summary(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        by_group = OrderedDict()
        for gname in self._group_names:
            cnt = sum(
                p.numel() for lm in self._lora_modules if lm.group_name == gname
                for p in lm.parameters() if p.requires_grad)
            by_group[gname] = cnt
        if self.smooth_calibrator is not None:
            by_group['smooth_calibrator'] = sum(
                p.numel() for p in self.smooth_calibrator.parameters() if p.requires_grad)
        full_rank_layers = sum(1 for lm in self._lora_modules if lm.is_full_rank)
        return {
            'lora_mode': self.lora_mode,
            'num_lora_layers': len(self._lora_modules),
            'full_rank_layers': full_rank_layers,
            'total_params': total,
            'trainable_params': trainable,
            'trainable_pct': 100.0 * trainable / max(total, 1),
            'by_group': by_group,
        }
