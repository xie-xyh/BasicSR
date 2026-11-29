"""MaritimeLoRANet (017): Physics-decoupled ConvLoRA wrapper for MaritimeSFNet.

Loads a synthetic-pretrained MaritimeSFNet checkpoint (e.g. 014d or 015e),
losslessly folds all AnisoRepConv3x3 blocks via `fold_reparam()`, freezes the
entire backbone, and injects strictly zero-initialized ConvLoRA2d adapters into
selectable physics-decoupled or ablation-control target groups:

- `physics_4groups` (Ours): ms_lfm, aniso_lk, axial_global, fcsf, basr
- `physics_gated` (BiLaLoRA-inspired): physics_4groups + learnable per-group
  sigmoid gates alpha_g in (0, 2) initialized at 1.0
- `dual_lora` (PiSA-SR-inspired): decoupled tone (ms_lfm, basr) and detail
  (aniso_lk, axial_global, fcsf) LoRA branches with runtime scale knobs
- `full_plus_physics`: physics_4groups + lightweight LoRA on decoder dec1/dec2
- `uniform_all` (Ablation baseline): uniform low-rank LoRA across all eligible
  Conv2d layers in the folded backbone

Key engineering guarantees:
1. Exact step-0 identity: lora_B is zero-initialized, so output == F_0(x) at
   initialization with 0.00e+00 max diff.
2. Zero-copy frozen reference pass: `with net.disable_lora():` temporarily
   bypasses all LoRA branches to compute z_0 = F_0(x) without duplicating the
   backbone in VRAM.
3. Exact lossless merge: `merge_lora()` folds every ConvLoRA2d (when groups==1)
   directly back into base Conv2d weights for zero inference overhead.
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


class ConvLoRA2d(nn.Module):
    """Zero-initialized low-rank adapter wrapping a frozen nn.Conv2d.

    For standard convolutions (groups == 1):
        Delta_W = (alpha / rank) * B @ A, implemented as
        B(1x1, r->out) o A(kh x kw, in->r, same stride/padding/dilation).
    For grouped/depthwise convolutions (groups > 1):
        Uses a lightweight depthwise-preserving residual branch (zero-init
        channel scale + optional depthwise delta) if `allow_grouped=True`.
    """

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

        eff_rank = max(1, min(int(rank), self.in_channels // self.groups, self.out_channels // self.groups))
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
            # Depthwise / grouped conv: low-rank per-group is degenerate (in_c/g == 1),
            # so use a zero-initialized channel-wise gain delta (exact mergeable!).
            self.lora_a = None
            self.lora_b = None
            self.dw_scale = nn.Parameter(torch.zeros(self.out_channels, 1, 1, 1))

        self._disabled = False
        self._runtime_scale = 1.0
        self._group_gate_ref = None  # optional callable returning scalar gate tensor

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
        # Depthwise multiplicative kernel scale: (1 + scale * gate) * base_conv(x)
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
            # lora_b: (out, r, 1, 1), lora_a: (r, in, kh, kw) -> einsum 'or,rikh->oikh'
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
                 detail_scale: float = 1.0):
        super().__init__()
        self.lora_mode = str(lora_mode)
        self.enable_group_gates = bool(enable_group_gates or lora_mode == 'physics_gated')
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
            # Drop training-only deep-supervision aux heads if present in ckpt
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

        def _r_for(gname):
            return int(group_ranks.get(gname, rank))

        def _a_for(gname):
            r_val = _r_for(gname)
            return float(r_val if alpha is None else alpha)

        if self.lora_mode in ('physics_4groups', 'physics_gated', 'dual_lora', 'full_plus_physics'):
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

        # 6. Dual-LoRA runtime scaling (PiSA-SR style)
        if self.lora_mode == 'dual_lora':
            self.set_dual_scales(self.tone_scale, self.detail_scale)

        self.diagnostics = {}

    def set_dual_scales(self, tone_scale: float = 1.0, detail_scale: float = 1.0):
        """Adjust tone ({ms_lfm, basr}) and detail ({aniso_lk, axial_global, fcsf}) LoRA scales."""
        self.tone_scale = float(tone_scale)
        self.detail_scale = float(detail_scale)
        for lm in self._lora_modules:
            if lm.group_name in ('ms_lfm', 'basr'):
                lm.set_runtime_scale(self.tone_scale)
            else:
                lm.set_runtime_scale(self.detail_scale)

    @contextmanager
    def disable_lora(self):
        """Temporarily disable all LoRA branches to run the exact frozen backbone F_0."""
        prev = [m._disabled for m in self._lora_modules]
        try:
            for m in self._lora_modules:
                m.set_disabled(True)
            yield
        finally:
            for m, flag in zip(self._lora_modules, prev):
                m.set_disabled(flag)

    def forward(self, image):
        out = self.backbone(image)
        diag = OrderedDict(self.backbone.diagnostics)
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
        return {
            'lora_mode': self.lora_mode,
            'num_lora_layers': len(self._lora_modules),
            'total_params': total,
            'trainable_params': trainable,
            'trainable_pct': 100.0 * trainable / max(total, 1),
            'by_group': by_group,
        }
