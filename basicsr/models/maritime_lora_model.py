"""MaritimeLoRAModel (017): Unsupervised/dual-domain LoRA training for MaritimeSFNet.

Inherits SDLoRAModel's clean trainable-only checkpoint saving, loading, EMA, and
optimizer logging, and combines:
- Frozen-backbone zero-copy reference pass z_base = F_0(lq)
- Wave-3 CLIP guidance (`clip_guide_opt`: Zero-Shot Ortho / Learned 016b / CLIP Surgery / RN101)
- Wave-3 CLIP-RN101 5-stage perceptual MSE lock (`clip_mse_opt`: CoA / CLIP-LIT `L_clip_MSE`)
- Wave-3 anti-grain guard (`antigrain_opt`: smooth-region HF increase hinge + chroma + range)
- Legacy Wave-1/2 losses (`clip_prompt_opt`, `vgg_struct_opt`, `mscn_nss_opt`, `chroma_guard_opt`)
- Optional physical priors (`dcp_opt`, `dispersion_opt`, `tv_opt`)
- Optional aligned pseudo-pair supervision (`pixel_opt` when `gt` is provided)
- Optional CoA/BiProLoRA-style synthetic OWH replay (`syn_replay_opt`)

Wave-3 Bug Fix:
- Snapshots real-hazy `bare_net.diagnostics` BEFORE executing `syn_replay`, so logged
  `diag_basr_gain / diag_fcsf*` are never overwritten by the synthetic replay pass.
- Logs live `diag_smooth_hf_ratio` (smooth-region HF of `output` / `z_base`) so any
  sandpaper grain inflation is caught immediately in TensorBoard / SwanLab.
"""
from collections import OrderedDict

import torch
from torch.nn import functional as F

from basicsr.losses import build_loss
from basicsr.utils import get_root_logger
from basicsr.utils.dist_util import master_only
from basicsr.utils.registry import MODEL_REGISTRY

from .sdlora_model import SDLoRAModel


@MODEL_REGISTRY.register()
class MaritimeLoRAModel(SDLoRAModel):
    """Parameter-efficient real-maritime LoRA adaptation model for MaritimeSFNet."""

    @staticmethod
    def _feather_1d(length: int, left: int, right: int, device, dtype):
        w = torch.ones(length, device=device, dtype=dtype)
        if left > 0:
            l_n = min(left, length)
            w[:l_n] = torch.linspace(1e-3, 1.0, l_n, device=device, dtype=dtype)
        if right > 0:
            r_n = min(right, length)
            w[-r_n:] = torch.minimum(w[-r_n:], torch.linspace(1.0, 1e-3, r_n, device=device, dtype=dtype))
        return w

    @staticmethod
    def _forward_mod4(net, x):
        h, w = x.shape[2:]
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        y = net(x).clamp_(0.0, 1.0)
        if pad_h != 0 or pad_w != 0:
            y = y[:, :, :h, :w]
        return y

    def test(self):
        val_opt = self.opt.get('val') or {}
        tile_mp = float(val_opt.get('tile_mp', 2.5))
        tile_size = int(val_opt.get('tile_size', 1280))
        tile_pad = int(val_opt.get('tile_pad', 96))

        use_ema = hasattr(self, 'net_g_ema')
        net = self.net_g_ema if use_ema else self.net_g
        net.eval()

        lq = self.lq
        b, c, h, w = lq.shape
        with torch.no_grad():
            if tile_mp <= 0 or (h * w) <= int(tile_mp * 1_000_000):
                self.output = self._forward_mod4(net, lq)
            else:
                step = max(64, tile_size - 2 * tile_pad)
                acc = torch.zeros((b, c, h, w), device=lq.device, dtype=torch.float32)
                wsum = torch.zeros((1, 1, h, w), device=lq.device, dtype=torch.float32)
                ys = list(range(0, max(1, h - tile_size + 1), step))
                if not ys or ys[-1] + tile_size < h:
                    ys.append(max(0, h - tile_size))
                xs = list(range(0, max(1, w - tile_size + 1), step))
                if not xs or xs[-1] + tile_size < w:
                    xs.append(max(0, w - tile_size))
                for y0 in ys:
                    y1 = min(h, y0 + tile_size)
                    for x0 in xs:
                        x1 = min(w, x0 + tile_size)
                        out_p = self._forward_mod4(net, lq[:, :, y0:y1, x0:x1]).float()
                        wy = self._feather_1d(y1 - y0, tile_pad if y0 > 0 else 0, tile_pad if y1 < h else 0, lq.device, torch.float32)
                        wx = self._feather_1d(x1 - x0, tile_pad if x0 > 0 else 0, tile_pad if x1 < w else 0, lq.device, torch.float32)
                        mask = (wy[:, None] * wx[None, :]).view(1, 1, y1 - y0, x1 - x0)
                        acc[:, :, y0:y1, x0:x1] += out_p * mask
                        wsum[:, :, y0:y1, x0:x1] += mask
                self.output = (acc / wsum.clamp_min_(1e-6)).clamp_(0.0, 1.0).to(lq.dtype)

        if not use_ema:
            self.net_g.train()

    @master_only
    def print_network(self, net):
        bare = self.get_bare_model(net)
        logger = get_root_logger()
        if hasattr(bare, 'lora_param_summary'):
            s = bare.lora_param_summary()
            logger.info(
                f"Network: {bare.__class__.__name__} [mode={s['lora_mode']}, "
                f"lora_layers={s['num_lora_layers']} (full_rank={s.get('full_rank_layers', 0)})], "
                f"total={s['total_params']:,d}, "
                f"trainable={s['trainable_params']:,d} ({s['trainable_pct']:.2f}%), "
                f"by_group={dict(s['by_group'])}")
        else:
            super().print_network(net)

    def init_training_settings(self):
        train_opt = dict(self.opt['train'])
        if not train_opt.get('pixel_opt') and not train_opt.get('perceptual_opt'):
            train_opt['pixel_opt'] = dict(type='L1Loss', loss_weight=0.0, reduction='mean')
            self.opt['train'] = train_opt
        super().init_training_settings()

        def _maybe_loss(key):
            opt_cfg = train_opt.get(key)
            return build_loss(opt_cfg).to(self.device) if opt_cfg else None

        # Wave-3 clean CLIP losses
        self.cri_clip_guide = _maybe_loss('clip_guide_opt')
        self.cri_clip_mse = _maybe_loss('clip_mse_opt')
        self.cri_antigrain = _maybe_loss('antigrain_opt')
        # Wave-1/2 compatible losses
        self.cri_clip = _maybe_loss('clip_prompt_opt')
        self.cri_vgg = _maybe_loss('vgg_struct_opt')
        self.cri_mscn = _maybe_loss('mscn_nss_opt')
        self.cri_guard = _maybe_loss('chroma_guard_opt')
        self.cri_dcp = _maybe_loss('dcp_opt')
        self.cri_disp = _maybe_loss('dispersion_opt')
        self.cri_tv = _maybe_loss('tv_opt')
        # 024 AutoResearch sky-safe physics clarity + hinge-capped differentiable IQA prior
        self.cri_sky_clarity = _maybe_loss('sky_clarity_opt')
        self.cri_iqa = _maybe_loss('iqa_opt')
        self.cri_iqa2 = _maybe_loss('iqa2_opt')

        syn_opt = train_opt.get('syn_replay_opt')
        if syn_opt:
            self.syn_replay_weight = float(syn_opt.get('loss_weight', 0.5))
            self.syn_replay_every = max(1, int(syn_opt.get('every_iter', 4)))
        else:
            self.syn_replay_weight = 0.0
            self.syn_replay_every = 1

        self.grad_clip_norm = float(train_opt.get('grad_clip_norm', 1.0))

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)
        elif hasattr(self, 'gt'):
            delattr(self, 'gt')
        self.clean_ref = data['clean_ref'].to(self.device) if 'clean_ref' in data else None
        self.syn_lq = data['syn_lq'].to(self.device) if 'syn_lq' in data else None
        self.syn_gt = data['syn_gt'].to(self.device) if 'syn_gt' in data else None

    @staticmethod
    @torch.no_grad()
    def _smooth_hf_ratio(y: torch.Tensor, z_base: torch.Tensor) -> torch.Tensor:
        """Measure smooth-region HF energy ratio of y vs frozen z_base (~1.0 = zero added grain)."""
        y_c = y.detach().clamp(0.0, 1.0)
        z_c = z_base.detach().clamp(0.0, 1.0)
        ly = 0.299 * y_c[:, 0:1] + 0.587 * y_c[:, 1:2] + 0.114 * y_c[:, 2:3]
        lz = 0.299 * z_c[:, 0:1] + 0.587 * z_c[:, 1:2] + 0.114 * z_c[:, 2:3]
        hf_y = (ly - F.avg_pool2d(F.pad(ly, (2, 2, 2, 2), mode='reflect'), 5, 1)).abs()
        hf_z = (lz - F.avg_pool2d(F.pad(lz, (2, 2, 2, 2), mode='reflect'), 5, 1)).abs()
        smooth_mask = hf_z < 0.008
        if smooth_mask.any():
            return hf_y[smooth_mask].mean() / (hf_z[smooth_mask].mean() + 1e-6)
        return hf_y.mean() / (hf_z.mean() + 1e-6)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        bare_net = self.get_bare_model(self.net_g)

        # 1. Exact frozen-backbone output z_base = F_0(lq) with zero VRAM duplication
        with bare_net.disable_lora(), torch.no_grad():
            z_base = bare_net(self.lq).clamp(0.0, 1.0)

        # 2. Forward with active LoRA on real hazy batch
        self.output = self.net_g(self.lq)
        # Bug fix: snapshot real-hazy diagnostics BEFORE syn_replay overwrites them!
        real_diag = OrderedDict((k, v) for k, v in bare_net.diagnostics.items() if v is not None)

        l_total = self.output.new_zeros(())
        loss_dict = OrderedDict()

        if self.cri_pix is not None and hasattr(self, 'gt'):
            l_pix = self.cri_pix(self.output, self.gt)
            l_total = l_total + l_pix
            loss_dict['l_pix'] = l_pix

        # Wave-3/4 unified CLIP guidance (Zero-Shot Ortho / QA / Learned 016b/d / CLIP Surgery / RN101)
        if self.cri_clip_guide is not None:
            l_prob, l_h2c, l_art, c_diag = self.cri_clip_guide(self.output, self.lq, z_base)
            if self.cri_clip_guide.prob_weight > 0 or getattr(self.cri_clip_guide, 'qa_weight', 0.0) > 0:
                l_total = l_total + l_prob
                loss_dict['l_clip_prob'] = l_prob
            if self.cri_clip_guide.h2c_weight > 0:
                l_total = l_total + l_h2c
                loss_dict['l_clip_h2c'] = l_h2c
            if self.cri_clip_guide.artifact_weight > 0 and self.cri_clip_guide.num_classes >= 3:
                l_total = l_total + l_art
                loss_dict['l_clip_art'] = l_art
            for dk, dv in c_diag.items():
                loss_dict[dk] = dv

        # Wave-3 CoA/CLIP-LIT RN101 5-stage perceptual MSE content lock
        if self.cri_clip_mse is not None:
            l_cmse = self.cri_clip_mse(self.output, z_base)
            l_total = l_total + l_cmse
            loss_dict['l_clip_mse'] = l_cmse

        # Wave-3 Anti-grain + Chroma + Range guard
        if self.cri_antigrain is not None:
            l_ag_hf, l_ag_ch, l_ag_rng = self.cri_antigrain(self.output, z_base)
            l_total = l_total + l_ag_hf + l_ag_ch + l_ag_rng
            loss_dict['l_ag_hf'] = l_ag_hf
            loss_dict['l_chroma'] = l_ag_ch
            loss_dict['l_range'] = l_ag_rng

        # Legacy Wave-1/2 CLIP haze_prompt
        if self.cri_clip is not None:
            l_prob, l_h2c, l_clean, p_hazy_mean = self.cri_clip(
                self.output, self.lq, self.clean_ref)
            if self.cri_clip.prob_weight > 0:
                l_total = l_total + l_prob
                loss_dict['l_clip_prob'] = l_prob
            if self.cri_clip.h2c_weight > 0:
                l_total = l_total + l_h2c
                loss_dict['l_clip_h2c'] = l_h2c
            if self.cri_clip.clean_align_weight > 0 and self.clean_ref is not None:
                l_total = l_total + l_clean
                loss_dict['l_clip_clean'] = l_clean
            if p_hazy_mean is not None:
                loss_dict['diag_p_hazy'] = p_hazy_mean

        # Legacy VGG structure lock
        if self.cri_vgg is not None:
            l_cnt, l_sty = self.cri_vgg(self.output, z_base, self.clean_ref)
            if self.cri_vgg.content_weight > 0:
                l_total = l_total + l_cnt
                loss_dict['l_vgg_cnt'] = l_cnt
            if self.cri_vgg.clean_style_weight > 0 and self.clean_ref is not None:
                l_total = l_total + l_sty
                loss_dict['l_vgg_style'] = l_sty

        # Legacy MSCN NSS
        if self.cri_mscn is not None and self.clean_ref is not None:
            l_mscn = self.cri_mscn(self.output, self.clean_ref)
            l_total = l_total + l_mscn
            loss_dict['l_mscn'] = l_mscn

        # Legacy guard
        if self.cri_guard is not None:
            l_ch, l_hf, l_rng = self.cri_guard(self.output, z_base)
            if self.cri_guard.chroma_weight > 0:
                l_total = l_total + l_ch
                loss_dict['l_chroma'] = l_ch
            if self.cri_guard.hf_weight > 0:
                l_total = l_total + l_hf
                loss_dict['l_hf'] = l_hf
            if self.cri_guard.range_weight > 0:
                l_total = l_total + l_rng
                loss_dict['l_range'] = l_rng

        # Optional physical priors
        if self.cri_dcp is not None:
            l_dcp = self.cri_dcp(self.output)
            l_total = l_total + l_dcp
            loss_dict['l_dcp'] = l_dcp
        if self.cri_disp is not None:
            l_disp = self.cri_disp(self.output)
            l_total = l_total + l_disp
            loss_dict['l_disp'] = l_disp
        if self.cri_tv is not None:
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
            if (self.cri_sky_clarity.sat_weight > 0 or getattr(self.cri_sky_clarity, 'sky_neutral_weight', 0.0) > 0):
                l_total = l_total + l_ssat
                loss_dict['l_sky_sat'] = l_ssat
            for dk, dv in s_diag.items():
                loss_dict[dk] = dv

        # 024 Hinge-capped differentiable NR-IQA prior
        if self.cri_iqa is not None and (current_iter % self.cri_iqa.every_iter == 0):
            l_iqa, iqa_sc = self.cri_iqa(self.output)
            l_total = l_total + l_iqa
            loss_dict['l_iqa'] = l_iqa
            loss_dict['diag_iqa_score'] = iqa_sc
        if self.cri_iqa2 is not None and (current_iter % self.cri_iqa2.every_iter == 0):
            l_iqa2, iqa2_sc = self.cri_iqa2(self.output)
            l_total = l_total + l_iqa2
            loss_dict['l_iqa2'] = l_iqa2
            loss_dict['diag_iqa2_score'] = iqa2_sc

        # Backward primary real-hazy losses FIRST to free activation graph before syn_replay (halves peak VRAM!)
        l_total.backward()

        # Optional CoA/BiProLoRA-style synthetic OWH paired replay (every N iters, exact gradient accumulation)
        if (self.syn_replay_weight > 0.0 and self.syn_lq is not None and self.syn_gt is not None
                and (current_iter % self.syn_replay_every == 0)):
            syn_out = self.net_g(self.syn_lq)
            l_syn = F.l1_loss(syn_out, self.syn_gt) * self.syn_replay_weight
            l_syn.backward()
            loss_dict['l_syn_replay'] = l_syn.detach()
        if self.grad_clip_norm > 0:
            trainable_params = [p for p in self.net_g.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable_params, self.grad_clip_norm)
        self.optimizer_g.step()

        # Diagnostics (real-hazy snapshot + adaptation magnitude + live grain monitor)
        with torch.no_grad():
            loss_dict['diag_delta_l1'] = (self.output - z_base).abs().mean()
            loss_dict['diag_smooth_hf_ratio'] = self._smooth_hf_ratio(self.output, z_base)
            for dk, dv in real_diag.items():
                loss_dict[dk] = dv

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
