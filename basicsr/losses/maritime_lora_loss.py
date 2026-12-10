"""Losses for 017 MaritimeSFNet-LoRA real-world domain adaptation.

Wave-1/2 legacy losses (kept intact for backward compatibility):
1. CLIPHazePromptLoss (016a ViT-B/32 global CLS)
2. NormalizedVGGStructureLoss
3. MSCNNaturalnessLoss
4. ChromaAndRangeGuardLoss

Wave-3 Anti-Grain CLIP-Guided losses (addressing 017 §4.5 forensic diagnosis):
5. CLIPRN101PerceptualLoss (`L_clip_MSE`): exact CoA (CVPR 2025) / CLIP-LIT (ICCV 2023)
   5-stage frozen CLIP-RN101 visual feature MSE against frozen backbone z_0 (NO instance
   norm — blocks noise explosion, contrast crushing, and ViT blobs while allowing smooth
   haze removal).
6. MaritimeCLIPGuidanceLoss: unified CLIP vision-language supervision supporting:
   - Backbones: `RN101` (CNN inductive bias, zero 32x32 ViT patch grid), `ViT-B/32`,
     `CS-ViT-B/32` (CLIP Surgery V-V dense spatial patch tokens), and `CS-RN101`
   - Prompt sources:
       * `zero_shot`: Weather-Matched Orthogonalized Maritime Prompt Banks
         (`vanilla`, `maritime_ortho_2c`, `maritime_ortho_3c`)
       * `learned`: exported `haze_prompt.pth` (016a 2-class or 016b/c 3-class CoOp-anchored)
   - Terms: BiLaLoRA H2C directional alignment + calibrated natural-clean probability
     + explicit 3rd-class artifact repulsion (`P(artifact)` penalty).
7. AntiGrainGuardLoss: strictly prevents smooth-region high-frequency noise increase
   relative to frozen backbone z_0 (`relu(|hf_y| - |hf_z|)` + L2/L1 smooth residual HF),
   paired with directional chromaticity hinge and dynamic-range guard.
"""
from os import path as osp

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.archs.haze_prompt_arch import HazePromptLearner
from basicsr.archs.vgg_arch import VGGFeatureExtractor
from basicsr.utils.clip_surgery_util import (
    clip_feature_surgery,
    encode_rn101_stages_and_surgery,
    encode_vit_surgery,
    encode_zero_shot_bank,
    encode_zero_shot_qa_pairs,
)
from basicsr.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class CLIPHazePromptLoss(nn.Module):
    """Frozen CLIP ViT-B/32 + learned haze_prompt.pth (Wave-1/2 compatible)."""

    def __init__(self,
                 prompt_path: str,
                 clip_model: str = 'ViT-B/32',
                 clip_download_root: str = 'experiments/pretrained_models/clip',
                 context_length: int = 16,
                 temperature: float = 100.0,
                 prob_weight: float = 1.0,
                 h2c_weight: float = 0.5,
                 clean_align_weight: float = 0.0,
                 num_random_crops: int = 1,
                 crop_scale_min: float = 0.65):
        super().__init__()
        self.prob_weight = float(prob_weight)
        self.h2c_weight = float(h2c_weight)
        self.clean_align_weight = float(clean_align_weight)
        self.num_random_crops = int(num_random_crops)
        self.crop_scale_min = float(crop_scale_min)

        self.learner = HazePromptLearner(
            clip_model=clip_model,
            clip_download_root=clip_download_root,
            context_length=context_length,
            prompt_init=prompt_path,
            temperature=temperature,
            precision='fp32')
        self.learner.requires_grad_(False)
        self.learner.eval()

        with torch.no_grad():
            text_feats = self.learner.encode_text(normalize=True)
        self.register_buffer('text_feats', text_feats)
        delta_t = F.normalize(text_feats[1:2] - text_feats[0:1], dim=-1)
        self.register_buffer('delta_text', delta_t)

        self.register_buffer(
            'clip_mean', torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer(
            'clip_std', torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.learner.eval()
        return self

    def _preprocess_clip(self, x: torch.Tensor) -> torch.Tensor:
        x_224 = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False, antialias=True)
        return (x_224 - self.clip_mean) / self.clip_std

    def _encode_img(self, x: torch.Tensor, requires_grad: bool) -> torch.Tensor:
        x_in = self._preprocess_clip(x)
        return self.learner.encode_image(x_in, normalize=True, requires_grad=requires_grad)

    def _random_subcrop(self, y: torch.Tensor, x: torch.Tensor):
        _, _, h, w = y.shape
        frac = float(torch.empty(1).uniform_(self.crop_scale_min, 0.95).item())
        ch = max(64, int(round(h * frac)))
        cw = max(64, int(round(w * frac)))
        top = int(torch.randint(0, max(1, h - ch + 1), (1,)).item())
        left = int(torch.randint(0, max(1, w - cw + 1), (1,)).item())
        return y[:, :, top:top + ch, left:left + cw], x[:, :, top:top + ch, left:left + cw]

    def forward(self, y: torch.Tensor, x_hazy: torch.Tensor, clean_ref: torch.Tensor = None):
        views_y = [y]
        views_x = [x_hazy]
        for _ in range(self.num_random_crops):
            yc, xc = self._random_subcrop(y, x_hazy)
            views_y.append(yc)
            views_x.append(xc)

        l_prob_sum = y.new_zeros(())
        l_h2c_sum = y.new_zeros(())
        p_hazy_full = None
        feat_y_full = None

        for idx, (vy, vx) in enumerate(zip(views_y, views_x)):
            fy = self._encode_img(vy, requires_grad=True)
            if idx == 0:
                feat_y_full = fy
            logits = self.learner.temperature * (fy @ self.text_feats.t())
            p_hazy = logits.softmax(dim=-1)[:, 0]
            if idx == 0:
                p_hazy_full = p_hazy.detach().mean()
            l_prob_sum = l_prob_sum + p_hazy.mean()

            if self.h2c_weight > 0.0:
                with torch.no_grad():
                    fx = self._encode_img(vx, requires_grad=False)
                delta_v = fy - fx
                delta_v_norm = delta_v / (delta_v.norm(dim=-1, keepdim=True) + 1e-6)
                cos_h2c = (delta_v_norm * self.delta_text).sum(dim=-1)
                l_h2c_sum = l_h2c_sum + (1.0 - cos_h2c).mean()

        n_views = float(len(views_y))
        l_prob = (l_prob_sum / n_views) * self.prob_weight
        l_h2c = (l_h2c_sum / n_views) * self.h2c_weight

        l_clean = y.new_zeros(())
        if self.clean_align_weight > 0.0 and clean_ref is not None:
            with torch.no_grad():
                fc = self._encode_img(clean_ref, requires_grad=False)
                fc_proto = F.normalize(fc.mean(dim=0, keepdim=True), dim=-1)
            l_clean = (1.0 - (feat_y_full * fc_proto).sum(dim=-1)).mean() * self.clean_align_weight

        return l_prob, l_h2c, l_clean, p_hazy_full


@LOSS_REGISTRY.register()
class CLIPRN101PerceptualLoss(nn.Module):
    """CoA (CVPR 2025) / CLIP-LIT (ICCV 2023) 5-stage frozen CLIP-RN101 perceptual MSE lock.

    Compares intermediate conv features [stem, layer1, layer2, layer3, layer4] of
    y against frozen backbone reference z_base WITHOUT instance normalization,
    locking structural layout and smooth-region cleanliness against adversarial drift.
    """

    def __init__(self,
                 loss_weight: float = 1.0,
                 clip_download_root: str = 'experiments/pretrained_models/clip',
                 stage_weights=(1.0, 1.0, 0.8, 0.5, 0.3),
                 inst_norm: bool = False,
                 loss_type: str = 'mse'):
        super().__init__()
        import clip

        self.loss_weight = float(loss_weight)
        self.stage_weights = tuple(float(w) for w in stage_weights)
        self.inst_norm = bool(inst_norm)
        self.loss_type = str(loss_type)
        self.clip_rn, _ = clip.load(
            'RN101', device=torch.device('cpu'), jit=False,
            download_root=osp.expanduser(clip_download_root))
        self.clip_rn.float()
        self.clip_rn.requires_grad_(False)
        self.clip_rn.eval()

        self.register_buffer(
            'clip_mean', torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer(
            'clip_std', torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.clip_rn.eval()
        return self

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        x_224 = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False, antialias=True)
        return (x_224 - self.clip_mean) / self.clip_std

    @staticmethod
    def _inorm(f: torch.Tensor) -> torch.Tensor:
        mu = f.mean(dim=(2, 3), keepdim=True)
        std = torch.sqrt(f.var(dim=(2, 3), keepdim=True, unbiased=False) + 1e-5)
        return (f - mu) / std

    def forward(self, y: torch.Tensor, z_base: torch.Tensor) -> torch.Tensor:
        if self.loss_weight <= 0.0:
            return y.new_zeros(())
        _, _, fy_stages = encode_rn101_stages_and_surgery(self.clip_rn, self._prep(y), normalize=False)
        with torch.no_grad():
            _, _, fz_stages = encode_rn101_stages_and_surgery(self.clip_rn, self._prep(z_base.detach()), normalize=False)
        loss = y.new_zeros(())
        for w, fy, fz in zip(self.stage_weights, fy_stages, fz_stages):
            if w > 0.0:
                if self.loss_type == 'cosine':
                    # Per-spatial-location channel-vector cosine distance: strictly bounded in [0, 2],
                    # zero flat-sky variance blowup, scale/contrast invariant, locks semantic layout!
                    cos_s = F.cosine_similarity(fy, fz, dim=1, eps=1e-4)
                    loss = loss + w * (1.0 - cos_s).mean()
                elif self.inst_norm:
                    loss = loss + w * F.mse_loss(self._inorm(fy), self._inorm(fz))
                else:
                    loss = loss + w * F.mse_loss(fy, fz)
        return loss * self.loss_weight


@LOSS_REGISTRY.register()
class MaritimeCLIPGuidanceLoss(nn.Module):
    """Wave-3 unified CLIP vision-language guidance (Zero-Shot Ortho / Learned 016b / CLIP Surgery / RN101).

    Supports:
    - `clip_model`: `'RN101'`, `'CS-RN101'`, `'ViT-B/32'`, `'CS-ViT-B/32'`
      (`CS-*` activates CLIP Surgery V-V dense spatial patch tokens `[:, 1:, :]`
      with redundant feature subtraction!)
    - `prompt_source`:
      * `'zero_shot'`: uses `ZERO_SHOT_MARITIME_BANKS[bank_name]` (e.g. `maritime_ortho_3c`)
      * `'learned'`: loads exported `haze_prompt.pth` (2- or 3-class, auto-detects `prompt_tokens`)
    - Loss terms:
      * `h2c_weight`: BiLaLoRA directional cosine alignment `1 - cos(norm(f(y) - f(ref)), delta_text)`
        where `ref` is `x_hazy` (default) or `z_base` (`h2c_anchor='z_base'`)
      * `prob_weight`: `1 - P(clean)` (or spatial mean over surgery patch tokens for `CS-*`),
        with calibrated `temperature` (default 25.0 instead of harsh 100.0 for smooth gradients)
      * `artifact_weight`: explicit penalty on `P(artifact)` when 3rd class is available
    """

    def __init__(self,
                 clip_model: str = 'RN101',
                 prompt_source: str = 'zero_shot',
                 bank_name: str = 'maritime_ortho_3c',
                 prompt_path: str = None,
                 clip_download_root: str = 'experiments/pretrained_models/clip',
                 context_length: int = 16,
                 temperature: float = 25.0,
                 h2c_weight: float = 0.5,
                 prob_weight: float = 0.3,
                 artifact_weight: float = 0.3,
                 h2c_anchor: str = 'x_hazy',
                 surgery_layers: int = 6,
                 loss_mode: str = 'linear',
                 direct_h2c: bool = False,
                 num_local_crops: int = 0,
                 local_crop_size: int = 224,
                 qa_pairs=None,
                 qa_weight: float = 0.0,
                 binary_hc_ce: bool = False):
        super().__init__()
        import clip

        self.clip_spec = str(clip_model)
        self.use_surgery = self.clip_spec.startswith('CS-')
        base_clip_name = self.clip_spec[3:] if self.use_surgery else self.clip_spec
        self.is_resnet = base_clip_name.startswith('RN')
        self.prompt_source = str(prompt_source)
        self.temperature = float(temperature)
        self.h2c_weight = float(h2c_weight)
        self.prob_weight = float(prob_weight)
        self.artifact_weight = float(artifact_weight)
        self.h2c_anchor = str(h2c_anchor)
        self.surgery_layers = int(surgery_layers)
        self.loss_mode = str(loss_mode)
        self.direct_h2c = bool(direct_h2c)
        self.num_local_crops = int(num_local_crops)
        self.local_crop_size = int(local_crop_size)
        self.qa_weight = float(qa_weight)
        self.binary_hc_ce = bool(binary_hc_ce)

        if self.prompt_source == 'learned':
            if not prompt_path:
                raise ValueError('prompt_path is required when prompt_source="learned".')
            learner = HazePromptLearner(
                clip_model=base_clip_name,
                clip_download_root=clip_download_root,
                context_length=context_length,
                prompt_init=prompt_path,
                temperature=temperature,
                precision='fp32')
            learner.requires_grad_(False)
            learner.eval()
            self.clip_model = learner.clip
            with torch.no_grad():
                text_feats = learner.encode_text(normalize=True)
            delta_t = F.normalize(text_feats[1:2] - text_feats[0:1], dim=-1)
        elif self.prompt_source == 'zero_shot':
            self.clip_model, _ = clip.load(
                base_clip_name, device=torch.device('cpu'), jit=False,
                download_root=osp.expanduser(clip_download_root))
            self.clip_model.float()
            self.clip_model.requires_grad_(False)
            self.clip_model.eval()
            bank_out = encode_zero_shot_bank(self.clip_model, bank_name, device=torch.device('cpu'))
            text_feats = bank_out['class_feats']
            delta_t = bank_out['delta_text']
        else:
            raise ValueError(f'Unknown prompt_source: {self.prompt_source!r}')

        self.num_classes = int(text_feats.shape[0])
        self.register_buffer('text_feats', text_feats)
        self.register_buffer('delta_text', delta_t)
        if qa_pairs and self.qa_weight > 0.0:
            qa_t = encode_zero_shot_qa_pairs(self.clip_model, list(qa_pairs), device=torch.device('cpu'))
            self.register_buffer('qa_text_pairs', qa_t)  # [K, 2, D]
        else:
            self.qa_text_pairs = None
        self.register_buffer(
            'clip_mean', torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer(
            'clip_std', torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.clip_model.eval()
        return self

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        x_224 = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False, antialias=True)
        return (x_224 - self.clip_mean) / self.clip_std

    def _encode_visual(self, x: torch.Tensor, requires_grad: bool):
        x_in = self._prep(x)
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        with ctx:
            if self.is_resnet:
                g_feat, tokens, _ = encode_rn101_stages_and_surgery(self.clip_model, x_in, normalize=True)
                return g_feat, tokens
            if self.use_surgery:
                tokens = encode_vit_surgery(self.clip_model, x_in, num_surgery_layers=self.surgery_layers, normalize=True)
                return tokens[:, 0, :], tokens
            g_feat = F.normalize(self.clip_model.encode_image(x_in).float(), dim=-1)
            return g_feat, None

    def _view_losses(self, y_v: torch.Tensor, ref_v: torch.Tensor):
        fy_global, fy_tokens = self._encode_visual(y_v, requires_grad=True)

        if self.use_surgery and fy_tokens is not None:
            sim_spatial = clip_feature_surgery(fy_tokens, self.text_feats)[:, 1:, :]
            logits_spatial = self.temperature * sim_spatial  # [B, N, C]
            probs = logits_spatial.softmax(dim=-1).mean(dim=1)  # [B, C]
            hc_logits = logits_spatial[:, :, :2] if self.binary_hc_ce else logits_spatial
            log_p_clean = F.log_softmax(hc_logits, dim=-1)[:, :, 1].mean(dim=1)
        else:
            logits = self.temperature * (fy_global @ self.text_feats.t())
            probs = logits.softmax(dim=-1)  # [B, C]
            hc_logits = logits[:, :2] if self.binary_hc_ce else logits
            log_p_clean = F.log_softmax(hc_logits, dim=-1)[:, 1]

        p_hazy = probs[:, 0].mean()
        p_clean = probs[:, 1].mean()
        p_art = probs[:, 2].mean() if self.num_classes >= 3 else y_v.new_zeros(())

        if self.prob_weight > 0.0:
            if self.loss_mode == 'ce':
                l_prob = (-log_p_clean.mean()) * self.prob_weight
            else:
                l_prob = (1.0 - p_clean) * self.prob_weight
        else:
            l_prob = y_v.new_zeros(())

        # Optional multi-attribute CLIP-IQA style zero-shot antonym pairs
        qa_score = None
        if self.qa_text_pairs is not None and self.qa_weight > 0.0:
            # fy_global: [B, D], qa_text_pairs: [K, 2, D] -> [B, K, 2]
            qa_logits = self.temperature * torch.einsum('bd,kcd->bkc', fy_global, self.qa_text_pairs)
            qa_probs = qa_logits.softmax(dim=-1)[:, :, 1]  # [B, K]
            qa_score = qa_probs.mean()
            if self.loss_mode == 'ce':
                l_qa = (-F.log_softmax(qa_logits, dim=-1)[:, :, 1].mean()) * self.qa_weight
            else:
                l_qa = (1.0 - qa_score) * self.qa_weight
            l_prob = l_prob + l_qa

        l_art = p_art * self.artifact_weight if (self.artifact_weight > 0.0 and self.num_classes >= 3) else y_v.new_zeros(())

        l_h2c = y_v.new_zeros(())
        if self.h2c_weight > 0.0:
            if self.direct_h2c:
                # Direct projection along weather-orthogonal haze->clean vector (zero dilution from z_base)
                cos_h2c = (fy_global * self.delta_text).sum(dim=-1)
                l_h2c = (1.0 - cos_h2c).mean() * self.h2c_weight
            else:
                fx_global, _ = self._encode_visual(ref_v, requires_grad=False)
                delta_v = fy_global - fx_global
                delta_v_norm = delta_v / (delta_v.norm(dim=-1, keepdim=True) + 1e-6)
                cos_h2c = (delta_v_norm * self.delta_text).sum(dim=-1)
                l_h2c = (1.0 - cos_h2c).mean() * self.h2c_weight

        return l_prob, l_h2c, l_art, p_hazy, p_clean, p_art, qa_score

    def forward(self, y: torch.Tensor, x_hazy: torch.Tensor, z_base: torch.Tensor = None):
        ref_img = z_base.detach() if (self.h2c_anchor == 'z_base' and z_base is not None) else x_hazy
        l_prob, l_h2c, l_art, p_hazy, p_clean, p_art, qa_score = self._view_losses(y, ref_img)

        # Optional HazeCLIP-inspired local maritime crops (focus on lower-80% horizon/sea band + fine detail)
        if self.num_local_crops > 0:
            _, _, hh, ww = y.shape
            cs = min(self.local_crop_size, hh, ww)
            if cs >= 112 and (hh > cs or ww > cs):
                n_views = 1 + self.num_local_crops
                y_min = int(0.18 * (hh - cs)) if hh > cs + 32 else 0
                for _ in range(self.num_local_crops):
                    top = int(torch.randint(y_min, max(y_min + 1, hh - cs + 1), (1,)).item())
                    left = int(torch.randint(0, max(1, ww - cs + 1), (1,)).item())
                    yc = y[:, :, top:top + cs, left:left + cs]
                    rc = ref_img[:, :, top:top + cs, left:left + cs]
                    lp_c, lh_c, la_c, ph_c, pc_c, pa_c, qs_c = self._view_losses(yc, rc)
                    l_prob = l_prob + lp_c
                    l_h2c = l_h2c + lh_c
                    l_art = l_art + la_c
                    p_hazy = p_hazy + ph_c
                    p_clean = p_clean + pc_c
                    p_art = p_art + pa_c
                    if qa_score is not None and qs_c is not None:
                        qa_score = qa_score + qs_c
                inv_n = 1.0 / float(n_views)
                l_prob, l_h2c, l_art = l_prob * inv_n, l_h2c * inv_n, l_art * inv_n
                p_hazy, p_clean, p_art = p_hazy * inv_n, p_clean * inv_n, p_art * inv_n
                if qa_score is not None:
                    qa_score = qa_score * inv_n

        diag = {
            'diag_p_hazy': p_hazy.detach(),
            'diag_p_clean': p_clean.detach(),
        }
        if self.num_classes >= 3:
            diag['diag_p_art'] = p_art.detach()
        if qa_score is not None:
            diag['diag_qa_score'] = qa_score.detach()

        return l_prob, l_h2c, l_art, diag


@LOSS_REGISTRY.register()
class AntiGrainGuardLoss(nn.Module):
    """Wave-3 anti-grain guard explicitly forbidding smooth-region HF noise inflation.

    Combines:
    1. Smooth-region HF increase hinge: penalizes `smooth_w * relu(|hf_y| - |hf_z|)`
       so the adapter can NEVER add sandpaper noise to flat sky/water while staying
       free to sharpen real edges (`edge_z > 0.02`).
    2. Smooth-region residual HF penalty: `smooth_w * |hf(y - z)|`
    3. Directional RGB chromaticity hinge (blocks blue/cyan/green sky cast)
    4. Dark-clipping & out-of-[0,1] range guard
    """

    def __init__(self,
                 hf_inc_weight: float = 15.0,
                 res_hf_weight: float = 5.0,
                 chroma_weight: float = 3.0,
                 chroma_margin: float = 0.008,
                 range_weight: float = 3.0,
                 smooth_edge_tau: float = 0.02,
                 smooth_only_hf: bool = False,
                 neutral_shift_weight: float = 0.0):
        super().__init__()
        self.hf_inc_weight = float(hf_inc_weight)
        self.res_hf_weight = float(res_hf_weight)
        self.chroma_weight = float(chroma_weight)
        self.chroma_margin = float(chroma_margin)
        self.range_weight = float(range_weight)
        self.smooth_edge_tau = float(smooth_edge_tau)
        self.smooth_only_hf = bool(smooth_only_hf)
        self.neutral_shift_weight = float(neutral_shift_weight)

    @staticmethod
    def _high_pass(x: torch.Tensor) -> torch.Tensor:
        low = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode='reflect'), kernel_size=5, stride=1)
        return x - low

    def forward(self, y: torch.Tensor, z_base: torch.Tensor):
        z = z_base.detach()
        hf_y = self._high_pass(y)
        hf_z = self._high_pass(z)
        edge_z = hf_z.abs().mean(dim=1, keepdim=True)
        if self.smooth_only_hf:
            # Strictly guard flat sky/water while allowing real edges (ships/waves/coast) to sharpen
            smooth_w = 10.0 * torch.exp(-edge_z / self.smooth_edge_tau)
        else:
            smooth_w = 1.0 + 9.0 * torch.exp(-edge_z / self.smooth_edge_tau)

        l_hf_inc = (smooth_w * F.relu(hf_y.abs() - hf_z.abs())).mean() * self.hf_inc_weight \
            if self.hf_inc_weight > 0.0 else y.new_zeros(())
        l_res_hf = (smooth_w * (hf_y - hf_z).abs()).mean() * self.res_hf_weight \
            if self.res_hf_weight > 0.0 else y.new_zeros(())

        l_chroma = y.new_zeros(())
        if self.chroma_weight > 0.0:
            yn = y / torch.sqrt((y * y).sum(dim=1, keepdim=True) + 1e-4)
            zn = z / torch.sqrt((z * z).sum(dim=1, keepdim=True) + 1e-4)
            cos_dist = 1.0 - (yn * zn).sum(dim=1)
            l_chroma = F.relu(cos_dist - self.chroma_margin).mean() * self.chroma_weight
        if self.neutral_shift_weight > 0.0:
            # Penalize unbalanced RGB color-cast shift while allowing achromatic haze-veil lift (dR ~= dG ~= dB)
            d_mean = (y - z).mean(dim=(2, 3))  # [B, 3]
            d_achrom = d_mean.mean(dim=1, keepdim=True)
            l_chroma = l_chroma + (d_mean - d_achrom).abs().mean() * self.neutral_shift_weight

        l_range = y.new_zeros(())
        if self.range_weight > 0.0:
            l_oob = (F.relu(-y) + F.relu(y - 1.0)).mean()
            dark_y = F.relu(0.03 - y).mean()
            dark_z = F.relu(0.03 - z).mean()
            l_range = (l_oob + 2.0 * F.relu(dark_y - dark_z - 0.001)) * self.range_weight

        return l_hf_inc + l_res_hf, l_chroma, l_range


@LOSS_REGISTRY.register()
class NormalizedVGGStructureLoss(nn.Module):
    """Channel-normalized VGG content lock to z_0 + optional unpaired clean-domain moment alignment."""

    def __init__(self,
                 content_weight: float = 1.0,
                 clean_style_weight: float = 0.0,
                 content_layers=('relu2_2', 'relu3_3', 'relu4_3'),
                 style_layers=('relu1_2', 'relu2_2', 'relu3_3')):
        super().__init__()
        self.content_weight = float(content_weight)
        self.clean_style_weight = float(clean_style_weight)
        self.content_layers = tuple(content_layers)
        self.style_layers = tuple(style_layers)
        all_layers = sorted(set(self.content_layers) | set(self.style_layers))
        self.vgg = VGGFeatureExtractor(
            layer_name_list=all_layers, vgg_type='vgg19', use_input_norm=True)
        for p in self.vgg.parameters():
            p.requires_grad_(False)
        self.vgg.eval()

    def train(self, mode=True):
        super().train(mode)
        self.vgg.eval()
        return self

    @staticmethod
    def _inst_norm(f: torch.Tensor) -> torch.Tensor:
        mu = f.mean(dim=(2, 3), keepdim=True)
        std = torch.sqrt(f.var(dim=(2, 3), keepdim=True, unbiased=False) + 1e-5)
        return (f - mu) / std

    def forward(self, y: torch.Tensor, z_base: torch.Tensor, clean_ref: torch.Tensor = None):
        fy = self.vgg(y)
        with torch.no_grad():
            fz = self.vgg(z_base.detach())

        l_content = y.new_zeros(())
        if self.content_weight > 0.0:
            for lname in self.content_layers:
                l_content = l_content + F.l1_loss(self._inst_norm(fy[lname]), self._inst_norm(fz[lname]))
            l_content = (l_content / len(self.content_layers)) * self.content_weight

        l_style = y.new_zeros(())
        if self.clean_style_weight > 0.0 and clean_ref is not None:
            with torch.no_grad():
                fc = self.vgg(clean_ref.detach())
            for lname in self.style_layers:
                y_mu = fy[lname].mean(dim=(0, 2, 3))
                c_mu = fc[lname].mean(dim=(0, 2, 3))
                y_std = torch.sqrt(fy[lname].var(dim=(2, 3), unbiased=False) + 1e-5).mean(dim=0)
                c_std = torch.sqrt(fc[lname].var(dim=(2, 3), unbiased=False) + 1e-5).mean(dim=0)
                l_style = l_style + F.l1_loss(y_mu, c_mu) + F.l1_loss(y_std, c_std)
            l_style = (l_style / len(self.style_layers)) * self.clean_style_weight

        return l_content, l_style


@LOSS_REGISTRY.register()
class MSCNNaturalnessLoss(nn.Module):
    """Legacy Wave-1/2 MSCN NSS loss (kept for backward compatibility; see 017 §4.5)."""

    def __init__(self, loss_weight: float = 0.2, kernel_size: int = 7, sigma: float = 7.0 / 6.0):
        super().__init__()
        self.loss_weight = float(loss_weight)
        self.pad = kernel_size // 2
        coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
        g1 = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g1 = g1 / g1.sum()
        g2 = (g1[:, None] * g1[None, :]).view(1, 1, kernel_size, kernel_size)
        self.register_buffer('gauss_kernel', g2)

    @staticmethod
    def _to_luma(x: torch.Tensor) -> torch.Tensor:
        return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    def _mscn_stats(self, luma: torch.Tensor) -> torch.Tensor:
        mu = F.conv2d(F.pad(luma, (self.pad,) * 4, mode='reflect'), self.gauss_kernel)
        mu_sq = F.conv2d(F.pad(luma * luma, (self.pad,) * 4, mode='reflect'), self.gauss_kernel)
        sigma = torch.sqrt(F.relu(mu_sq - mu * mu) + 1e-6)
        mscn = (luma - mu) / (sigma + (1.0 / 255.0))
        mscn_c = torch.clamp(mscn, -5.0, 5.0)
        m_var = (mscn_c * mscn_c).mean()
        m_kurt = (mscn_c ** 4).mean() / (m_var * m_var + 1e-4)
        p_h = (mscn_c[:, :, :, :-1] * mscn_c[:, :, :, 1:]).mean()
        p_v = (mscn_c[:, :, :-1, :] * mscn_c[:, :, 1:, :]).mean()
        log_sig = torch.log(sigma + 1e-3).mean()
        sig_std = sigma.std()
        return torch.stack((log_sig, sig_std * 4.0, m_var, m_kurt * 0.25, p_h * 2.0, p_v * 2.0))

    def forward(self, y: torch.Tensor, clean_ref: torch.Tensor) -> torch.Tensor:
        if self.loss_weight <= 0.0 or clean_ref is None:
            return y.new_zeros(())
        ly = self._to_luma(y)
        with torch.no_grad():
            lc = self._to_luma(clean_ref.detach())
        s1_y = self._mscn_stats(ly)
        s2_y = self._mscn_stats(F.avg_pool2d(ly, 2))
        with torch.no_grad():
            s1_c = self._mscn_stats(lc)
            s2_c = self._mscn_stats(F.avg_pool2d(lc, 2))
        loss = 0.5 * (F.l1_loss(s1_y, s1_c) + F.l1_loss(s2_y, s2_c))
        return loss * self.loss_weight


@LOSS_REGISTRY.register()
class ChromaAndRangeGuardLoss(nn.Module):
    """Directional chroma preservation + smooth-region HF noise guard + dynamic-range guard."""

    def __init__(self,
                 chroma_weight: float = 0.5,
                 chroma_margin: float = 0.015,
                 hf_weight: float = 0.5,
                 range_weight: float = 1.0):
        super().__init__()
        self.chroma_weight = float(chroma_weight)
        self.chroma_margin = float(chroma_margin)
        self.hf_weight = float(hf_weight)
        self.range_weight = float(range_weight)

    @staticmethod
    def _high_pass(x: torch.Tensor) -> torch.Tensor:
        low = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode='reflect'), kernel_size=5, stride=1)
        return x - low

    def forward(self, y: torch.Tensor, z_base: torch.Tensor):
        z = z_base.detach()

        l_chroma = y.new_zeros(())
        if self.chroma_weight > 0.0:
            yn = y / (torch.sqrt((y * y).sum(dim=1, keepdim=True) + 1e-4))
            zn = z / (torch.sqrt((z * z).sum(dim=1, keepdim=True) + 1e-4))
            cos_dist = 1.0 - (yn * zn).sum(dim=1)
            l_chroma = F.relu(cos_dist - self.chroma_margin).mean() * self.chroma_weight

        l_hf = y.new_zeros(())
        if self.hf_weight > 0.0:
            hf_y = self._high_pass(y)
            hf_z = self._high_pass(z)
            edge_z = hf_z.abs().mean(dim=1, keepdim=True)
            smooth_w = 1.0 + 1.5 * torch.exp(-edge_z / 0.04)
            l_hf = (smooth_w * (hf_y - hf_z).abs()).mean() * self.hf_weight

        l_range = y.new_zeros(())
        if self.range_weight > 0.0:
            l_oob = (F.relu(-y) + F.relu(y - 1.0)).mean()
            dark_y = F.relu(0.03 - y).mean()
            dark_z = F.relu(0.03 - z).mean()
            l_range = (l_oob + F.relu(dark_y - dark_z - 0.002)) * self.range_weight

        return l_chroma, l_hf, l_range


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

        vy = torch.cat([self._prep(v) for v in views_y], dim=0)
        vz = torch.cat([self._prep(v) for v in views_z], dim=0)

        with torch.cuda.amp.autocast(enabled=self.use_amp and vy.is_cuda, dtype=torch.float16):
            img_y, deg_y = self.daclip.encode_image(vy, control=True)
        img_y = F.normalize(img_y.float(), dim=-1)
        deg_y = F.normalize(deg_y.float(), dim=-1)
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.use_amp and vz.is_cuda, dtype=torch.float16):
                img_z, deg_z = self.daclip.encode_image(vz, control=True)
            img_z = F.normalize(img_z.float(), dim=-1)
            deg_z = F.normalize(deg_z.float(), dim=-1)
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
                 shadow_thr: float = 0.12,
                 sky_neutral_weight: float = 0.0):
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
        self.sky_neutral_weight = float(sky_neutral_weight)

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

        if self.sky_neutral_weight > 0.0:
            # Strictly forbid blue/cyan/warm cast AND sky darkening on detached smooth upper sky!
            sky_sum = p_sky.sum() + 1e-4
            dy_sky = (yc - zb) * p_sky
            dy_sky_mean = dy_sky.sum(dim=(2, 3), keepdim=True) / (p_sky.sum(dim=(2, 3), keepdim=True) + 1e-4)  # [B,3,1,1]
            dy_sky_achrom = dy_sky_mean.mean(dim=1, keepdim=True)
            l_sky_tint = (dy_sky_mean - dy_sky_achrom).abs().mean()
            # Also gently penalize darkening bright smooth sky below z_base (no stormy sky!)
            l_sky_dark = (p_sky * F.relu(luma_z - luma_y - 0.02)).sum() / sky_sum
            l_sat = l_sat + (l_sky_tint + 0.5 * l_sky_dark) * self.sky_neutral_weight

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
