"""Losses for 017 MaritimeSFNet-LoRA real-world domain adaptation.

Modular, hypothesis-driven losses combining 2024-2026 top-venue ideas:
1. CLIPHazePromptLoss (CoA CVPR 2025 + BiLaLoRA CVPR 2026 H2C + optional
   real-clean CLIP alignment): uses frozen OpenAI CLIP ViT-B/32 and exported
   `haze_prompt.pth` (`016a`) with differentiable multi-view preprocessing.
2. NormalizedVGGStructureLoss (CLIP-LIT + UCL-Dehaze): locks geometric content
   to frozen backbone output z_0 via channel-normalized VGG features (allowing
   haze removal & contrast boost without geometric drift), plus optional
   batch-level feature-moment alignment toward unpaired real clear maritime photos.
3. MSCNNaturalnessLoss (differentiable Natural Scene Statistics alignment):
   matches multi-scale (1x & 1/2x) local contrast and MSCN distribution moments
   toward unpaired real clear maritime images (`OWH/Unpaired/train/clean`),
   directly bridging the synthetic->real NIQE/BRISQUE naturalness gap.
4. ChromaAndRangeGuardLoss (005_sim2real lesson): hinge chromaticity direction
   constraint + smooth-region high-frequency noise suppression + range guard.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.archs.haze_prompt_arch import HazePromptLearner
from basicsr.archs.vgg_arch import VGGFeatureExtractor
from basicsr.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class CLIPHazePromptLoss(nn.Module):
    """Frozen CLIP ViT-B/32 + learned haze_prompt.pth (prob + BiLaLoRA H2C + clean align)."""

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

        # Precompute fixed normalized text embeddings [2, D] (0=hazy, 1=clean)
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
                # Align batch-averaged channel mean and spatial contrast std toward real clean photos
                y_mu = fy[lname].mean(dim=(0, 2, 3))
                c_mu = fc[lname].mean(dim=(0, 2, 3))
                y_std = torch.sqrt(fy[lname].var(dim=(2, 3), unbiased=False) + 1e-5).mean(dim=0)
                c_std = torch.sqrt(fc[lname].var(dim=(2, 3), unbiased=False) + 1e-5).mean(dim=0)
                l_style = l_style + F.l1_loss(y_mu, c_mu) + F.l1_loss(y_std, c_std)
            l_style = (l_style / len(self.style_layers)) * self.clean_style_weight

        return l_content, l_style


@LOSS_REGISTRY.register()
class MSCNNaturalnessLoss(nn.Module):
    """Differentiable multi-scale MSCN Natural Scene Statistics alignment toward real clean images.

    Computes the exact 7x7 Gaussian (sigma=7/6) MSCN decomposition underlying NIQE/BRISQUE
    at 1x and 1/2x scales, and aligns batch-level local contrast, MSCN variance, excess
    kurtosis, and adjacent-pixel product moments toward unpaired real clean maritime photos.
    """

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
        # Clamp extreme outliers for numerical stability of 4th moment
        mscn_c = torch.clamp(mscn, -5.0, 5.0)
        m_var = (mscn_c * mscn_c).mean()
        m_kurt = (mscn_c ** 4).mean() / (m_var * m_var + 1e-4)
        # Adjacent pair products (H, V) capture sharpness vs haze blur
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

        # Scale 1 (1x) + Scale 2 (1/2x), matching NIQE/BRISQUE two-scale NSS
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

        # 1. Hinge RGB chromaticity direction guard (allows airlight removal, blocks hue flip)
        l_chroma = y.new_zeros(())
        if self.chroma_weight > 0.0:
            yn = y / (torch.sqrt((y * y).sum(dim=1, keepdim=True) + 1e-4))
            zn = z / (torch.sqrt((z * z).sum(dim=1, keepdim=True) + 1e-4))
            cos_dist = 1.0 - (yn * zn).sum(dim=1)
            l_chroma = F.relu(cos_dist - self.chroma_margin).mean() * self.chroma_weight

        # 2. Smooth-region-weighted HF consistency (stops CLIP adversarial noise in sky/water)
        l_hf = y.new_zeros(())
        if self.hf_weight > 0.0:
            hf_y = self._high_pass(y)
            hf_z = self._high_pass(z)
            # Weight smooth regions slightly higher so sky/sea stay clean for NIQE/BRISQUE
            edge_z = hf_z.abs().mean(dim=1, keepdim=True)
            smooth_w = 1.0 + 1.5 * torch.exp(-edge_z / 0.04)
            l_hf = (smooth_w * (hf_y - hf_z).abs()).mean() * self.hf_weight

        # 3. Dynamic-range guard (prevents out-of-[0,1] overshoot & dark-crushing cheat)
        l_range = y.new_zeros(())
        if self.range_weight > 0.0:
            l_oob = (F.relu(-y) + F.relu(y - 1.0)).mean()
            # Prevent excessive dark clipping compared to z_base
            dark_y = F.relu(0.03 - y).mean()
            dark_z = F.relu(0.03 - z).mean()
            l_range = (l_oob + F.relu(dark_y - dark_z - 0.002)) * self.range_weight

        return l_chroma, l_hf, l_range
