import torch
from torch import nn
from torch.nn import functional as F

from basicsr.archs.vgg_arch import VGGFeatureExtractor
from basicsr.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class ContrastiveLoss(nn.Module):
    """Contrastive perceptual loss in frozen VGG19 feature space (DEA-Net / AECR-Net style).

    Pulls the network output (anchor `a`) towards ground-truth (`p`) and pushes it
    away from the hazy input (`n`):

        L = sum_i w_i * |f_i(a) - f_i(p)| / (|f_i(a) - f_i(n)| + denom_floor + eps)

    Enhancements (backward-compatible with original defaults):
      - `p` and `n` VGG forwards run under `torch.no_grad()` to eliminate 2x wasted
        activation memory & autograd graph construction.
      - Optional `use_amp=True` runs frozen VGG19 in FP16 autocast while reducing
        the contrastive ratio in FP32.
      - Optional `downsample_size` (e.g. 256) downsamples `(a, p, n)` before VGG19
        when `min(H, W) > downsample_size` (~4x faster at 512x512).
      - Optional `denom_floor` (e.g. 0.05) bounds the denominator so near-clear
        identity-guard samples (`n ~= p`) never trigger divide-by-zero gradient spikes.
    """

    def __init__(
        self,
        loss_weight=1.0,
        layer_weights=(1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0),
        eps=1e-7,
        use_input_norm=False,
        use_amp=False,
        amp_dtype='fp16',
        downsample_size=0,
        denom_floor=0.0,
        detach_denom=False,
        max_layer_ratio=0.0,
    ):
        super(ContrastiveLoss, self).__init__()
        self.loss_weight = float(loss_weight)
        self.eps = float(eps)
        self.use_amp = bool(use_amp)
        self.amp_dtype = torch.bfloat16 if str(amp_dtype).lower() in ('bf16', 'bfloat16') else torch.float16
        self.downsample_size = int(downsample_size or 0)
        self.denom_floor = float(denom_floor)
        self.detach_denom = bool(detach_denom)
        self.max_layer_ratio = float(max_layer_ratio)

        self.layer_name_list = ['relu1_1', 'relu2_1', 'relu3_1', 'relu4_1', 'relu5_1']
        assert len(layer_weights) == len(self.layer_name_list), (
            f'layer_weights should have {len(self.layer_name_list)} elements')
        self.layer_weights = tuple(float(w) for w in layer_weights)

        self.vgg = VGGFeatureExtractor(
            layer_name_list=self.layer_name_list,
            vgg_type='vgg19',
            use_input_norm=bool(use_input_norm),
        )
        self.vgg.eval()
        for param in self.vgg.parameters():
            param.requires_grad = False
        self.criterion = nn.L1Loss()

    def _maybe_resize(self, x):
        if self.downsample_size > 0:
            h, w = x.shape[-2:]
            if min(h, w) > self.downsample_size:
                scale = float(self.downsample_size) / float(min(h, w))
                nh = max(32, int(round(h * scale)))
                nw = max(32, int(round(w * scale)))
                return F.interpolate(x, size=(nh, nw), mode='bilinear', align_corners=False)
        return x

    def forward(self, a, p, n):
        a_in = self._maybe_resize(a)
        p_in = self._maybe_resize(p.detach())
        n_in = self._maybe_resize(n.detach())

        amp_enabled = self.use_amp and a_in.is_cuda
        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=self.amp_dtype):
            a_vgg = self.vgg(a_in)
            with torch.no_grad():
                p_vgg = self.vgg(p_in)
                n_vgg = self.vgg(n_in)

        loss = torch.zeros((), device=a.device, dtype=torch.float32)
        for i, name in enumerate(self.layer_name_list):
            fa = a_vgg[name].float()
            fp = p_vgg[name].float().detach()
            fn = n_vgg[name].float().detach()
            d_ap = self.criterion(fa, fp)
            d_an = self.criterion(fa.detach() if self.detach_denom else fa, fn)
            ratio = d_ap / (d_an + self.denom_floor + self.eps)
            if self.max_layer_ratio > 0:
                ratio = torch.clamp(ratio, max=self.max_layer_ratio)
            loss = loss + self.layer_weights[i] * ratio

        return loss * self.loss_weight
