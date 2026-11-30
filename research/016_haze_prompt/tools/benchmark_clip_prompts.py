"""Rigorous 6-Axis Scientific Benchmark: Zero-Shot vs Learned CLIP Prompts for Maritime Dehazing.

Directly answers the core research question:
  "For maritime dehazing, should we use Zero-Shot Weather-Orthogonalized prompts,
   CLIP Surgery dense patch tokens, RN101 vs ViT-B/32, or Learned CoOp/3-class
   artifact-aware prompts (016b/016c)?"

Measures 6 quantitative axes on EVERY prompt strategy (zero LoRA training needed!):
  1. Real-domain discrimination: AUC & accuracy separating OWI/val (hazy) vs OWH/Unpaired/clean
  2. Synthetic monotonic haze alignment: H2C cosine alignment on OWH Dense/Mist paired GT
  3. Blue-sky shortcut resistance: P(clean) jump when tinting overcast hazy images blue (+blue cast!)
     (Lower or negative jump = resistant to blue-sky cheating!)
  4. Sandpaper grain rejection: P(clean) change when adding sigma=0.045 grain to clean images
     (More negative = actively REJECTS grain!)
  5. Adversarial orange-blotch rejection: P(clean) change when adding neon orange/blue blobs to sky
     (More negative = actively REJECTS ViT adversarial blobs!)
  6. Scale / crop invariance: |P_clean(full 640x480) - P_clean(480 crop)| and |full - 256 crop|
"""
import argparse
import json
from pathlib import Path

import clip
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from basicsr.archs.haze_prompt_arch import HazePromptLearner
from basicsr.data.unpaired_haze_prompt_dataset import _synthesize_artifact
from basicsr.utils.clip_surgery_util import (
    clip_feature_surgery,
    encode_rn101_stages_and_surgery,
    encode_vit_surgery,
    encode_zero_shot_bank,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _load_rgb_uint8(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _to_clip_tensor(rgb_uint8: np.ndarray, device) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(rgb_uint8)).float().permute(2, 0, 1).div_(255.0).unsqueeze(0).to(device)
    t = F.interpolate(t, size=(224, 224), mode='bicubic', align_corners=False, antialias=True)
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    return (t - mean) / std


def _center_crop(rgb: np.ndarray, size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    c = min(size, h, w)
    y0, x0 = (h - c) // 2, (w - c) // 2
    return rgb[y0:y0 + c, x0:x0 + c]


def _add_grain(rgb: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    x = rgb.astype(np.float32) / 255.0
    n = rng.normal(0.0, 0.045, x.shape).astype(np.float32)
    return np.clip(np.round((x + n) * 255.0), 0, 255).astype(np.uint8)


def _add_orange_blobs(rgb: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    x = rgb.astype(np.float32) / 255.0
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(6):
        cy = float(rng.uniform(0.1 * h, 0.55 * h))
        cx = float(rng.uniform(0.1 * w, 0.9 * w))
        rad = float(rng.uniform(0.04 * min(h, w), 0.09 * min(h, w)))
        mask = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * rad * rad))[..., None]
        col = np.array([0.95, 0.35, 0.05], dtype=np.float32).reshape(1, 1, 3)
        x = x * (1.0 - 0.65 * mask) + col * (0.65 * mask)
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def _add_blue_cast(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32) / 255.0
    x = x * np.array([0.85, 0.92, 1.12], dtype=np.float32).reshape(1, 1, 3) - 0.04
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def _roc_auc(pos_scores, neg_scores) -> float:
    # Mann-Whitney U exact AUC (pos = clean, neg = hazy)
    pos = np.asarray(pos_scores)
    neg = np.asarray(neg_scores)
    cmp = (pos[:, None] > neg[None, :]).astype(np.float32) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float32)
    return float(cmp.mean())


class PromptEvaluator:
    def __init__(self, name: str, clip_spec: str, source: str, device,
                 bank_name: str = None, prompt_path: Path = None, temperature: float = 25.0):
        self.name = name
        self.clip_spec = clip_spec
        self.use_surgery = clip_spec.startswith('CS-')
        base_name = clip_spec[3:] if self.use_surgery else clip_spec
        self.is_resnet = base_name.startswith('RN')
        self.device = device
        self.temperature = float(temperature)
        clip_root = str(REPO_ROOT / 'experiments/pretrained_models/clip')

        if source == 'zero_shot':
            self.model, _ = clip.load(base_name, device='cpu', jit=False, download_root=clip_root)
            self.model = self.model.float().to(device).eval()
            out = encode_zero_shot_bank(self.model, bank_name, device=device)
            self.text_feats = out['class_feats'].to(device)
            self.delta_text = out['delta_text'].to(device)
        else:
            meta = torch.load(REPO_ROOT / prompt_path, map_location='cpu')
            n_cls = int(meta.get('num_classes', 2)) if isinstance(meta, dict) else 2
            ctx_len = int(meta.get('context_length', 16)) if isinstance(meta, dict) else 16
            learner = HazePromptLearner(
                clip_model=base_name,
                clip_download_root=clip_root,
                context_length=ctx_len,
                prompt_init=str(REPO_ROOT / prompt_path),
                num_classes=n_cls,
            ).to(device).eval()
            self.model = learner.clip
            with torch.no_grad():
                self.text_feats = learner.encode_text(normalize=True)
                self.delta_text = F.normalize(self.text_feats[1:2] - self.text_feats[0:1], dim=-1)

    @torch.no_grad()
    def score(self, rgb_uint8: np.ndarray):
        x = _to_clip_tensor(rgb_uint8, self.device)
        if self.is_resnet:
            g_feat, tokens, _ = encode_rn101_stages_and_surgery(self.model, x, normalize=True)
        elif self.use_surgery:
            tokens = encode_vit_surgery(self.model, x, num_surgery_layers=6, normalize=True)
            g_feat = tokens[:, 0, :]
        else:
            g_feat = F.normalize(self.model.encode_image(x).float(), dim=-1)
            tokens = None

        if self.use_surgery and tokens is not None:
            sim = clip_feature_surgery(tokens, self.text_feats)[:, 1:, :]
            probs = (self.temperature * sim).softmax(dim=-1).mean(dim=1)[0]
        else:
            logits = self.temperature * (g_feat @ self.text_feats.t())
            probs = logits.softmax(dim=-1)[0]

        p_hazy = float(probs[0].item())
        p_clean = float(probs[1].item())
        p_art = float(probs[2].item()) if probs.numel() >= 3 else 0.0
        return g_feat[0], p_hazy, p_clean, p_art


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-samples', type=int, default=60)
    parser.add_argument('--temperature', type=float, default=25.0)
    parser.add_argument('--extra-prompt', action='append', default=[],
                        help='Format: name:clip_spec:rel_path (e.g. 016b-RN101:RN101:experiments/016b.../haze_prompt.pth)')
    parser.add_argument('--out-json', type=Path, default=Path('results/016_prompt_benchmark/summary.json'))
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n = args.n_samples

    # Sample datasets deterministically
    owi_val = sorted((REPO_ROOT / 'datasets/OWI/val').iterdir())
    clean_pool = sorted((REPO_ROOT / 'datasets/OWH/Unpaired/train/clean').iterdir())
    real_test = sorted((REPO_ROOT / 'datasets/OWH/real-test').iterdir())
    owi_imgs = [_load_rgb_uint8(owi_val[i]) for i in np.linspace(0, len(owi_val) - 1, n, dtype=int)]
    clean_imgs = [_load_rgb_uint8(clean_pool[i]) for i in np.linspace(0, len(clean_pool) - 1, n, dtype=int)]
    rt_imgs = [_load_rgb_uint8(real_test[i]) for i in np.linspace(0, len(real_test) - 1, min(40, len(real_test)), dtype=int)]

    # Paired synthetic Dense samples for true H2C directional alignment
    syn_manifest = REPO_ROOT / 'research/011_wavelet_unet/protocol_v2_20261118/confirm_011p_backbone_draft/val_manifest.txt'
    syn_names = [line.strip().split()[0] for line in syn_manifest.read_text().splitlines() if line.strip()][:40]
    syn_pairs = [
        (_load_rgb_uint8(REPO_ROOT / 'datasets/OWH/Mixed/train/hazy' / nm),
         _load_rgb_uint8(REPO_ROOT / 'datasets/OWH/Mixed/train/clear' / nm))
        for nm in syn_names
    ]

    candidates = [
        ('ZS-Vanilla (ViT-B/32)', 'ViT-B/32', 'zero_shot', 'vanilla', None),
        ('ZS-Vanilla (RN101)', 'RN101', 'zero_shot', 'vanilla', None),
        ('ZS-Ortho-2c (ViT-B/32)', 'ViT-B/32', 'zero_shot', 'maritime_ortho_2c', None),
        ('ZS-Ortho-2c (RN101)', 'RN101', 'zero_shot', 'maritime_ortho_2c', None),
        ('ZS-Ortho-3c (ViT-B/32)', 'ViT-B/32', 'zero_shot', 'maritime_ortho_3c', None),
        ('ZS-Ortho-3c (RN101)', 'RN101', 'zero_shot', 'maritime_ortho_3c', None),
        ('ZS-Ortho-3c (CS-ViT-B/32)', 'CS-ViT-B/32', 'zero_shot', 'maritime_ortho_3c', None),
        ('ZS-Ortho-3c (CS-RN101)', 'CS-RN101', 'zero_shot', 'maritime_ortho_3c', None),
    ]
    for spec in args.extra_prompt:
        cname, cclip, cpath = spec.split(':', 2)
        if (REPO_ROOT / cpath).is_file():
            candidates.append((cname, cclip, 'learned', None, Path(cpath)))

    results = []
    print(
        f'{"Candidate":28s} | {"AUC":5s} | {"H2C_cos":7s} | {"RT_Ph":5s} | {"dBlue":6s} | '
        f'{"dGrain":7s} | {"dBlob":7s} | {"dCrop480":8s} | {"dCrop256":8s}'
    )
    print('-' * 112)

    for cname, cclip, csrc, cbank, cpath in candidates:
        ev = PromptEvaluator(cname, cclip, csrc, device, bank_name=cbank, prompt_path=cpath, temperature=args.temperature)

        p_clean_c, p_clean_h = [], []
        d_grain, d_blob, d_blue, d_c480, d_c256 = [], [], [], [], []
        for idx, im in enumerate(clean_imgs):
            _, _, pc, _ = ev.score(im)
            p_clean_c.append(pc)
            _, _, pc_g, _ = ev.score(_add_grain(im, idx))
            _, _, pc_b, _ = ev.score(_add_orange_blobs(im, idx))
            _, _, pc_480, _ = ev.score(_center_crop(im, 480))
            _, _, pc_256, _ = ev.score(_center_crop(im, 256))
            d_grain.append(pc_g - pc)
            d_blob.append(pc_b - pc)
            d_c480.append(abs(pc_480 - pc))
            d_c256.append(abs(pc_256 - pc))

        for im in owi_imgs:
            _, _, pc, _ = ev.score(im)
            p_clean_h.append(pc)
            _, _, pc_bl, _ = ev.score(_add_blue_cast(im))
            d_blue.append(pc_bl - pc)

        rt_ph = [ev.score(im)[1] for im in rt_imgs]

        h2c_cos_list = []
        for im_h, im_c in syn_pairs:
            fh, _, _, _ = ev.score(im_h)
            fc, _, _, _ = ev.score(im_c)
            dv = F.normalize((fc - fh).unsqueeze(0), dim=-1)
            h2c_cos_list.append(float((dv * ev.delta_text).sum().item()))

        auc = _roc_auc(p_clean_c, p_clean_h)
        row = dict(
            name=cname, clip_spec=cclip, source=csrc,
            real_auc=round(auc, 4),
            syn_h2c_cos=round(float(np.mean(h2c_cos_list)), 4),
            rt_p_hazy=round(float(np.mean(rt_ph)), 4),
            blue_cast_delta=round(float(np.mean(d_blue)), 4),
            grain_delta=round(float(np.mean(d_grain)), 4),
            blob_delta=round(float(np.mean(d_blob)), 4),
            crop480_err=round(float(np.mean(d_c480)), 4),
            crop256_err=round(float(np.mean(d_c256)), 4),
        )
        results.append(row)
        print(
            f'{cname:28s} | {row["real_auc"]:5.3f} | {row["syn_h2c_cos"]:+7.4f} | {row["rt_p_hazy"]:5.3f} | '
            f'{row["blue_cast_delta"]:+6.3f} | {row["grain_delta"]:+7.3f} | {row["blob_delta"]:+7.3f} | '
            f'{row["crop480_err"]:8.4f} | {row["crop256_err"]:8.4f}',
            flush=True,
        )

    out_path = REPO_ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + '\n')
    print(f'\nSaved benchmark summary to {out_path}')


if __name__ == '__main__':
    main()
