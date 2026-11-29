"""Comprehensive auto-research evaluator for 017 MaritimeSFNet-LoRA experiments.

Evaluates any trained 017* LoRA checkpoint (or baseline 014d) on:
1. Full 500-image `datasets/OWH/real-test`:
   - All 6 NR metrics: FADE↓, NIQE↓, BRISQUE↓, MUSIQ↑, MANIQA↑, CLIP-IQA↑
   - 016a `haze_prompt.pth` residual haze probability P(hazy)↓
   - Color/tone sanity stats vs frozen 014d baseline (delta L1, RGB shift, dark-clip%, saturation)
2. Synthetic anti-forgetting check on `OWH-Dense-internal-v2` (94 pairs): PSNR / SSIM vs 014d
3. Saves lossless output PNGs under `results/<exp_name>/visualization/OWH-real-test/`
4. Generates an annotated 8-scene visual quality-gate grid (`visual_audit_8scenes.png`)
   comparing `Hazy Input | 014d Base | <exp_name>` (or multi-model comparison sheet via `--compare-dirs`).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pyiqa
import torch
import yaml
from PIL import Image
from pyfade import fade_array
from torch.nn import functional as F
from torchvision import transforms

from basicsr.archs import build_network
from basicsr.archs.haze_prompt_arch import HazePromptLearner
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim
from basicsr.utils import img2tensor, tensor2img

REPO_ROOT = Path(__file__).resolve().parents[3]

# 8 diverse real-test audit scenes (heavy fog, harbor cranes, horizon, bright sky, water glare)
AUDIT_INDICES = [0, 35, 88, 145, 220, 299, 380, 455]


def _load_lora_model(train_cfg: Path, ckpt_path: Path, param_key: str, device):
    opt = yaml.safe_load((REPO_ROOT / train_cfg).read_text())
    net = build_network(opt['network_g']).to(device).eval()
    raw = torch.load(REPO_ROOT / ckpt_path, map_location='cpu')
    key = param_key if (isinstance(raw, dict) and param_key in raw) else 'params'
    state = raw[key] if isinstance(raw, dict) and key in raw else raw
    state = {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(f'Loaded LoRA ckpt {ckpt_path} [{key}]: loaded={len(state)}, unexpected={len(unexpected)}')
    return net, opt


@torch.no_grad()
def _infer_one(net, bgr_img: np.ndarray, device) -> np.ndarray:
    img_f = bgr_img.astype(np.float32) / 255.0
    t = img2tensor(img_f, bgr2rgb=True, float32=True).unsqueeze(0).to(device)
    h, w = t.shape[2:]
    pad_h, pad_w = (4 - h % 4) % 4, (4 - w % 4) % 4
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode='replicate')
    out = net(t).clamp_(0.0, 1.0)
    if pad_h or pad_w:
        out = out[:, :, :h, :w]
    return tensor2img(out, rgb2bgr=True, out_type=np.uint8)


def _put_fitted_text(canvas, text, x, y, max_w, base_scale, color, thickness):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = base_scale
    while scale > 0.28:
        (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
        if tw <= max_w:
            break
        scale -= 0.03
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _panel(bgr, title, subtitle, target_w=420):
    h, w = bgr.shape[:2]
    nh = max(1, int(round(h * target_w / float(w))))
    res = cv2.resize(bgr, (target_w, nh), interpolation=cv2.INTER_AREA)
    bar = 48
    c = np.full((nh + bar, target_w, 3), 248, dtype=np.uint8)
    c[bar:, :] = res
    _put_fitted_text(c, title, 8, 20, target_w - 16, 0.52, (20, 20, 20), 2)
    _put_fitted_text(c, subtitle, 8, 40, target_w - 16, 0.44, (45, 75, 130), 1)
    return c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-cfg', required=True, type=Path)
    parser.add_argument('--ckpt', required=True, type=Path)
    parser.add_argument('--param-key', default='params_ema')
    parser.add_argument('--exp-name', default=None)
    parser.add_argument('--real-dir', default='datasets/OWH/real-test', type=Path)
    parser.add_argument(
        '--base-vis-dir',
        default='results/014d_MaritimeSFNet_OWHscreened_100k_B16G1_realtest/visualization/OWH-real-test',
        type=Path)
    parser.add_argument(
        '--prompt-ckpt',
        default='experiments/016a_HazePrompt_OWHunpaired_8k_B16G1/haze_prompt.pth',
        type=Path)
    parser.add_argument(
        '--syn-manifest',
        default='research/011_wavelet_unet/protocol_v2_20261118/confirm_011p_backbone_draft/val_manifest.txt',
        type=Path)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net, opt = _load_lora_model(args.train_cfg, args.ckpt, args.param_key, device)
    exp_name = args.exp_name or opt['name']
    out_root = REPO_ROOT / 'results' / f'{exp_name}_realtest'
    vis_dir = out_root / 'visualization' / 'OWH-real-test'
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inference + 6 NR metrics + 016a P(hazy) + color sanity on 500 real-test images
    real_files = sorted(
        p for p in (REPO_ROOT / args.real_dir).iterdir()
        if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    base_vis_dir = REPO_ROOT / args.base_vis_dir

    m_niqe = pyiqa.create_metric('niqe', device='cpu')
    m_brisque = pyiqa.create_metric('brisque', device='cpu')
    m_musiq = pyiqa.create_metric('musiq', device=device)
    m_maniqa = pyiqa.create_metric('maniqa', device=device)
    m_clipiqa = pyiqa.create_metric('clipiqa', device=device)

    prompt_net = HazePromptLearner(
        clip_model='ViT-B/32',
        clip_download_root=str(REPO_ROOT / 'experiments/pretrained_models/clip'),
        context_length=16,
        prompt_init=str(REPO_ROOT / args.prompt_ckpt),
    ).to(device).eval()
    clip_tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])

    records = []
    audit_rows = []
    audit_set = set(AUDIT_INDICES)

    for idx, img_p in enumerate(real_files):
        lq_bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        out_bgr = _infer_one(net, lq_bgr, device)
        out_path = vis_dir / f'{img_p.stem}.png'
        cv2.imwrite(str(out_path), out_bgr)

        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        t_cpu = torch.from_numpy(out_rgb).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        t_gpu = t_cpu.to(device)

        fade = float(fade_array(out_rgb))
        niqe = float(m_niqe(t_cpu).item())
        brisque = float(m_brisque(t_cpu).item())
        with torch.no_grad():
            musiq = float(m_musiq(t_gpu).item())
            maniqa = float(m_maniqa(t_gpu).item())
            clipiqa = float(m_clipiqa(t_gpu).item())
            ct = clip_tf(Image.fromarray(out_rgb)).unsqueeze(0).to(device)
            p_hazy = float(prompt_net(ct).softmax(dim=-1)[0, 0].item())

        # Color/tone sanity stats
        out_f = out_rgb.astype(np.float32) / 255.0
        dark_clip = float((out_f < 0.02).mean() * 100.0)
        sat_mean = float((out_f.max(axis=2) - out_f.min(axis=2)).mean())
        delta_l1 = None
        rgb_shift = [0.0, 0.0, 0.0]
        base_bgr = None
        if base_vis_dir.is_dir():
            cands = list(base_vis_dir.glob(f'{img_p.stem}_*')) or list(base_vis_dir.glob(f'{img_p.stem}.*'))
            if cands:
                base_bgr = cv2.imread(str(cands[0]), cv2.IMREAD_COLOR)
                if base_bgr is not None and base_bgr.shape == out_bgr.shape:
                    base_f = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    delta_l1 = float(np.abs(out_f - base_f).mean())
                    rgb_shift = [float((out_f[..., c] - base_f[..., c]).mean()) for c in range(3)]

        rec = dict(
            name=img_p.name, fade=fade, niqe=niqe, brisque=brisque,
            musiq=musiq, maniqa=maniqa, clipiqa=clipiqa, p_hazy=p_hazy,
            dark_clip_pct=dark_clip, sat_mean=sat_mean,
            delta_l1=delta_l1 if delta_l1 is not None else 0.0,
            shift_r=rgb_shift[0], shift_g=rgb_shift[1], shift_b=rgb_shift[2],
        )
        records.append(rec)

        if idx in audit_set:
            p1 = _panel(lq_bgr, f'#{idx:03d} Hazy ({img_p.name})', 'OWH real-test input')
            if base_bgr is not None:
                p2 = _panel(base_bgr, '014d Base (100k)', 'Frozen synthetic backbone')
            else:
                with net.disable_lora():
                    b0 = _infer_one(net, lq_bgr, device)
                p2 = _panel(b0, '014d Base (100k)', 'Frozen synthetic backbone')
            p3 = _panel(
                out_bgr, f'{exp_name[:26]}',
                f'FADE {fade:.2f} | NIQE {niqe:.2f} | BRIS {brisque:.1f} | Ph {p_hazy:.2f}')
            sep = np.full((p1.shape[0], 6, 3), 255, dtype=np.uint8)
            audit_rows.append(np.concatenate([p1, sep, p2, sep, p3], axis=1))

        if (idx + 1) % 100 == 0 or (idx + 1) == len(real_files):
            print(f'  Evaluated {idx + 1}/{len(real_files)} real-test images...', flush=True)

    # Save visual audit grid
    if audit_rows:
        max_w = max(r.shape[1] for r in audit_rows)
        hdr = np.full((44, max_w, 3), 235, dtype=np.uint8)
        _put_fitted_text(hdr, f'{exp_name} | 8-Scene Visual Quality Gate (real-test)', 10, 29, max_w - 20, 0.72, (15, 25, 45), 2)
        sep_h = np.full((6, max_w, 3), 220, dtype=np.uint8)
        stacked = [hdr]
        for r in audit_rows:
            if r.shape[1] < max_w:
                r = np.concatenate([r, np.full((r.shape[0], max_w - r.shape[1], 3), 255, dtype=np.uint8)], axis=1)
            stacked.extend([r, sep_h])
        cv2.imwrite(str(out_root / 'visual_audit_8scenes.png'), np.concatenate(stacked[:-1], axis=0))

    # 2. Synthetic anti-forgetting check on OWH-Dense-internal-v2 (94 pairs)
    syn_psnr_lora, syn_ssim_lora, syn_psnr_base, syn_ssim_base = [], [], [], []
    syn_manifest = REPO_ROOT / args.syn_manifest
    if syn_manifest.is_file():
        lq_root = REPO_ROOT / 'datasets/OWH/Mixed/train/hazy'
        gt_root = REPO_ROOT / 'datasets/OWH/Mixed/train/clear'
        names = [line.strip().split()[0] for line in syn_manifest.read_text().splitlines() if line.strip()]
        for rel in names:
            lp, gp = lq_root / rel, gt_root / rel
            if not (lp.is_file() and gp.is_file()):
                continue
            lq_b = cv2.imread(str(lp), cv2.IMREAD_COLOR)
            gt_b = cv2.imread(str(gp), cv2.IMREAD_COLOR)
            out_l = _infer_one(net, lq_b, device)
            with net.disable_lora():
                out_0 = _infer_one(net, lq_b, device)
            syn_psnr_lora.append(float(calculate_psnr(out_l, gt_b, crop_border=0, test_y_channel=False)))
            syn_ssim_lora.append(float(calculate_ssim(out_l, gt_b, crop_border=0, test_y_channel=False)))
            syn_psnr_base.append(float(calculate_psnr(out_0, gt_b, crop_border=0, test_y_channel=False)))
            syn_ssim_base.append(float(calculate_ssim(out_0, gt_b, crop_border=0, test_y_channel=False)))

    # Write per-image CSV and summary JSON
    with (out_root / 'realtest_per_image.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    def _avg(k):
        return float(np.mean([r[k] for r in records]))

    summary = {
        'exp_name': exp_name,
        'ckpt': str(args.ckpt),
        'n_real': len(records),
        'FADE': round(_avg('fade'), 4),
        'NIQE': round(_avg('niqe'), 4),
        'BRISQUE': round(_avg('brisque'), 4),
        'MUSIQ': round(_avg('musiq'), 4),
        'MANIQA': round(_avg('maniqa'), 4),
        'CLIP_IQA': round(_avg('clipiqa'), 4),
        'P_hazy_016a': round(_avg('p_hazy'), 4),
        'delta_l1_vs_014d': round(_avg('delta_l1'), 4),
        'dark_clip_pct': round(_avg('dark_clip_pct'), 3),
        'sat_mean': round(_avg('sat_mean'), 4),
        'rgb_shift': [round(_avg('shift_r'), 4), round(_avg('shift_g'), 4), round(_avg('shift_b'), 4)],
        'syn_dense_v2_n': len(syn_psnr_lora),
        'syn_dense_psnr': round(float(np.mean(syn_psnr_lora)), 4) if syn_psnr_lora else None,
        'syn_dense_ssim': round(float(np.mean(syn_ssim_lora)), 4) if syn_ssim_lora else None,
        'syn_dense_delta_psnr': (
            round(float(np.mean(syn_psnr_lora) - np.mean(syn_psnr_base)), 4)
            if syn_psnr_lora else None),
    }
    (out_root / 'eval_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\n=== EVAL SUMMARY ===')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
