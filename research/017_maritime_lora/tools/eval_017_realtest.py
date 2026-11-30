"""Comprehensive auto-research evaluator for 017 MaritimeSFNet-LoRA experiments (Wave-3 upgraded).

Evaluates any trained 017* LoRA checkpoint (or `--base-only` frozen 014d/015e backbone) on:
1. Full 500-image `datasets/OWH/real-test`:
   - All 6 NR metrics at native resolution: FADE↓, NIQE↓, BRISQUE↓, MUSIQ↑, MANIQA↑, CLIP-IQA↑
   - Resolution-aligned `@640w` NIQE & BRISQUE (comparable scale to RTTS ~600px benchmarks)
   - Smooth-region HF noise `smooth_hf` & `smooth_hf_ratio_vs_base` (hard quantitative anti-grain gate!)
   - Optional prompt P(hazy) / P(clean) / P(artifact)
   - Color/tone sanity stats vs frozen base (delta L1, RGB shift, dark-clip%, saturation)
2. Synthetic anti-forgetting check on `OWH-Dense-internal-v2` (94 pairs): PSNR / SSIM vs frozen base
3. Saves lossless output PNGs under `results/<exp_name>/visualization/OWH-real-test/`
4. Generates TWO visual quality-gate sheets:
   - `visual_audit_8scenes.png`: full-scene overview
   - `visual_audit_1to1_crops.png`: 1:1 NATIVE PIXEL 300x300 crops (NO downscaling!) of sky/mast/bridge/sunset
     with per-crop HF noise readouts so pixel-level sandpaper grain can never be hidden.
5. `--plain-backbone` also evaluates ordinary MaritimeSFNet checkpoints (018a/b);
   `--base-vis-dir` then supplies the frozen 015e outputs for diagnostics.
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

AUDIT_INDICES = [0, 35, 88, 145, 220, 299, 380, 455]
CROP_SCENES = [
    (0, 'sky_dark', (0.15, 0.35)),
    (145, 'sky_mast', (0.05, 0.25)),
    (455, 'sunset_sky', (0.15, 0.15)),
    (220, 'bridge_mist', (0.25, 0.35)),
]


def _load_lora_model(train_cfg: Path, ckpt_path: Path, param_key: str, device, base_only: bool = False,
                     plain_backbone: bool = False):
    opt = yaml.safe_load((REPO_ROOT / train_cfg).read_text())
    net = build_network(opt['network_g']).to(device).eval()
    if plain_backbone:
        if ckpt_path is None:
            raise ValueError('--plain-backbone requires --ckpt')
        raw = torch.load(REPO_ROOT / ckpt_path, map_location='cpu')
        key = param_key if (isinstance(raw, dict) and param_key in raw) else 'params'
        state = raw[key] if isinstance(raw, dict) and key in raw else raw
        state = {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}
        net.load_state_dict(state, strict=True)
        print(f'Loaded plain MaritimeSFNet ckpt {ckpt_path} [{key}]: strict=True, tensors={len(state)}')
    elif not base_only and ckpt_path is not None:
        raw = torch.load(REPO_ROOT / ckpt_path, map_location='cpu')
        key = param_key if (isinstance(raw, dict) and param_key in raw) else 'params'
        state = raw[key] if isinstance(raw, dict) and key in raw else raw
        state = {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}
        missing, unexpected = net.load_state_dict(state, strict=False)
        print(f'Loaded LoRA ckpt {ckpt_path} [{key}]: loaded={len(state)}, unexpected={len(unexpected)}')
    else:
        print('Running in --base-only mode (frozen backbone without LoRA).')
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


def _measure_smooth_hf(bgr_img: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    hf = gray - cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(cv2.GaussianBlur(gray, (9, 9), 2.0), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(cv2.GaussianBlur(gray, (9, 9), 2.0), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    mask = grad < np.percentile(grad, 40)
    return float(np.abs(hf[mask]).mean() * 1000.0)


def _measure_crop_hf(bgr_crop: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return float((gray - cv2.GaussianBlur(gray, (5, 5), 1.0)).std() * 1000.0)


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


def _crop_panel(bgr, y0, x0, crop_size, title, subtitle):
    h, w = bgr.shape[:2]
    crop = bgr[y0:y0 + crop_size, x0:x0 + crop_size] if (h >= y0 + crop_size and w >= x0 + crop_size) \
        else cv2.resize(bgr, (crop_size, crop_size))
    bar = 40
    c = np.full((crop_size + bar, crop_size, 3), 248, dtype=np.uint8)
    c[bar:, :] = crop
    _put_fitted_text(c, title, 6, 17, crop_size - 12, 0.46, (20, 20, 20), 1)
    _put_fitted_text(c, subtitle, 6, 34, crop_size - 12, 0.42, (30, 70, 150), 1)
    return c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-cfg', required=True, type=Path)
    parser.add_argument('--ckpt', default=None, type=Path)
    parser.add_argument('--base-only', action='store_true')
    parser.add_argument('--plain-backbone', action='store_true',
                        help='Load a plain MaritimeSFNet checkpoint with strict state_dict loading')
    parser.add_argument('--param-key', default='params_ema')
    parser.add_argument('--exp-name', default=None)
    parser.add_argument('--real-dir', default='datasets/OWH/real-test', type=Path)
    parser.add_argument('--base-vis-dir', default=None, type=Path)
    parser.add_argument('--prompt-ckpt', default=None, type=Path)
    parser.add_argument(
        '--syn-manifest',
        default='research/011_wavelet_unet/protocol_v2_20261118/confirm_011p_backbone_draft/val_manifest.txt',
        type=Path)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net, opt = _load_lora_model(
        args.train_cfg, args.ckpt, args.param_key, device, base_only=args.base_only,
        plain_backbone=args.plain_backbone)
    if args.plain_backbone and not args.base_only and args.base_vis_dir is None:
        raise ValueError('--plain-backbone requires --base-vis-dir for frozen-base diagnostics')
    exp_name = args.exp_name or (opt['name'] + ('_base' if args.base_only else ''))
    out_root = REPO_ROOT / 'results' / f'{exp_name}_realtest'
    vis_dir = out_root / 'visualization' / 'OWH-real-test'
    vis_dir.mkdir(parents=True, exist_ok=True)

    real_files = sorted(
        p for p in (REPO_ROOT / args.real_dir).iterdir()
        if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    base_vis_dir = (REPO_ROOT / args.base_vis_dir) if args.base_vis_dir else None

    def _try_metric(name, dev):
        try:
            return pyiqa.create_metric(name, device=dev)
        except Exception as e:
            print(f'[WARN] Could not initialize pyiqa metric "{name}": {e}', flush=True)
            return None

    m_niqe = pyiqa.create_metric('niqe', device='cpu')
    m_brisque = pyiqa.create_metric('brisque', device='cpu')
    m_musiq = _try_metric('musiq', device)
    m_maniqa = _try_metric('maniqa', device)
    m_clipiqa = _try_metric('clipiqa', device)

    prompt_net = None
    prompt_ckpt = args.prompt_ckpt
    if prompt_ckpt is None:
        for cand in (
            Path('experiments/016b_HazePrompt_RN101_CoOp3_OWI_4k_B16G1/haze_prompt.pth'),
            Path('experiments/016a_HazePrompt_OWHunpaired_8k_B16G1/haze_prompt.pth'),
        ):
            if (REPO_ROOT / cand).is_file():
                prompt_ckpt = cand
                break
    if prompt_ckpt is not None and (REPO_ROOT / prompt_ckpt).is_file():
        meta = torch.load(REPO_ROOT / prompt_ckpt, map_location='cpu')
        c_model = meta.get('clip_model', 'ViT-B/32') if isinstance(meta, dict) else 'ViT-B/32'
        n_cls = int(meta.get('num_classes', 2)) if isinstance(meta, dict) else 2
        prompt_net = HazePromptLearner(
            clip_model=c_model,
            clip_download_root=str(REPO_ROOT / 'experiments/pretrained_models/clip'),
            context_length=int(meta.get('context_length', 16)) if isinstance(meta, dict) else 16,
            prompt_init=str(REPO_ROOT / prompt_ckpt),
            num_classes=n_cls,
        ).to(device).eval()
        print(f'Loaded eval prompt {prompt_ckpt} ({c_model}, classes={n_cls})')

    clip_tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])

    records = []
    audit_rows = []
    crop_rows = []
    audit_set = set(AUDIT_INDICES)
    crop_map = {idx: (tag, pos) for idx, tag, pos in CROP_SCENES}
    C = 300

    for idx, img_p in enumerate(real_files):
        lq_bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if args.base_only:
            if args.plain_backbone:
                out_bgr = _infer_one(net, lq_bgr, device)
            else:
                with net.disable_lora():
                    out_bgr = _infer_one(net, lq_bgr, device)
            base_bgr = out_bgr
        else:
            out_bgr = _infer_one(net, lq_bgr, device)
            base_bgr = None
            if base_vis_dir is not None and base_vis_dir.is_dir():
                cands = list(base_vis_dir.glob(f'{img_p.stem}.*')) or list(base_vis_dir.glob(f'{img_p.stem}_*'))
                if cands:
                    base_bgr = cv2.imread(str(cands[0]), cv2.IMREAD_COLOR)
            if base_bgr is None:
                if args.plain_backbone:
                    raise FileNotFoundError(f'Missing frozen 015e image for {img_p.stem} in {base_vis_dir}')
                with net.disable_lora():
                    base_bgr = _infer_one(net, lq_bgr, device)

        out_path = vis_dir / f'{img_p.stem}.png'
        cv2.imwrite(str(out_path), out_bgr)

        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        t_cpu = torch.from_numpy(out_rgb).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        t_gpu = t_cpu.to(device)

        fade = float(fade_array(out_rgb))
        niqe = float(m_niqe(t_cpu).item())
        brisque = float(m_brisque(t_cpu).item())

        # Resolution-aligned @640w NIQE/BRISQUE (RTTS-comparable pixel scale)
        h_img, w_img = out_rgb.shape[:2]
        rgb640 = cv2.resize(out_rgb, (640, max(64, int(round(640 * h_img / float(w_img))))), interpolation=cv2.INTER_AREA)
        t_640 = torch.from_numpy(rgb640).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        niqe_640 = float(m_niqe(t_640).item())
        brisque_640 = float(m_brisque(t_640).item())

        with torch.no_grad():
            musiq = float(m_musiq(t_gpu).item()) if m_musiq is not None else float('nan')
            maniqa = float(m_maniqa(t_gpu).item()) if m_maniqa is not None else float('nan')
            clipiqa = float(m_clipiqa(t_gpu).item()) if m_clipiqa is not None else float('nan')
            p_hazy, p_clean, p_art = 0.0, 0.0, 0.0
            if prompt_net is not None:
                ct = clip_tf(Image.fromarray(out_rgb)).unsqueeze(0).to(device)
                probs = prompt_net(ct).softmax(dim=-1)[0]
                p_hazy = float(probs[0].item())
                p_clean = float(probs[1].item())
                p_art = float(probs[2].item()) if probs.numel() >= 3 else 0.0

        # Smooth-region HF noise & color sanity stats
        shf_out = _measure_smooth_hf(out_bgr)
        shf_base = _measure_smooth_hf(base_bgr)
        shf_ratio = shf_out / (shf_base + 1e-6)

        out_f = out_rgb.astype(np.float32) / 255.0
        base_f = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        dark_clip = float((out_f < 0.02).mean() * 100.0)
        sat_mean = float((out_f.max(axis=2) - out_f.min(axis=2)).mean())
        delta_l1 = float(np.abs(out_f - base_f).mean())
        rgb_shift = [float((out_f[..., c] - base_f[..., c]).mean()) for c in range(3)]

        rec = dict(
            name=img_p.name, fade=fade, niqe=niqe, brisque=brisque,
            niqe_640=niqe_640, brisque_640=brisque_640,
            musiq=musiq, maniqa=maniqa, clipiqa=clipiqa,
            p_hazy=p_hazy, p_clean=p_clean, p_art=p_art,
            smooth_hf=shf_out, smooth_hf_ratio=shf_ratio,
            dark_clip_pct=dark_clip, sat_mean=sat_mean, delta_l1=delta_l1,
            shift_r=rgb_shift[0], shift_g=rgb_shift[1], shift_b=rgb_shift[2],
        )
        records.append(rec)

        if idx in audit_set:
            p1 = _panel(lq_bgr, f'#{idx:03d} Hazy ({img_p.name})', 'OWH real-test input')
            p2 = _panel(base_bgr, 'Frozen Base', f'smoothHF {shf_base:.2f}')
            p3 = _panel(
                out_bgr, f'{exp_name[:26]}',
                f'FADE {fade:.2f} | NIQE {niqe:.2f} | BRIS {brisque:.1f} | sHF {shf_out:.2f} ({shf_ratio:.2f}x)')
            sep = np.full((p1.shape[0], 6, 3), 255, dtype=np.uint8)
            audit_rows.append(np.concatenate([p1, sep, p2, sep, p3], axis=1))

        if idx in crop_map:
            tag, (ry, rx) = crop_map[idx]
            H, W = lq_bgr.shape[:2]
            y0 = max(0, min(H - C, int(H * ry)))
            x0 = max(0, min(W - C, int(W * rx)))
            c_h = lq_bgr[y0:y0 + C, x0:x0 + C]
            c_b = base_bgr[y0:y0 + C, x0:x0 + C]
            c_o = out_bgr[y0:y0 + C, x0:x0 + C]
            cp1 = _crop_panel(lq_bgr, y0, x0, C, f'#{idx:03d} {tag} Hazy ({W}x{H})', f'1:1 cropHF={_measure_crop_hf(c_h):.2f}')
            cp2 = _crop_panel(base_bgr, y0, x0, C, 'Frozen Base (1:1 px)', f'1:1 cropHF={_measure_crop_hf(c_b):.2f}')
            cp3 = _crop_panel(out_bgr, y0, x0, C, f'{exp_name[:24]} (1:1)', f'1:1 cropHF={_measure_crop_hf(c_o):.2f} ({_measure_crop_hf(c_o)/(_measure_crop_hf(c_b)+1e-6):.2f}x)')
            sep = np.full((cp1.shape[0], 6, 3), 255, dtype=np.uint8)
            crop_rows.append(np.concatenate([cp1, sep, cp2, sep, cp3], axis=1))

        if (idx + 1) % 100 == 0 or (idx + 1) == len(real_files):
            print(f'  Evaluated {idx + 1}/{len(real_files)} real-test images...', flush=True)

    if audit_rows:
        max_w = max(r.shape[1] for r in audit_rows)
        hdr = np.full((44, max_w, 3), 235, dtype=np.uint8)
        _put_fitted_text(hdr, f'{exp_name} | 8-Scene Overview (real-test)', 10, 29, max_w - 20, 0.72, (15, 25, 45), 2)
        sep_h = np.full((6, max_w, 3), 220, dtype=np.uint8)
        stacked = [hdr]
        for r in audit_rows:
            if r.shape[1] < max_w:
                r = np.concatenate([r, np.full((r.shape[0], max_w - r.shape[1], 3), 255, dtype=np.uint8)], axis=1)
            stacked.extend([r, sep_h])
        cv2.imwrite(str(out_root / 'visual_audit_8scenes.png'), np.concatenate(stacked[:-1], axis=0))

    if crop_rows:
        max_w = max(r.shape[1] for r in crop_rows)
        hdr = np.full((44, max_w, 3), 235, dtype=np.uint8)
        _put_fitted_text(hdr, f'{exp_name} | 1:1 Native Pixel Anti-Grain Audit (NO resize)', 10, 29, max_w - 20, 0.62, (15, 25, 45), 2)
        sep_h = np.full((6, max_w, 3), 220, dtype=np.uint8)
        stacked = [hdr]
        for r in crop_rows:
            stacked.extend([r, sep_h])
        cv2.imwrite(str(out_root / 'visual_audit_1to1_crops.png'), np.concatenate(stacked[:-1], axis=0))

    # Synthetic anti-forgetting check on OWH-Dense-internal-v2 (94 pairs)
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
            if args.base_only:
                if args.plain_backbone:
                    out_l = _infer_one(net, lq_b, device)
                else:
                    with net.disable_lora():
                        out_l = _infer_one(net, lq_b, device)
                out_0 = out_l
            else:
                out_l = _infer_one(net, lq_b, device)
                with net.disable_lora():
                    out_0 = _infer_one(net, lq_b, device)
            syn_psnr_lora.append(float(calculate_psnr(out_l, gt_b, crop_border=0, test_y_channel=False)))
            syn_ssim_lora.append(float(calculate_ssim(out_l, gt_b, crop_border=0, test_y_channel=False)))
            syn_psnr_base.append(float(calculate_psnr(out_0, gt_b, crop_border=0, test_y_channel=False)))
            syn_ssim_base.append(float(calculate_ssim(out_0, gt_b, crop_border=0, test_y_channel=False)))

    with (out_root / 'realtest_per_image.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    def _avg(k):
        vals = [r[k] for r in records if not np.isnan(r[k])]
        return float(np.mean(vals)) if vals else None

    def _r(val, ndigits=4):
        return round(val, ndigits) if val is not None else None

    summary = {
        'exp_name': exp_name,
        'ckpt': str(args.ckpt) if args.ckpt else 'base_only',
        'n_real': len(records),
        'FADE': _r(_avg('fade')),
        'NIQE': _r(_avg('niqe')),
        'BRISQUE': _r(_avg('brisque')),
        'NIQE_640w': _r(_avg('niqe_640')),
        'BRISQUE_640w': _r(_avg('brisque_640')),
        'MUSIQ': _r(_avg('musiq')),
        'MANIQA': _r(_avg('maniqa')),
        'CLIP_IQA': _r(_avg('clipiqa')),
        'smooth_hf': _r(_avg('smooth_hf')),
        'smooth_hf_ratio_vs_base': _r(_avg('smooth_hf_ratio')),
        'P_hazy': _r(_avg('p_hazy')),
        'P_clean': _r(_avg('p_clean')),
        'P_art': _r(_avg('p_art')),
        'delta_l1_vs_base': _r(_avg('delta_l1')),
        'dark_clip_pct': _r(_avg('dark_clip_pct'), 3),
        'sat_mean': _r(_avg('sat_mean')),
        'rgb_shift': [_r(_avg('shift_r')), _r(_avg('shift_g')), _r(_avg('shift_b'))],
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
