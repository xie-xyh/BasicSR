"""Render full-scene and 1:1 native-crop comparisons for MaritimeSFNet checkpoints."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.nn import functional as F

from basicsr.archs import build_network
from basicsr.utils import img2tensor, tensor2img

REPO_ROOT = Path(__file__).resolve().parents[3]


def infer(net, bgr, device):
    tensor = img2tensor(bgr.astype(np.float32) / 255.0, bgr2rgb=True, float32=True).unsqueeze(0).to(device)
    h, w = tensor.shape[-2:]
    pad_h, pad_w = (4 - h % 4) % 4, (4 - w % 4) % 4
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode='replicate')
    with torch.no_grad():
        output = net(tensor).clamp(0, 1)
    output = output[:, :, :h, :w]
    return tensor2img(output, rgb2bgr=True, out_type=np.uint8)


def panel(image, title, width=420):
    h, w = image.shape[:2]
    resized = cv2.resize(image, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    bar = np.full((38, width, 3), 248, dtype=np.uint8)
    cv2.putText(bar, title, (7, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 25, 35), 1, cv2.LINE_AA)
    return np.concatenate([bar, resized], axis=0)


def crop_panel(image, title, x, y, size=300):
    crop = image[y:y + size, x:x + size]
    return panel(crop, title, width=size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--ckpt', action='append', nargs=2, metavar=('LABEL', 'PATH'), required=True)
    parser.add_argument('--param-key', default='params_ema')
    parser.add_argument('--input-dir', type=Path, default=REPO_ROOT / 'datasets/OWI/val')
    parser.add_argument('--manifest', type=Path, default=REPO_ROOT / 'research/017_maritime_lora/owi_val100_manifest.txt')
    parser.add_argument('--indices', default='0,14,28,42,56,70,84,99')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    opt = yaml.safe_load((REPO_ROOT / args.config).read_text())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    indices = [int(value) for value in args.indices.split(',')]
    names = [line.strip().split()[0] for line in (REPO_ROOT / args.manifest).read_text().splitlines() if line.strip()]
    paths = [args.input_dir / names[index] for index in indices]

    models = {}
    for label, checkpoint in args.ckpt:
        net = build_network(opt['network_g']).to(device).eval()
        raw = torch.load(REPO_ROOT / checkpoint, map_location='cpu')
        state = raw[args.param_key] if isinstance(raw, dict) and args.param_key in raw else raw
        strict = opt['network_g']['type'] != 'MaritimeLoRANet'
        net.load_state_dict(state, strict=strict)
        models[label] = net
        print(f'Loaded {label}: {checkpoint}')

    full_rows, crop_rows = [], []
    for path in paths:
        source = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if source is None:
            raise FileNotFoundError(path)
        h, w = source.shape[:2]
        x, y = max(0, (w - 300) // 2), max(0, (h - 300) // 2)
        panels = [panel(source, f'{path.stem} | Hazy input')]
        crops = [crop_panel(source, f'{path.stem} | 1:1 crop', x, y)]
        for label, net in models.items():
            output = infer(net, source, device)
            method_dir = args.output.parent / label
            method_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(method_dir / f'{path.stem}.png'), output)
            panels.append(panel(output, label))
            crops.append(crop_panel(output, f'{label} | 1:1', x, y))
        full_rows.append(np.concatenate(panels, axis=1))
        crop_rows.append(np.concatenate(crops, axis=1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), np.concatenate(full_rows, axis=0))
    crop_path = args.output.with_name(args.output.stem + '_native1to1.png')
    cv2.imwrite(str(crop_path), np.concatenate(crop_rows, axis=0))
    print(f'Saved {args.output} and {crop_path}')


if __name__ == '__main__':
    main()
