"""Generate aligned pseudo-clear targets with the official BiLaLoRA Base teacher only."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import Compose, Normalize, ToTensor
from tqdm import tqdm

BILALORA_ROOT = Path('/home/xieyuhang/Learn/BiLaLoRA')
REPO_ROOT = Path(__file__).resolve().parents[3]
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_teacher(path, device):
    sys.path.insert(0, str(BILALORA_ROOT))
    from DEAmodel import Backbonecs

    state = torch.load(path, map_location='cpu')
    if next(iter(state)).startswith('module.'):
        state = {key.replace('module.', '', 1): value for key, value in state.items()}
    model = Backbonecs()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def forward(model, image, device, transform):
    tensor = transform(image).unsqueeze(0).to(device)
    height, width = tensor.shape[-2:]
    pad_h = (4 - height % 4) % 4
    pad_w = (4 - width % 4) % 4
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode='reflect')
    output = model(tensor)
    if isinstance(output, tuple):
        output = output[0]
    output = output[:, :, :height, :width].clamp(0, 1)
    array = (output[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array, mode='RGB')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=Path, default=REPO_ROOT / 'datasets/OWI/train')
    parser.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'datasets/OWI/pseudo_bila_base')
    parser.add_argument('--base-checkpoint', type=Path, default=BILALORA_ROOT / 'weight/Base.pth')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else
                          'cpu' if args.device == 'auto' else args.device)
    paths = sorted(path for path in args.input_dir.iterdir()
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTS)
    if args.limit > 0:
        paths = paths[:args.limit]
    if not paths:
        raise FileNotFoundError(args.input_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_teacher(args.base_checkpoint, device)
    transform = Compose([
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073),
                  (0.26862954, 0.26130258, 0.27577711)),
    ])
    skipped = 0
    written = 0
    with torch.inference_mode():
        for path in tqdm(paths, desc='BiLaLoRA Base pseudo targets'):
            output_path = args.output_dir / f'{path.stem}.png'
            if output_path.is_file() and not args.overwrite:
                skipped += 1
                continue
            with Image.open(path) as source:
                image = source.convert('RGB')
            output = forward(model, image, device, transform)
            if output.size != image.size:
                raise RuntimeError(f'Size mismatch: {path}')
            output.save(output_path, compress_level=3)
            written += 1

    metadata = {
        'teacher': 'Official BiLaLoRA Base only; LoRA.pth is intentionally unused',
        'input_dir': str(args.input_dir),
        'output_dir': str(args.output_dir),
        'base_checkpoint': str(args.base_checkpoint),
        'base_checkpoint_sha256': sha256(args.base_checkpoint),
        'device': str(device),
        'image_count': len(paths),
        'written': written,
        'skipped': skipped,
        'normalization': {
            'mean': [0.48145466, 0.4578275, 0.40821073],
            'std': [0.26862954, 0.26130258, 0.27577711],
        },
        'spatial_preprocessing': 'reflect-pad to multiple of 4, crop to original size',
        'output_format': 'native-resolution lossless RGB PNG',
    }
    metadata_path = args.output_dir.parent / f'{args.output_dir.name}_metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
