#!/usr/bin/env python3
"""Dual-GPU SigLIP-SO400M-384 multi-axis maritime curation & embedding scorer (V2).

Computes high-resolution (384x384) 1152-d L2 embeddings and 10 specialized semantic
defect/weather/authenticity axes across all resolution-eligible images from V1's
92,501-image raw pool (`MaritimeSourcePool/manifests/all_images_audit.csv`).

Supports sharded dual-GPU execution (`--num-shards 2 --shard-id 0/1`) and fast
diagnostic mode (`--probe-list`) for prompt calibration before full-pool scoring.
"""
import argparse
import csv
import os
import time
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoProcessor

# 10 targeted V2 axes addressing every defect category identified in V1 forensic audit
V2_PROMPT_AXES: Dict[str, Dict[str, List[str]]] = {
    'maritime': {
        'pos': [
            'an outdoor photograph of the ocean, sea, harbor, port, coastline, or wide river water surface',
            'a maritime view across water with horizon, shoreline, sea surface, or ships',
            'a natural photograph taken from a vessel or shore looking out over open water',
        ],
        'neg': [
            'an indoor room, office, warehouse, ship cabin interior, or enclosed drydock',
            'a top-down overhead satellite map or vertical aerial view',
            'an urban road, city street, park lawn, or dry land scene with cars and buildings and no water',
            'an extreme close-up of a metal wall, concrete pier, or ship hull filling the entire frame with no water or horizon',
            'a portrait photo or selfie of people standing close to the camera',
        ],
    },
    'center_watermark': {
        'pos': [
            'a stock photo covered with a semi-transparent watermark logo or text across the middle of the image',
            'a dreamstime or shutterstock preview photo with tiled diagonal watermarks over the subject',
            'a photograph with large copyright watermark text stamped across the center of the picture',
            'a commercial stock image with translucent watermark graphics and a download banner',
        ],
        'neg': [
            'a clean natural camera photograph with no watermark and no stock logo overlay',
            'an authentic unwatermarked real-world outdoor maritime photograph',
            'a clean photograph of ships and ocean without any translucent copyright overlay',
        ],
    },
    'lens_dirty_rain': {
        'pos': [
            'a photograph taken through a wet camera lens smeared with blurry water condensation and moisture haze blotches',
            'a camera lens covered with raindrops, water droplets, or smeared dirty streaks blurring part of the view',
            'a rainy outdoor scene with visible falling rain streaks and wet blurry water spots on the lens',
            'a foggy lens smear or cloudy smudge on camera glass making part of the image milky and blurry',
        ],
        'neg': [
            'a clean dry camera lens view with uniform natural optical sharpness and no water droplets or smudges',
            'a dry outdoor maritime photograph taken through a clean spotless camera lens',
            'natural atmospheric sea fog over distant water seen through a clean dry camera lens',
        ],
    },
    'synthetic_cgi_art': {
        'pos': [
            'a 3D computer graphics rendering, CGI ship, or video game screenshot',
            'a digital painting, fantasy artwork, or artistic illustration of a sailing ship or pirate ship',
            'a heavily photoshopped composite, double exposure, or dramatic artistic photo manipulation with fake vignette fog',
            'a cartoon, graphic illustration, or stylized digital art of a boat in mist',
        ],
        'neg': [
            'an authentic real-world documentary photograph captured by a physical camera',
            'a genuine candid real-life maritime camera photograph of real ships and water',
            'an unedited natural photograph of a real port, ocean, or coastal waterway',
        ],
    },
    'color_filter_cast': {
        'pos': [
            'a black and white monochrome photograph or vintage grayscale archival ship photo',
            'a sepia toned, heavily color-filtered, or vintage retro filtered photograph',
            'a photograph with a strong unnatural greenish, cyan, or magenta sensor color cast tint',
            'an over-processed photo with an artificial Instagram color filter or extreme split toning',
        ],
        'neg': [
            'a natural true-color daylight camera photograph with balanced realistic colors',
            'a realistic color photograph of the sea and sky with natural neutral white balance',
            'an authentic unedited real-world color photograph without artificial color filters',
        ],
    },
    'harsh_sun_glare': {
        'pos': [
            'a bright sunny maritime photo under harsh direct sunlight with dazzling sun glare and sparkling specular reflections on water',
            'a clear sunny day photograph with vivid deep blue sky, bright harsh sunlight, and strong dark shadows',
            'intense direct sunlight shining into the camera with lens flare and blinding bright highlights on the ocean',
        ],
        'neg': [
            'an overcast cloudy maritime photograph under soft neutral diffused daylight with pale grey sky',
            'a muted soft-light cloudy day at sea with even illumination and no harsh shadows or sun glare',
            'a calm foggy or overcast coastal view with gentle diffused light and matte water surface',
        ],
    },
    'night_dark': {
        'pos': [
            'a dark nighttime maritime photograph with black night sky and artificial lights',
            'a very dark late twilight, dusk, or heavily underexposed dark photograph',
        ],
        'neg': [
            'a bright daytime or overcast daylight outdoor maritime photograph',
            'a well-lit natural daylight view over water during the day',
        ],
    },
    'blur_lowq': {
        'pos': [
            'a blurry out-of-focus or motion-blurred low quality photograph',
            'a heavily compressed, pixelated, noisy, low-resolution surveillance video screenshot with severe artifacts',
            'a soft defocused degraded image lacking crisp details',
        ],
        'neg': [
            'a sharp crisp high-resolution photograph with clean fine details',
            'a clear well-focused high-quality real-world camera photograph',
        ],
    },
    'real_fog': {
        'pos': [
            'a genuine real-world maritime photograph with thick atmospheric sea fog and low visibility',
            'a real foggy harbor, coastline, or ocean scene heavily veiled in natural white or grey mist',
            'dense natural coastal fog or marine haze obscuring distant ships and shoreline',
        ],
        'neg': [
            'a crystal clear high-visibility maritime photograph with sharp distant coastline and horizon',
            'a clear haze-free overcast cloudy day over the sea with crisp sharp ships and clear air',
            'a clear open blue ocean and clear blue sky on a sunny day without any fog',
            'a clear beach and ocean view with sharp horizon and no atmospheric fog',
        ],
    },
    'synth_fog_fake': {
        'pos': [
            'an artificially fogged synthetic image with a flat uniform grey veil pasted digitally over a sunny clear ship photo',
            'a fake computer-generated haze overlay with unnatural uniform contrast flattening and sunlit shadows still visible',
            'a digitally edited ship photo with an artificial grey fog filter applied on top of clear water',
        ],
        'neg': [
            'a genuine real-world camera photograph of natural sea fog with authentic atmospheric depth and diffuse overcast lighting',
            'a real outdoor foggy sea photograph captured in authentic marine weather conditions',
        ],
    },
}

# Use max-over-prompts for multi-mode defect detection axes, mean-over-prompts for broad weather/scene axes
MAX_POOL_AXES = {'center_watermark', 'lens_dirty_rain', 'synthetic_cgi_art', 'color_filter_cast', 'blur_lowq'}


def is_eligible_v2(row: dict, min_side: int = 448, min_ar: float = 0.85, max_ar: float = 2.75) -> bool:
    if str(row.get('readable', '0')) != '1':
        return False
    try:
        ms = int(float(row.get('min_side') or 0))
        ar = float(row.get('aspect_ratio') or 0.0)
    except Exception:
        return False
    if ms < min_side or ar < min_ar or ar > max_ar:
        return False
    src = row.get('source', '')
    rel_l = row.get('rel_path', '').replace('\\', '/').lower()
    if src == 'multiaqua_sample' and ('stereo_front_left' in rel_l or 'polarization_camera' in rel_l):
        return False
    return True


class SiglipImageDataset(Dataset):
    def __init__(self, rows: List[dict], processor):
        self.rows = rows
        self.processor = processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        p = r['abs_path']
        try:
            bgr = cv2.imread(p)
            if bgr is None:
                return idx, 0, torch.zeros((3, 384, 384), dtype=torch.float32)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pv = self.processor(images=Image.fromarray(rgb), return_tensors='pt')['pixel_values'].squeeze(0)
            return idx, 1, pv
        except Exception:
            return idx, 0, torch.zeros((3, 384, 384), dtype=torch.float32)


def encode_axes_siglip(model, processor, device):
    encoded = {}
    with torch.no_grad():
        for axis, spec in V2_PROMPT_AXES.items():
            pos_inp = processor(text=spec['pos'], padding='max_length', truncation=True, return_tensors='pt').to(device)
            neg_inp = processor(text=spec['neg'], padding='max_length', truncation=True, return_tensors='pt').to(device)
            pos_f = F.normalize(model.get_text_features(**pos_inp).float(), dim=-1)  # [P, D]
            neg_f = F.normalize(model.get_text_features(**neg_inp).float(), dim=-1)  # [N, D]
            encoded[axis] = (pos_f, neg_f)
    return encoded


def score_axes_batch(img_f: torch.Tensor, encoded_axes: dict) -> Dict[str, np.ndarray]:
    """Compute both margin (pos - neg) and calibrated probability sigmoid(25 * margin)."""
    out = {}
    for axis, (pos_f, neg_f) in encoded_axes.items():
        s_pos_all = img_f @ pos_f.t()  # [B, P]
        s_neg_all = img_f @ neg_f.t()  # [B, N]
        if axis in MAX_POOL_AXES:
            s_pos = s_pos_all.max(dim=-1).values
            s_neg = s_neg_all.mean(dim=-1)
        else:
            s_pos = s_pos_all.mean(dim=-1)
            s_neg = s_neg_all.mean(dim=-1)
        margin = s_pos - s_neg
        prob = torch.sigmoid(25.0 * margin)
        out[f'v2_m_{axis}'] = margin.cpu().numpy()
        out[f'v2_p_{axis}'] = prob.cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v1-audit-csv', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/manifests/all_images_audit.csv')
    ap.add_argument('--model-dir', default='/home/xieyuhang/Learn/BasicSR/experiments/pretrained_models/siglip_so400m_384')
    ap.add_argument('--out-dir', default='/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool_V2/manifests/siglip_shards')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--num-shards', type=int, default=2)
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--probe-paths', nargs='*', default=None, help='Optional list of image paths for quick calibration probe')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    processor = AutoProcessor.from_pretrained(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir, torch_dtype=torch.float16).to(device).eval()
    encoded_axes = encode_axes_siglip(model, processor, device)

    if args.probe_paths:
        rows = [{'source': 'probe', 'rel_path': os.path.basename(p), 'abs_path': p} for p in args.probe_paths]
        ds = SiglipImageDataset(rows, processor)
        dl = DataLoader(ds, batch_size=min(32, len(rows)), shuffle=False, num_workers=2)
        with torch.no_grad():
            for idxs, oks, pvs in dl:
                with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                    feats = model.get_image_features(pixel_values=pvs.to(device))
                feats = F.normalize(feats.float(), dim=-1)
                scores = score_axes_batch(feats, encoded_axes)
                for k, gi in enumerate(idxs.tolist()):
                    name = os.path.basename(rows[gi]['abs_path'])
                    parts = [f'{ax[:6]}={scores[f"v2_p_{ax}"][k]:.2f}({scores[f"v2_m_{ax}"][k]:+.3f})' for ax in V2_PROMPT_AXES]
                    print(f'{name:36s} | ' + ' '.join(parts))
        return

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.v1_audit_csv, 'r', encoding='utf-8') as f:
        all_rows = list(csv.DictReader(f))
    elig = [r for r in all_rows if is_eligible_v2(r)]
    shard_rows = [r for i, r in enumerate(elig) if i % args.num_shards == args.shard_id]
    print(f'[siglip shard {args.shard_id}/{args.num_shards}] eligible={len(elig)}, shard={len(shard_rows)}', flush=True)

    ds = SiglipImageDataset(shard_rows, processor)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    axis_names = list(V2_PROMPT_AXES.keys())
    fieldnames = ['source', 'rel_path', 'abs_path', 'siglip_ok']
    for ax in axis_names:
        fieldnames.extend([f'v2_p_{ax}', f'v2_m_{ax}'])

    out_rows = []
    embs = []
    done = 0
    with torch.no_grad():
        for idxs, oks, pvs in dl:
            pvs = pvs.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
                feats = model.get_image_features(pixel_values=pvs)
            feats = F.normalize(feats.float(), dim=-1)
            scores = score_axes_batch(feats, encoded_axes)
            feats_fp16 = feats.cpu().numpy().astype(np.float16)

            for k, gi in enumerate(idxs.tolist()):
                r = shard_rows[gi]
                ok = int(oks[k].item())
                rec = {
                    'source': r['source'],
                    'rel_path': r['rel_path'],
                    'abs_path': r['abs_path'],
                    'siglip_ok': ok,
                }
                for ax in axis_names:
                    rec[f'v2_p_{ax}'] = round(float(scores[f'v2_p_{ax}'][k]), 4) if ok else -1.0
                    rec[f'v2_m_{ax}'] = round(float(scores[f'v2_m_{ax}'][k]), 4) if ok else 0.0
                out_rows.append(rec)
            embs.append(feats_fp16)
            done += len(idxs)
            if done % 2048 < args.batch_size or done == len(shard_rows):
                dt = time.time() - t0
                rate = done / max(dt, 1e-6)
                eta = (len(shard_rows) - done) / max(rate, 1e-6) / 60.0
                print(f'[siglip s{args.shard_id}] {done}/{len(shard_rows)} ({100*done/len(shard_rows):.1f}%) | {rate:.1f} img/s | ETA {eta:.1f}m', flush=True)

    csv_path = os.path.join(args.out_dir, f'siglip_s{args.shard_id}of{args.num_shards}.csv')
    emb_path = os.path.join(args.out_dir, f'siglip_s{args.shard_id}of{args.num_shards}_emb.npy')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)
    np.save(emb_path, np.concatenate(embs, axis=0))
    print(f'[siglip s{args.shard_id}] DONE {len(out_rows)} rows -> {csv_path} ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
