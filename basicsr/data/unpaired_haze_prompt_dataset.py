import random
from os import path as osp

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils import data
from torchvision.transforms.functional import normalize

from basicsr.utils import get_root_logger, scandir
from basicsr.utils.registry import DATASET_REGISTRY


def _zoom(image, scale_x, scale_y):
    h, w = image.shape[:2]
    center_x, center_y = w / 2 + 0.5, h / 2 + 0.5
    offset = np.array([[1, 0, center_x], [0, 1, center_y], [0, 0, 1]], dtype=np.float32)
    reset = np.array([[1, 0, -center_x], [0, 1, -center_y], [0, 0, 1]], dtype=np.float32)
    zoom = np.array([[scale_x, 0, 0], [0, scale_y, 0], [0, 0, 1]], dtype=np.float32)
    matrix = offset @ zoom @ reset
    return cv2.warpAffine(image, matrix[:2], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _augment(image, use_hflip, use_rot, use_zoom):
    if use_hflip and random.random() < 0.5:
        image = cv2.flip(image, 1)
    if use_rot and random.random() < 0.5:
        image = cv2.flip(image, 0)
    if use_rot and random.random() < 0.5:
        image = image.transpose(1, 0, 2)
    if use_zoom and random.random() < 0.3:
        scale_x, scale_y = np.random.uniform(0.5, 1.5, 2)
        image = _zoom(image, scale_x, scale_y)
    if use_rot and random.random() < 0.3:
        angle = random.uniform(-90, 90)
        h, w = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return image


def _synthesize_artifact(image_uint8: np.ndarray, rng: np.random.RandomState,
                         exclude_contrast: bool = False) -> np.ndarray:
    """Synthesize realistic Wave-1/2/3 dehazing failure artifacts on a clean/hazy image.

    Targets exact failure modes diagnosed in 017:
      1. Sandpaper colored & luma grain noise (MSCN_NSS / VGG_style failure)
      2. ViT-B/32 adversarial neon orange/blue blobs in sky/water (017a failure)
      3. Chromatic cast / muddy cyan-green-yellow mottling & cyan-blue tint (017b/c/j failure)
      4. Over-darkening / harsh contrast crush (optional; excluded when exclude_contrast=True
         so genuine physical haze removal is NEVER misclassified as an artifact!)
    """
    img = image_uint8.astype(np.float32) / 255.0
    h, w, _ = img.shape
    pool = ['grain', 'blobs', 'cast'] if exclude_contrast else ['grain', 'blobs', 'cast', 'crush']
    modes = rng.choice(pool, size=int(rng.choice([1, 2], p=[0.6, 0.4])), replace=False)

    for mode in modes:
        if mode == 'grain':
            # Colored + luminance sandpaper grain
            sigma_luma = float(rng.uniform(0.03, 0.085))
            sigma_chroma = float(rng.uniform(0.015, 0.05))
            noise_l = rng.normal(0.0, sigma_luma, (h, w, 1)).astype(np.float32)
            noise_c = rng.normal(0.0, sigma_chroma, (h, w, 3)).astype(np.float32)
            # Optionally coarser 2x grain mimicking 1/2-scale decoder artifacts
            if rng.rand() < 0.45:
                small = rng.normal(0.0, sigma_luma * 1.1, (max(4, h // 2), max(4, w // 2), 3)).astype(np.float32)
                noise_c = noise_c + cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            img = img + noise_l + noise_c
        elif mode == 'blobs':
            # Neon orange/red/blue adversarial blobs on smooth regions
            n_blobs = int(rng.randint(3, 12))
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            for _ in range(n_blobs):
                cy = float(rng.uniform(0.05 * h, 0.85 * h))
                cx = float(rng.uniform(0.05 * w, 0.95 * w))
                rad = float(rng.uniform(0.03 * min(h, w), 0.12 * min(h, w)))
                mask = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * rad * rad))[..., None]
                palette = (
                    (0.95, 0.35, 0.05),
                    (0.10, 0.45, 0.95),
                    (0.85, 0.80, 0.15),
                    (0.15, 0.75, 0.65),
                )
                color = np.array(palette[int(rng.randint(0, len(palette)))], dtype=np.float32).reshape(1, 1, 3)
                alpha = float(rng.uniform(0.35, 0.85))
                img = img * (1.0 - alpha * mask) + color * (alpha * mask)
        elif mode == 'cast':
            # Spatially mottled or uniform cyan/blue/muddy-yellow tint (also targets Wave-3A -R/+G/+B cast)
            low_noise = rng.normal(0.0, 1.0, (6, 8, 3)).astype(np.float32)
            mottle = cv2.resize(low_noise, (w, h), interpolation=cv2.INTER_CUBIC)
            if rng.rand() < 0.5:
                # Cool cyan-blue shortcut cast
                shift = np.array([rng.uniform(-0.14, -0.02), rng.uniform(0.01, 0.08), rng.uniform(0.03, 0.16)],
                                 dtype=np.float32).reshape(1, 1, 3)
                mottle_scale = float(rng.uniform(0.0, 0.04))
            else:
                shift = np.array([rng.uniform(-0.18, 0.08), rng.uniform(-0.08, 0.12), rng.uniform(-0.08, 0.22)],
                                 dtype=np.float32).reshape(1, 1, 3)
                mottle_scale = 0.07
            img = img + shift + mottle_scale * mottle
        elif mode == 'crush':
            # Over-darkened / over-saturated contrast crush
            gain = float(rng.uniform(1.35, 2.0))
            bias = float(rng.uniform(-0.35, -0.15))
            img = img * gain + bias

    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


@DATASET_REGISTRY.register()
class UnpairedHazePromptDataset(data.Dataset):
    """Independent hazy/clean(/artifact) image pools for CLIP prompt learning."""

    IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        if opt['io_backend']['type'] != 'disk':
            raise ValueError('UnpairedHazePromptDataset supports disk backend only.')
        self.resize_size = int(opt.get('resize_size', 256))
        self.clip_size = int(opt.get('clip_size', 224))
        self.crop_size = int(opt.get('crop_size', 0))  # 0 = full image (016a); >0 = aligned crop (e.g. 480)
        self.interp_mode = str(opt.get('interp_mode', 'bilinear'))
        self.mean = opt.get('mean', [0.48145466, 0.4578275, 0.40821073])
        self.std = opt.get('std', [0.26862954, 0.26130258, 0.27577711])
        self.use_hflip = bool(opt.get('use_hflip', True))
        self.use_rot = bool(opt.get('use_rot', True))
        self.use_zoom = bool(opt.get('use_zoom', True))
        self.enable_artifact_class = bool(opt.get('enable_artifact_class', False))
        self.artifact_exclude_contrast = bool(opt.get('artifact_exclude_contrast', False))
        self.artifact_from_both = bool(opt.get('artifact_from_both', False))
        self.paired_scene_split = bool(opt.get('paired_scene_split', False))
        self.split_seed = int(opt.get('split_seed', 0))

        if self.paired_scene_split:
            hazy_paths, clean_paths = self._split_paired_scenes(opt['dataroot_lq'], opt['dataroot_gt'])
        else:
            hazy_paths = self._split_paths(opt['dataroot_lq'], 0)
            clean_paths = self._split_paths(opt['dataroot_gt'], 1)
        if not hazy_paths or not clean_paths:
            raise RuntimeError(f'Empty hazy/clean pool: {len(hazy_paths)}/{len(clean_paths)}.')

        if self.enable_artifact_class:
            if self.artifact_from_both:
                # Half from clean, half from hazy so artifact class is orthogonal to haze density
                n_half = max(1, len(clean_paths) // 2)
                artifact_paths = list(clean_paths[:n_half]) + list(hazy_paths[:len(clean_paths) - n_half])
            else:
                artifact_paths = list(clean_paths)
        else:
            artifact_paths = []

        phase = opt['phase']
        if phase == 'train' and opt.get('balance_classes', True):
            pool_size = max(len(hazy_paths), len(clean_paths))
            hazy_paths = [hazy_paths[i % len(hazy_paths)] for i in range(pool_size)]
            clean_paths = [clean_paths[i % len(clean_paths)] for i in range(pool_size)]
            if self.enable_artifact_class:
                artifact_paths = [artifact_paths[i % len(artifact_paths)] for i in range(pool_size)]

        self.samples = [(path, 0) for path in hazy_paths] + [(path, 1) for path in clean_paths]
        if self.enable_artifact_class:
            self.samples += [(path, 2) for path in artifact_paths]

        if phase == 'train':
            random.Random(self.split_seed + 1).shuffle(self.samples)

        logger = get_root_logger()
        art_msg = f', {len(artifact_paths)} artifact' if self.enable_artifact_class else ''
        logger.info(
            f'Unpaired prompt data ({phase}): {len(hazy_paths)} hazy, {len(clean_paths)} clean{art_msg} '
            f'[crop={self.crop_size}, interp={self.interp_mode}, use_rot={self.use_rot}]; '
            'paths are sampled independently and never paired by filename.')

    @staticmethod
    def _list_images(root):
        return sorted(
            path for path in scandir(root, recursive=True, full_path=True)
            if path.lower().endswith(UnpairedHazePromptDataset.IMAGE_EXTENSIONS))

    def _split_paths(self, root, class_offset):
        paths = self._list_images(root)
        val_ratio = self.opt.get('val_ratio', 0)
        if not 0 <= val_ratio < 1:
            raise ValueError('val_ratio must be in [0, 1).')
        if val_ratio > 0:
            random.Random(self.split_seed + class_offset).shuffle(paths)
            num_val = max(1, int(len(paths) * val_ratio))
            if num_val >= len(paths):
                raise ValueError(f'Validation split leaves no training images in {root}.')
            paths = paths[:num_val] if self.opt['phase'] in ('val', 'test') else paths[num_val:]
        return paths

    def _split_paired_scenes(self, root_lq, root_gt):
        """Match hazy/clean by relative path and split identically by scene to eliminate dataset/camera shortcuts."""
        lq_all = self._list_images(root_lq)
        gt_all = self._list_images(root_gt)
        gt_map = {osp.relpath(p, root_gt): p for p in gt_all}
        pairs = []
        for lp in lq_all:
            rel = osp.relpath(lp, root_lq)
            gp = gt_map.get(rel)
            if gp is not None:
                pairs.append((lp, gp))
        if not pairs:
            raise RuntimeError(f'paired_scene_split found 0 matching files between {root_lq} and {root_gt}.')
        random.Random(self.split_seed).shuffle(pairs)
        max_pairs = int(self.opt.get('max_pairs', 0))
        if max_pairs > 0 and len(pairs) > max_pairs:
            pairs = pairs[:max_pairs]
        val_ratio = self.opt.get('val_ratio', 0)
        if val_ratio > 0:
            num_val = max(1, int(len(pairs) * val_ratio))
            pairs = pairs[:num_val] if self.opt['phase'] in ('val', 'test') else pairs[num_val:]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def __getitem__(self, index):
        path, label = self.samples[index]
        is_train = (self.opt['phase'] == 'train')
        with Image.open(path) as pil_img:
            pil_img = pil_img.convert('RGB')
            if self.crop_size > 0:
                image = np.array(pil_img)
                h, w = image.shape[:2]
                c = min(self.crop_size, h, w)
                if is_train:
                    top = random.randint(0, h - c)
                    left = random.randint(0, w - c)
                else:
                    top = (h - c) // 2
                    left = (w - c) // 2
                image = image[top:top + c, left:left + c]
            else:
                if self.resize_size > 0:
                    pil_img = pil_img.resize((self.resize_size, self.resize_size), Image.Resampling.LANCZOS)
                image = np.array(pil_img)

        if label == 2:
            # Deterministic corruption during val; stochastic during train
            rng = np.random.RandomState(None if is_train else (self.split_seed * 10000 + index))
            image = _synthesize_artifact(image, rng, exclude_contrast=self.artifact_exclude_contrast)

        if is_train:
            image = _augment(image, self.use_hflip, self.use_rot, self.use_zoom)

        tensor = torch.from_numpy(np.ascontiguousarray(image)).float().permute(2, 0, 1) / 255.0
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(self.clip_size, self.clip_size),
            mode=self.interp_mode,
            align_corners=False,
            antialias=True).squeeze(0).clamp_(0.0, 1.0)
        normalize(tensor, self.mean, self.std, inplace=True)
        return {'lq': tensor, 'label': torch.tensor(label, dtype=torch.long), 'lq_path': path}

    def __len__(self):
        return len(self.samples)
