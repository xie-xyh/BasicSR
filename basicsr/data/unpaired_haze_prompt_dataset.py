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


@DATASET_REGISTRY.register()
class UnpairedHazePromptDataset(data.Dataset):
    """Independent hazy/clean image pools for CLIP-LiT prompt initialization."""

    IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        if opt['io_backend']['type'] != 'disk':
            raise ValueError('UnpairedHazePromptDataset supports disk backend only.')
        self.resize_size = opt.get('resize_size', 256)
        self.clip_size = opt.get('clip_size', 224)
        self.mean = opt.get('mean', [0.48145466, 0.4578275, 0.40821073])
        self.std = opt.get('std', [0.26862954, 0.26130258, 0.27577711])
        self.use_hflip = opt.get('use_hflip', True)
        self.use_rot = opt.get('use_rot', True)
        self.use_zoom = opt.get('use_zoom', True)

        hazy_paths = self._split_paths(opt['dataroot_lq'], 0)
        clean_paths = self._split_paths(opt['dataroot_gt'], 1)
        if not hazy_paths or not clean_paths:
            raise RuntimeError(f'Empty hazy/clean pool: {len(hazy_paths)}/{len(clean_paths)}.')

        phase = opt['phase']
        if phase == 'train' and opt.get('balance_classes', True):
            pool_size = max(len(hazy_paths), len(clean_paths))
            hazy_paths = [hazy_paths[i % len(hazy_paths)] for i in range(pool_size)]
            clean_paths = [clean_paths[i % len(clean_paths)] for i in range(pool_size)]
        self.samples = [(path, 0) for path in hazy_paths] + [(path, 1) for path in clean_paths]
        if phase == 'train':
            random.Random(opt.get('split_seed', 0) + 1).shuffle(self.samples)

        logger = get_root_logger()
        logger.info(f'Unpaired prompt data ({phase}): {len(hazy_paths)} hazy and {len(clean_paths)} clean samples; '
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
            random.Random(self.opt.get('split_seed', 0) + class_offset).shuffle(paths)
            num_val = max(1, int(len(paths) * val_ratio))
            if num_val >= len(paths):
                raise ValueError(f'Validation split leaves no training images in {root}.')
            paths = paths[:num_val] if self.opt['phase'] in ('val', 'test') else paths[num_val:]
        return paths

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert('RGB').resize((self.resize_size, self.resize_size), Image.Resampling.LANCZOS)
            image = np.array(image)
        if self.opt['phase'] == 'train':
            image = _augment(image, self.use_hflip, self.use_rot, self.use_zoom)
        tensor = torch.from_numpy(np.ascontiguousarray(image)).float().permute(2, 0, 1) / 255.0
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(self.clip_size, self.clip_size),
            mode='bilinear',
            align_corners=False,
            antialias=True).squeeze(0)
        normalize(tensor, self.mean, self.std, inplace=True)
        return {'lq': tensor, 'label': torch.tensor(label, dtype=torch.long), 'lq_path': path}

    def __len__(self):
        return len(self.samples)
