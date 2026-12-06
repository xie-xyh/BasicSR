"""Online Maritime Haze Synthesis Dataset for BasicSR (`DATASET_REGISTRY`).

Reads clean maritime GT images (`dataroot_gt`) paired with precomputed lossless
16-bit relative disparity maps (`dataroot_depth`, uint16 PNG from Depth-Anything-V2-Large),
optionally resizes proportionally via `resize_short_side_range` (preserving full
sky->horizon->sea geometry and keeping online synthesis at ~15-25 ms/img),
synthesizes a fresh physically-grounded wide-envelope hazy input on-the-fly using
`MaritimeHazeSynthesizer`, and applies synchronous random crop + horizontal flip.
"""
import os
import random
from os import path as osp

import cv2
import numpy as np
from torch.utils import data as data
from torchvision.transforms.functional import normalize

from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import get_root_logger, img2tensor
from basicsr.utils.registry import DATASET_REGISTRY

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


@DATASET_REGISTRY.register()
class OnlineMaritimeHazeDataset(data.Dataset):
    """Paired online-synthesized maritime dehazing dataset.

    Args:
        opt (dict): Config for train dataset. Supports:
            dataroot_gt (str): Root directory containing clean GT images (flat or nested `<src>/<fn>`).
            dataroot_depth (str): Root directory mirroring `dataroot_gt` with `<stem>.png` uint16 disparity maps.
            meta_info_file (str, optional): Relative paths under `dataroot_gt` (one per line).
            priors_json (str, optional): Path to `real_haze_priors.json` empirical airlight bank.
            synth_method (str): Method name passed to `MaritimeHazeSynthesizer.synthesize`.
                Default: `'M6_maritime_wide_online'`.
            synth_kwargs (dict, optional): Extra override dict passed into `MaritimeHazeSynthesizer`.
            resize_short_side_range (list[int], optional): `[s_min, s_max]` proportional resize before synthesis.
            gt_size (int | list[int], optional): Random crop size after full-frame synthesis.
            use_hflip (bool): Synchronous horizontal flip. Default: True.
            use_rot (bool): Synchronous 90-deg rotation (keep False for maritime horizon prior). Default: False.
            mean / std (list[float], optional): Tensor normalization.
            deterministic_eval (bool): If True during non-train phase, uses fixed `eval_seed + index`.
            eval_seed (int): Base seed when `deterministic_eval=True`. Default: 2026020.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.gt_folder = opt['dataroot_gt']
        self.depth_folder = opt['dataroot_depth']
        self.mean = opt.get('mean', None)
        self.std = opt.get('std', None)
        self.synth_method = opt.get('synth_method', 'M6_maritime_wide_online')
        self.synth_kwargs = dict(opt.get('synth_kwargs') or {})
        self.priors_json = opt.get('priors_json', None)
        self.deterministic_eval = bool(opt.get('deterministic_eval', True))
        self.eval_seed = int(opt.get('eval_seed', 2026020))
        self.max_synth_long_side = int(opt.get('max_synth_long_side', 1600))

        self.resize_short_side_range = opt.get('resize_short_side_range', None)
        if self.resize_short_side_range is not None:
            if (not isinstance(self.resize_short_side_range, (list, tuple))
                    or len(self.resize_short_side_range) != 2):
                raise ValueError(f'resize_short_side_range must be [min, max], got {self.resize_short_side_range}')
            s_lo, s_hi = int(self.resize_short_side_range[0]), int(self.resize_short_side_range[1])
            if s_lo <= 0 or s_hi < s_lo:
                raise ValueError(f'Invalid resize_short_side_range: {self.resize_short_side_range}')
            self.resize_short_side_range = (s_lo, s_hi)

        size = opt.get('gt_size', None)
        if opt.get('phase') == 'train' and isinstance(size, (tuple, list)) and size[0] != size[1] \
                and opt.get('use_rot', False):
            raise ValueError('Set use_rot=false for rectangular training crops.')

        # Collect paired (gt_path, depth_path) list
        self.items = []
        meta_file = opt.get('meta_info_file', None)
        if meta_file:
            with open(meta_file, 'r', encoding='utf-8') as f:
                rels = [ln.strip() for ln in f if ln.strip()]
        else:
            rels = []
            for dp, _, fns in os.walk(self.gt_folder):
                for fn in sorted(fns):
                    if osp.splitext(fn)[1].lower() in IMG_EXTS:
                        rels.append(osp.relpath(osp.join(dp, fn), self.gt_folder))
            rels.sort()

        missing_depth = 0
        for rel in rels:
            gt_p = osp.join(self.gt_folder, rel)
            stem = osp.splitext(rel)[0]
            dep_p = osp.join(self.depth_folder, f'{stem}.png')
            if not osp.exists(gt_p):
                raise FileNotFoundError(f'Missing GT image: {gt_p}')
            if not osp.exists(dep_p):
                missing_depth += 1
                continue
            self.items.append((rel, gt_p, dep_p))

        if missing_depth > 0:
            raise FileNotFoundError(
                f'OnlineMaritimeHazeDataset: {missing_depth}/{len(rels)} images missing depth PNG under {self.depth_folder}')
        if not self.items:
            raise RuntimeError(f'OnlineMaritimeHazeDataset found 0 valid GT+depth pairs under {self.gt_folder}')

        self.synthesizer = MaritimeHazeSynthesizer(priors_json_path=self.priors_json)
        self._worker_init_done = False

        logger = get_root_logger()
        logger.info(
            f'OnlineMaritimeHazeDataset [{opt.get("name", "train")}]: '
            f'{len(self.items)} GT+depth pairs, method={self.synth_method}, '
            f'resize_short={self.resize_short_side_range}, gt_size={size}, '
            f'airlight_bank={0 if self.synthesizer.airlight_bank is None else len(self.synthesizer.airlight_bank)}.'
        )

    def _ensure_worker_setup(self):
        if not self._worker_init_done:
            # Prevent OpenCV internal multithreading from oversubscribing DataLoader workers
            cv2.setNumThreads(1)
            self._worker_init_done = True

    def __getitem__(self, index):
        self._ensure_worker_setup()
        rel, gt_path, dep_path = self.items[index]

        bgr = cv2.imread(gt_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f'Failed to decode GT image: {gt_path}')
        gt_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        dep_raw = cv2.imread(dep_path, cv2.IMREAD_UNCHANGED)
        if dep_raw is None:
            raise RuntimeError(f'Failed to decode depth map: {dep_path}')
        if dep_raw.ndim == 3:
            dep_raw = dep_raw[:, :, 0]
        if dep_raw.dtype == np.uint16:
            disp_01 = dep_raw.astype(np.float32) / 65535.0
        else:
            disp_01 = dep_raw.astype(np.float32) / 255.0

        h_gt, w_gt = gt_rgb.shape[:2]
        if disp_01.shape[:2] != (h_gt, w_gt):
            disp_01 = cv2.resize(disp_01, (w_gt, h_gt), interpolation=cv2.INTER_LINEAR)

        phase = self.opt.get('phase', 'train')
        gt_size = self.opt.get('gt_size', None)
        scale = int(self.opt.get('scale', 1))

        # Proportional short-side resize BEFORE synthesis:
        # preserves full sky->horizon->sea layout while keeping synthesis fast (~15-25 ms/img).
        if phase == 'train' and self.resize_short_side_range is not None:
            s_lo, s_hi = self.resize_short_side_range
            target_short = random.randint(s_lo, s_hi)
            short_gt = min(h_gt, w_gt)
            if short_gt != target_short:
                ratio = float(target_short) / float(short_gt)
                if gt_size is not None:
                    patch_h, patch_w = (gt_size, gt_size) if isinstance(gt_size, int) else gt_size
                else:
                    patch_h, patch_w = 1, 1
                new_h = max(patch_h, int(round(h_gt * ratio)))
                new_w = max(patch_w, int(round(w_gt * ratio)))
                # Cap extreme panoramic long side to keep CPU latency bounded
                if max(new_h, new_w) > self.max_synth_long_side and min(new_h, new_w) > max(patch_h, patch_w):
                    cap_r = float(self.max_synth_long_side) / float(max(new_h, new_w))
                    ch_n = max(patch_h, int(round(new_h * cap_r)))
                    cw_n = max(patch_w, int(round(new_w * cap_r)))
                    if ch_n >= patch_h and cw_n >= patch_w:
                        new_h, new_w = ch_n, cw_n
                interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_CUBIC
                gt_rgb = cv2.resize(gt_rgb, (new_w, new_h), interpolation=interp)
                disp_01 = cv2.resize(disp_01, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Fresh OS-entropy RNG during training so DDP ranks & epochs never repeat identical fog
        if phase == 'train':
            seed = None
        else:
            seed = (self.eval_seed + index) if self.deterministic_eval else None

        lq_rgb, _ = self.synthesizer.synthesize(
            gt_rgb,
            disp_01,
            method=self.synth_method,
            seed=seed,
            defer_jpeg=False,
            custom_cfg=self.synth_kwargs if self.synth_kwargs else None,
        )

        img_gt = gt_rgb.astype(np.float32) / 255.0
        img_lq = lq_rgb.astype(np.float32) / 255.0

        if phase == 'train':
            if gt_size is not None:
                img_gt, img_lq = paired_random_crop(img_gt, img_lq, gt_size, scale, gt_path)
            img_gt, img_lq = augment(
                [img_gt, img_lq],
                bool(self.opt.get('use_hflip', True)),
                bool(self.opt.get('use_rot', False)),
            )

        # Already RGB float32 HWC in [0, 1] -> CHW tensor
        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=False, float32=True)

        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)

        return {'lq': img_lq, 'gt': img_gt, 'lq_path': gt_path, 'gt_path': gt_path}

    def __len__(self):
        return len(self.items)
