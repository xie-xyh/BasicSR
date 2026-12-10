"""UnpairedRealDehazeDataset (017): Unpaired real hazy + optional real clean & synthetic replay.

Supports three clean data streams in a single DataLoader sample:
1. Primary stream (`lq`): leak-free real hazy maritime images (e.g. `datasets/OWI/train`
   or `datasets/OWH/Unpaired/train/hazy` with optional `exclude_file`).
2. Optional aligned pseudo-clear target (`gt`): same-stem images from `dataroot_gt`,
   cropped and flipped together with `lq` for supervised teacher-student adaptation.
3. Optional unpaired real clear reference (`clean_ref`): randomly sampled from
   `datasets/OWH/Unpaired/train/clean` for unpaired Natural Scene Statistics /
   VGG distribution / CLIP clean-centroid alignment.
4. Optional synthetic paired replay (`syn_lq`, `syn_gt`): randomly sampled from
   OWH screened synthetic training manifest for CoA / BiProLoRA style dual-domain
   anti-forgetting stabilization.

All streams default to maritime-preserving augmentation (`use_hflip=True`, `use_rot=False`).
"""
from os import path as osp

import cv2
import numpy as np
from torch.utils import data as data

from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient, imfrombytes, img2tensor, scandir
from basicsr.utils.registry import DATASET_REGISTRY


def _random_crop_img(img: np.ndarray, crop_size: int, smart_trials: int = 1) -> np.ndarray:
    h, w = img.shape[:2]
    if min(h, w) < crop_size:
        scale = crop_size / float(min(h, w))
        img = cv2.resize(
            img,
            (int(np.ceil(w * scale)), int(np.ceil(h * scale))),
            interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    if smart_trials <= 1 or (h == crop_size and w == crop_size):
        top = np.random.randint(0, h - crop_size + 1)
        left = np.random.randint(0, w - crop_size + 1)
        return img[top:top + crop_size, left:left + crop_size]
    best_crop, best_sc = None, -1.0
    for _ in range(int(smart_trials)):
        top = np.random.randint(0, h - crop_size + 1)
        left = np.random.randint(0, w - crop_size + 1)
        c = img[top:top + crop_size, left:left + crop_size]
        # Fast strided gradient variance avoids 100% blank flat-sky crops
        sub = c[::8, ::8].mean(axis=2)
        sc = float(np.abs(sub[1:, :] - sub[:-1, :]).mean() + np.abs(sub[:, 1:] - sub[:, :-1]).mean() + 0.5 * sub.std())
        if sc > best_sc:
            best_sc, best_crop = sc, c
    return best_crop


@DATASET_REGISTRY.register()
class UnpairedRealDehazeDataset(data.Dataset):
    """Unpaired real hazy dataset with optional real-clean and synthetic replay streams."""

    def __init__(self, opt):
        super().__init__()
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
        self._cv2_locked = False
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = dict(opt['io_backend'])
        self.crop_size = int(opt.get('crop_size', 256))
        self.smart_crop_trials = int(opt.get('smart_crop_trials', 1))
        self.use_hflip = bool(opt.get('use_hflip', True))
        self.use_rot = bool(opt.get('use_rot', False))  # maritime default: keep horizon upright

        # 1. Primary real hazy pool (supports optional meta_info_file for nested subdirs & max_long_side)
        self.lq_folder = opt['dataroot_lq']
        self.max_long_side = int(opt['max_long_side']) if opt.get('max_long_side') else 0
        exclude = set()
        exclude_file = opt.get('exclude_file')
        if exclude_file and osp.isfile(exclude_file):
            with open(exclude_file, 'r') as fin:
                exclude = {line.strip() for line in fin if line.strip()}
        lq_meta = opt.get('meta_info_file')
        if lq_meta:
            raw_paths = []
            with open(lq_meta, 'r', encoding='utf-8') as fin:
                for line in fin:
                    rel = line.strip()
                    if not rel:
                        continue
                    fp = osp.join(self.lq_folder, rel)
                    if not osp.isfile(fp):
                        fp = osp.join(self.lq_folder, rel.split()[0])
                    if not osp.isfile(fp):
                        raise FileNotFoundError(f'Missing lq listed in {lq_meta}: {fp}')
                    raw_paths.append(fp)
        else:
            recursive = bool(opt.get('recursive', False))
            raw_paths = sorted(list(scandir(self.lq_folder, recursive=recursive, full_path=True)))
        self.lq_paths = [
            fp for fp in raw_paths
            if osp.basename(fp) not in exclude
        ]
        if not self.lq_paths:
            raise RuntimeError(f'No hazy images found in {self.lq_folder}.')

        self.gt_folder = opt.get('dataroot_gt')
        self.gt_paths = {}
        if self.gt_folder:
            for path in sorted(list(scandir(self.gt_folder, full_path=True))):
                self.gt_paths[osp.splitext(osp.basename(path))[0]] = path

        # 2. Optional aligned pseudo-clear target pool
        self.gt_folder = opt.get('dataroot_gt')
        self.gt_paths = {}
        if self.gt_folder:
            for path in sorted(list(scandir(self.gt_folder, full_path=True))):
                self.gt_paths[osp.splitext(osp.basename(path))[0]] = path

        # 3. Optional unpaired real clear pool (e.g. datasets/OWH/Unpaired/train/clean)
        self.clean_folder = opt.get('dataroot_clean')
        if self.clean_folder:
            self.clean_paths = sorted(list(scandir(self.clean_folder, full_path=True)))
            if not self.clean_paths:
                raise RuntimeError(f'No clean images found in {self.clean_folder}.')
        else:
            self.clean_paths = []

        # 4. Optional synthetic paired replay pool (CoA / BiProLoRA dual-domain anchor)
        self.syn_lq_folder = opt.get('dataroot_syn_lq')
        self.syn_gt_folder = opt.get('dataroot_syn_gt')
        self.syn_pairs = []
        if self.syn_lq_folder and self.syn_gt_folder:
            meta_file = opt.get('syn_meta_info_file')
            if meta_file:
                with open(meta_file, 'r') as fin:
                    rel_names = [line.strip().split()[0] for line in fin if line.strip()]
            else:
                rel_names = sorted(list(scandir(self.syn_gt_folder, full_path=False)))
            for rel in rel_names:
                lp = osp.join(self.syn_lq_folder, rel)
                gp = osp.join(self.syn_gt_folder, rel)
                if osp.isfile(lp) and osp.isfile(gp):
                    self.syn_pairs.append((lp, gp))
            if not self.syn_pairs:
                raise RuntimeError('Synthetic replay paths configured, but 0 valid pairs found.')

        # 5. Optional online synthetic replay dataset (e.g. OnlineMaritimeHazeDataset M6_online)
        self.syn_online_ds = None
        syn_online_opt = opt.get('syn_online_opt')
        if syn_online_opt:
            sub_opt = dict(syn_online_opt)
            sub_opt.setdefault('gt_size', self.crop_size)
            sub_opt.setdefault('use_hflip', self.use_hflip)
            sub_opt.setdefault('use_rot', self.use_rot)
            sub_opt.setdefault('phase', opt.get('phase', 'train'))
            sub_type = sub_opt['type']
            self.syn_online_ds = DATASET_REGISTRY.get(sub_type)(sub_opt)

    def _get_client(self):
        if self.file_client is None:
            io_opt = dict(self.io_backend_opt)
            self.file_client = FileClient(io_opt.pop('type'), **io_opt)
        return self.file_client

    def __getitem__(self, index):
        if not self._cv2_locked:
            cv2.setNumThreads(0)
            cv2.ocl.setUseOpenCL(False)
            self._cv2_locked = True
        client = self._get_client()

        # Primary real hazy crop, optionally aligned with a teacher-generated clear target
        lq_path = self.lq_paths[index % len(self.lq_paths)]
        img_lq = imfrombytes(client.get(lq_path, 'lq'), float32=True)
        sample = {'lq_path': lq_path}
        if self.gt_folder:
            stem = osp.splitext(osp.basename(lq_path))[0]
            if stem not in self.gt_paths:
                raise KeyError(f'No pseudo-GT target for {lq_path}')
            gt_path = self.gt_paths[stem]
            img_gt = imfrombytes(client.get(gt_path, 'gt'), float32=True)
            if img_gt.shape != img_lq.shape:
                raise ValueError(f'Pseudo pair size mismatch: {lq_path} vs {gt_path}')
            img_gt, img_lq = paired_random_crop(img_gt, img_lq, self.crop_size, 1, gt_path)
            img_gt, img_lq = augment([img_gt, img_lq], self.use_hflip, self.use_rot)
            sample['gt'] = img2tensor(img_gt, bgr2rgb=True, float32=True)
            sample['gt_path'] = gt_path
        else:
            if self.max_long_side > 0 and max(img_lq.shape[:2]) > self.max_long_side:
                ih, iw = img_lq.shape[:2]
                sc = self.max_long_side / float(max(ih, iw))
                img_lq = cv2.resize(
                    img_lq,
                    (max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))),
                    interpolation=cv2.INTER_AREA)
            img_lq = _random_crop_img(img_lq, self.crop_size, smart_trials=self.smart_crop_trials)
            img_lq = augment(img_lq, self.use_hflip, self.use_rot)
        sample['lq'] = img2tensor(img_lq, bgr2rgb=True, float32=True)

        # Optional unpaired real clean crop
        if self.clean_paths:
            c_idx = np.random.randint(0, len(self.clean_paths))
            clean_path = self.clean_paths[c_idx]
            img_clean = imfrombytes(client.get(clean_path, 'clean'), float32=True)
            img_clean = _random_crop_img(img_clean, self.crop_size)
            img_clean = augment(img_clean, self.use_hflip, self.use_rot)
            sample['clean_ref'] = img2tensor(img_clean, bgr2rgb=True, float32=True)

        # Optional online synthetic paired crop (same-distribution M6 replay)
        if self.syn_online_ds is not None:
            s_idx = np.random.randint(0, len(self.syn_online_ds))
            s_item = self.syn_online_ds[s_idx]
            sample['syn_lq'] = s_item['lq']
            sample['syn_gt'] = s_item['gt']
        # Optional offline synthetic paired crop
        elif self.syn_pairs:
            s_idx = np.random.randint(0, len(self.syn_pairs))
            sl_path, sg_path = self.syn_pairs[s_idx]
            s_lq = imfrombytes(client.get(sl_path, 'syn_lq'), float32=True)
            s_gt = imfrombytes(client.get(sg_path, 'syn_gt'), float32=True)
            # Ensure both are >= crop_size
            h, w = min(s_lq.shape[0], s_gt.shape[0]), min(s_lq.shape[1], s_gt.shape[1])
            s_lq, s_gt = s_lq[:h, :w], s_gt[:h, :w]
            if min(h, w) < self.crop_size:
                scale = self.crop_size / float(min(h, w))
                nh, nw = int(np.ceil(h * scale)), int(np.ceil(w * scale))
                s_lq = cv2.resize(s_lq, (nw, nh), interpolation=cv2.INTER_CUBIC)
                s_gt = cv2.resize(s_gt, (nw, nh), interpolation=cv2.INTER_CUBIC)
            s_gt, s_lq = paired_random_crop(s_gt, s_lq, self.crop_size, 1, sg_path)
            s_gt, s_lq = augment([s_gt, s_lq], self.use_hflip, self.use_rot)
            t_gt, t_lq = img2tensor([s_gt, s_lq], bgr2rgb=True, float32=True)
            sample['syn_lq'] = t_lq
            sample['syn_gt'] = t_gt

        return sample

    def __len__(self):
        return len(self.lq_paths)
