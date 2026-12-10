import os
import random

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils import data as data

from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer
from basicsr.utils import get_root_logger
from basicsr.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class OnlineMaritimeHazePromptDataset(data.Dataset):
    """Shortcut-free 2-class same-scene online M6.1 dataset for CLIP CoOp prompt learning.

    Every scene in `gt_folder` (e.g. MaritimeHazeV2/synthetic/train: 4,635 diverse maritime
    scenes covering both sunny and overcast grey skies) appears symmetrically as:
      - label 0 (hazy):  M6.1 genuine sea fog (`regime_probs` over light/moderate/dense/heavy)
      - label 1 (clear): exact same scene with `is_identity=1` and IDENTICAL post-ISP noise/JPEG.

    Camera, lens, weather, overcast sky, and JPEG/noise confounders cancel out mathematically,
    so the 2-class prompt can ONLY learn true atmospheric haze vs clear visibility.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.phase = str(opt.get('phase', 'train'))
        self.gt_folder = os.path.expanduser(opt['dataroot_gt'])
        self.depth_folder = os.path.expanduser(opt['dataroot_depth'])
        self.meta_info_file = os.path.expanduser(opt['meta_info_file'])
        self.priors_json = os.path.expanduser(opt['priors_json']) if opt.get('priors_json') else None

        self.synth_method = str(opt.get('synth_method', 'M6_1_maritime_clean_online'))
        self.hazy_synth_kwargs = dict(opt.get('hazy_synth_kwargs') or {})
        self.clear_synth_kwargs = dict(opt.get('clear_synth_kwargs') or self.hazy_synth_kwargs)
        self.clear_synth_kwargs['identity_prob'] = 100

        self.resize_short_side_range = opt.get('resize_short_side_range', [512, 768])
        self.max_synth_long_side = int(opt.get('max_synth_long_side', 1600))
        self.crop_size = int(opt.get('crop_size', 480))
        self.clip_size = int(opt.get('clip_size', 224))
        self.use_hflip = bool(opt.get('use_hflip', True))
        self.eval_seed = int(opt.get('eval_seed', 20261210))
        self.real_hazy_mix_prob = float(opt.get('real_hazy_mix_prob', 0.0))
        self.real_hazy_paths = []
        if self.phase == 'train' and self.real_hazy_mix_prob > 0.0 and opt.get('real_hazy_root'):
            rh_root = os.path.expanduser(opt['real_hazy_root'])
            rh_meta = os.path.expanduser(opt['real_hazy_meta']) if opt.get('real_hazy_meta') else None
            if rh_meta and os.path.isfile(rh_meta):
                for ln in open(rh_meta, 'r', encoding='utf-8'):
                    rel_h = ln.strip()
                    if rel_h:
                        fp = os.path.join(rh_root, rel_h)
                        if os.path.isfile(fp):
                            self.real_hazy_paths.append((rel_h, fp))

        self.clip_mean = torch.tensor(
            opt.get('mean', [0.48145466, 0.4578275, 0.40821073]), dtype=torch.float32
        ).view(3, 1, 1)
        self.clip_std = torch.tensor(
            opt.get('std', [0.26862954, 0.26130258, 0.27577711]), dtype=torch.float32
        ).view(3, 1, 1)

        with open(self.meta_info_file, 'r', encoding='utf-8') as f:
            rels = [ln.strip().split()[0] for ln in f if ln.strip()]

        self.pairs = []
        for rel in rels:
            gt_p = os.path.join(self.gt_folder, rel)
            stem = os.path.splitext(rel)[0]
            dep_p = os.path.join(self.depth_folder, stem + '.png')
            if os.path.isfile(gt_p) and os.path.isfile(dep_p):
                self.pairs.append((rel, gt_p, dep_p))
        if not self.pairs:
            raise RuntimeError(f'OnlineMaritimeHazePromptDataset found 0 GT+depth pairs under {self.gt_folder}')

        # Expose both hazy (0) and clear (1) views per scene for exact 1:1 class balance
        self.samples = [(i, 0) for i in range(len(self.pairs))] + [(i, 1) for i in range(len(self.pairs))]
        if self.phase == 'train':
            random.Random(int(opt.get('split_seed', 0)) + 17).shuffle(self.samples)

        self.synthesizer = MaritimeHazeSynthesizer(priors_json_path=self.priors_json)
        self._worker_init_done = False

        logger = get_root_logger()
        logger.info(
            f'OnlineMaritimeHazePromptDataset [{opt.get("name", self.phase)}]: '
            f'{len(self.pairs)} scenes x 2 (hazy/clear) = {len(self.samples)} samples, '
            f'method={self.synth_method}, crop={self.crop_size}->clip={self.clip_size}, '
            f'airlight_bank={0 if self.synthesizer.airlight_bank is None else len(self.synthesizer.airlight_bank)}.'
        )

    def _ensure_worker_setup(self):
        if not self._worker_init_done:
            cv2.setNumThreads(1)
            self._worker_init_done = True

    def _resize_short(self, rgb: np.ndarray, disp: np.ndarray, target_short: int):
        h, w = rgb.shape[:2]
        short = min(h, w)
        if short == target_short:
            return rgb, disp
        ratio = float(target_short) / float(short)
        cs = max(1, self.crop_size)
        nh = max(cs, int(round(h * ratio)))
        nw = max(cs, int(round(w * ratio)))
        if max(nh, nw) > self.max_synth_long_side and min(nh, nw) > cs:
            cap_r = float(self.max_synth_long_side) / float(max(nh, nw))
            ch_n = max(cs, int(round(nh * cap_r)))
            cw_n = max(cs, int(round(nw * cap_r)))
            if ch_n >= cs and cw_n >= cs:
                nh, nw = ch_n, cw_n
        interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_CUBIC
        rgb = cv2.resize(rgb, (nw, nh), interpolation=interp)
        disp = cv2.resize(disp, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return rgb, disp

    def __getitem__(self, index):
        self._ensure_worker_setup()
        pair_idx, label = self.samples[index]
        rel, gt_path, dep_path = self.pairs[pair_idx]

        # Optional 016f hybrid real-hazy mixing on label 0 (hazy) during training
        if (self.phase == 'train' and label == 0 and self.real_hazy_paths
                and random.random() < self.real_hazy_mix_prob):
            rh_rel, rh_fp = random.choice(self.real_hazy_paths)
            bgr_rh = cv2.imread(rh_fp, cv2.IMREAD_COLOR)
            if bgr_rh is not None:
                img_rgb = cv2.cvtColor(bgr_rh, cv2.COLOR_BGR2RGB)
                h0, w0 = img_rgb.shape[:2]
                cs = self.crop_size
                if self.resize_short_side_range is not None:
                    s_lo, s_hi = self.resize_short_side_range
                    tgt_s = random.randint(int(s_lo), int(s_hi))
                    short = min(h0, w0)
                    ratio = float(tgt_s) / float(max(short, 1))
                    nh = max(cs, int(round(h0 * ratio)))
                    nw = max(cs, int(round(w0 * ratio)))
                    if max(nh, nw) > self.max_synth_long_side and min(nh, nw) > cs:
                        cr = float(self.max_synth_long_side) / float(max(nh, nw))
                        nh = max(cs, int(round(nh * cr)))
                        nw = max(cs, int(round(nw * cr)))
                    interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_CUBIC
                    img_rgb = cv2.resize(img_rgb, (nw, nh), interpolation=interp)
                elif cs > 0 and min(h0, w0) < cs:
                    ratio = float(cs) / float(max(min(h0, w0), 1))
                    img_rgb = cv2.resize(img_rgb, (max(cs, int(round(w0 * ratio))), max(cs, int(round(h0 * ratio)))), interpolation=cv2.INTER_CUBIC)
                hh, ww = img_rgb.shape[:2]
                if cs > 0 and hh >= cs and ww >= cs:
                    top = random.randint(0, hh - cs)
                    left = random.randint(0, ww - cs)
                    img_rgb = img_rgb[top:top + cs, left:left + cs]
                if self.use_hflip and random.random() < 0.5:
                    img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
                t = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1).float().div_(255.0)
                t = F.interpolate(t.unsqueeze(0), size=(self.clip_size, self.clip_size), mode='bicubic', align_corners=False, antialias=True).squeeze(0)
                t = (t - self.clip_mean) / self.clip_std
                return {'lq': t, 'label': 0, 'lq_path': f'real::{rh_rel}::c0'}

        bgr = cv2.imread(gt_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f'Failed to decode GT image: {gt_path}')
        gt_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        dep_raw = cv2.imread(dep_path, cv2.IMREAD_UNCHANGED)
        if dep_raw is None:
            raise RuntimeError(f'Failed to decode depth map: {dep_path}')
        if dep_raw.ndim == 3:
            dep_raw = dep_raw[:, :, 0]
        disp_01 = dep_raw.astype(np.float32) / (65535.0 if dep_raw.dtype == np.uint16 else 255.0)
        if disp_01.shape[:2] != gt_rgb.shape[:2]:
            disp_01 = cv2.resize(disp_01, (gt_rgb.shape[1], gt_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        if self.phase == 'train' and self.resize_short_side_range is not None:
            s_lo, s_hi = self.resize_short_side_range
            gt_rgb, disp_01 = self._resize_short(gt_rgb, disp_01, random.randint(int(s_lo), int(s_hi)))
        elif self.crop_size > 0 and min(gt_rgb.shape[:2]) < self.crop_size:
            gt_rgb, disp_01 = self._resize_short(gt_rgb, disp_01, self.crop_size)

        seed = None if self.phase == 'train' else (self.eval_seed + index)
        if label == 0:
            img_rgb, _ = self.synthesizer.synthesize(
                gt_rgb,
                disp_01,
                method=self.synth_method,
                seed=seed,
                regime=None,
                defer_jpeg=False,
                custom_cfg=self.hazy_synth_kwargs,
            )
        else:
            img_rgb, _ = self.synthesizer.synthesize(
                gt_rgb,
                disp_01,
                method=self.synth_method,
                seed=seed,
                regime='near_clear_guard',
                defer_jpeg=False,
                custom_cfg=self.clear_synth_kwargs,
            )

        h, w = img_rgb.shape[:2]
        cs = self.crop_size
        if cs > 0 and h >= cs and w >= cs:
            if self.phase == 'train':
                top = random.randint(0, h - cs)
                left = random.randint(0, w - cs)
            else:
                top = (h - cs) // 2
                left = (w - cs) // 2
            img_rgb = img_rgb[top:top + cs, left:left + cs]

        if self.phase == 'train' and self.use_hflip and random.random() < 0.5:
            img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])

        # Exact match to MaritimeCLIPGuidanceLoss._prep: [0,1] -> bicubic antialias 224 -> CLIP norm
        t = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1).float().div_(255.0)
        t = F.interpolate(
            t.unsqueeze(0),
            size=(self.clip_size, self.clip_size),
            mode='bicubic',
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        t = (t - self.clip_mean) / self.clip_std

        return {'lq': t, 'label': int(label), 'lq_path': f'{rel}::c{label}'}

    def __len__(self):
        return len(self.samples)
