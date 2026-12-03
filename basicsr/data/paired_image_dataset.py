from os import path as osp
import random

import cv2
from torch.utils import data as data
from torchvision.transforms.functional import normalize

from basicsr.data.data_util import paired_paths_from_folder, paired_paths_from_lmdb, paired_paths_from_meta_info_file
from basicsr.data.transforms import augment, hazy_photometric_augment, paired_random_crop
from basicsr.utils import FileClient, bgr2ycbcr, get_root_logger, imfrombytes, img2tensor
from basicsr.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class PairedImageDataset(data.Dataset):
    """Paired image dataset for image restoration.

    Read LQ (Low Quality, e.g. LR (Low Resolution), blurry, noisy, etc) and GT image pairs.

    There are three modes:

    1. **lmdb**: Use lmdb files. If opt['io_backend'] == lmdb.
    2. **meta_info_file**: Use meta information file to generate paths. \
        If opt['io_backend'] != lmdb and opt['meta_info_file'] is not None.
    3. **folder**: Scan folders to generate paths. The rest.

    Args:
        opt (dict): Config for train datasets. It contains the following keys:
        dataroot_gt (str): Data root path for gt.
        dataroot_lq (str): Data root path for lq.
        meta_info_file (str): Path for meta information file.
        io_backend (dict): IO backend type and other kwarg.
        filename_tmpl (str): Template for each filename. Note that the template excludes the file extension.
            Default: '{}'.
        gt_size (int): Cropped patched size for gt patches.
        use_hflip (bool): Use horizontal flips.
        use_rot (bool): Use rotation (use vertical flip and transposing h and w for implementation).
        photometric_opt (dict, optional): Hazy-only gamma, grayscale Gaussian noise,
            and JPEG degradations applied after crop/flip; GT is never modified.
        scale (bool): Scale, which will be added automatically.
        phase (str): 'train' or 'val'.
    """

    def __init__(self, opt):
        super(PairedImageDataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None

        self.gt_folder, self.lq_folder = opt['dataroot_gt'], opt['dataroot_lq']
        if 'filename_tmpl' in opt:
            self.filename_tmpl = opt['filename_tmpl']
        else:
            self.filename_tmpl = '{}'

        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
            self.io_backend_opt['client_keys'] = ['lq', 'gt']
            self.paths = paired_paths_from_lmdb([self.lq_folder, self.gt_folder], ['lq', 'gt'])
        elif 'meta_info_file' in self.opt and self.opt['meta_info_file'] is not None:
            self.paths = paired_paths_from_meta_info_file([self.lq_folder, self.gt_folder], ['lq', 'gt'],
                                                          self.opt['meta_info_file'], self.filename_tmpl)
        else:
            self.paths = paired_paths_from_folder([self.lq_folder, self.gt_folder], ['lq', 'gt'], self.filename_tmpl)

        # optionally drop pairs smaller than gt_size (in-code alternative to
        # scripts/data_preparation/filter_min_size.py); only meaningful for the
        # training phase where paired_random_crop requires gt_size
        size = opt.get('gt_size')
        self.resize_short_side_range = opt.get('resize_short_side_range')
        if self.resize_short_side_range is not None:
            if isinstance(self.resize_short_side_range, int):
                self.resize_short_side_range = (int(self.resize_short_side_range), int(self.resize_short_side_range))
            else:
                self.resize_short_side_range = (int(self.resize_short_side_range[0]), int(self.resize_short_side_range[1]))
            if self.resize_short_side_range[0] <= 0 or self.resize_short_side_range[0] > self.resize_short_side_range[1]:
                raise ValueError(f'Invalid resize_short_side_range: {self.resize_short_side_range}')
        if opt.get('phase') == 'train' and isinstance(size, (tuple, list)) and size[0] != size[1] \
                and opt.get('use_rot', False):
            raise ValueError('Set use_rot=false for rectangular training crops.')
        if opt.get('filter_min_size', False) and size is not None:
            min_gt = size if isinstance(size, int) else max(size)
            if self.resize_short_side_range is None or self.resize_short_side_range[0] < min_gt:
                self.paths = self._filter_by_min_size(self.paths, opt['gt_size'])

    @staticmethod
    def _filter_by_min_size(paths, min_size):
        """Keep only pairs that fit the requested crop size.

        Reads image headers only (fast). Falls back to keeping everything for
        lmdb/meta-info modes where paths are not readable files.
        """
        from PIL import Image
        logger = get_root_logger()
        patch_h, patch_w = (min_size, min_size) if isinstance(min_size, int) else min_size
        keep, drop = [], 0
        for p in paths:
            lq_path, gt_path = p['lq_path'], p['gt_path']
            if not (osp.isfile(lq_path) and osp.isfile(gt_path)):
                keep.append(p)
                continue
            w, h = Image.open(lq_path).size
            if h >= patch_h and w >= patch_w:
                keep.append(p)
            else:
                drop += 1
        logger.info(f'filter_min_size: kept {len(keep)} pairs, dropped {drop} pairs smaller than {patch_w}x{patch_h}.')
        return keep

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)

        scale = self.opt['scale']

        # Load gt and lq images. Dimension order: HWC; channel order: BGR;
        # image range: [0, 1], float32.
        gt_path = self.paths[index]['gt_path']
        img_bytes = self.file_client.get(gt_path, 'gt')
        img_gt = imfrombytes(img_bytes, float32=True)
        lq_path = self.paths[index]['lq_path']
        img_bytes = self.file_client.get(lq_path, 'lq')
        img_lq = imfrombytes(img_bytes, float32=True)

        # augmentation for training
        if self.opt['phase'] == 'train':
            gt_size = self.opt['gt_size']
            if self.resize_short_side_range is not None:
                s_lo, s_hi = self.resize_short_side_range
                target_short = random.randint(s_lo, s_hi)
                h_gt, w_gt = img_gt.shape[:2]
                short_gt = min(h_gt, w_gt)
                if short_gt != target_short:
                    ratio = float(target_short) / float(short_gt)
                    patch_h, patch_w = (gt_size, gt_size) if isinstance(gt_size, int) else gt_size
                    new_h = max(patch_h, int(round(h_gt * ratio)))
                    new_w = max(patch_w, int(round(w_gt * ratio)))
                    interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_CUBIC
                    img_gt = cv2.resize(img_gt, (new_w, new_h), interpolation=interp)
                    if scale == 1:
                        img_lq = cv2.resize(img_lq, (new_w, new_h), interpolation=interp)
                    else:
                        img_lq = cv2.resize(
                            img_lq, (max(1, new_w // scale), max(1, new_h // scale)), interpolation=interp)
            # random crop
            img_gt, img_lq = paired_random_crop(img_gt, img_lq, gt_size, scale, gt_path)
            # flip, rotation
            img_gt, img_lq = augment([img_gt, img_lq], self.opt['use_hflip'], self.opt['use_rot'])
            img_lq = hazy_photometric_augment(img_lq, self.opt.get('photometric_opt'))

        # color space transform
        if 'color' in self.opt and self.opt['color'] == 'y':
            img_gt = bgr2ycbcr(img_gt, y_only=True)[..., None]
            img_lq = bgr2ycbcr(img_lq, y_only=True)[..., None]

        # crop the unmatched GT images during validation or testing, especially for SR benchmark datasets
        # TODO: It is better to update the datasets, rather than force to crop
        if self.opt['phase'] != 'train':
            img_gt = img_gt[0:img_lq.shape[0] * scale, 0:img_lq.shape[1] * scale, :]

        # BGR to RGB, HWC to CHW, numpy to tensor
        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)
        # normalize
        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)

        return {'lq': img_lq, 'gt': img_gt, 'lq_path': lq_path, 'gt_path': gt_path}

    def __len__(self):
        return len(self.paths)
