"""MaritimeSFModel (014 / 020b): DehazeModel + deep supervision, diagnostics, and opt-in BF16/TF32 AMP."""
from collections import OrderedDict

import torch
from torch.nn import functional as F

from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY

from .dehaze_model import DehazeModel


@MODEL_REGISTRY.register()
class MaritimeSFModel(DehazeModel):
    """DehazeModel subclass for MaritimeSFNet (014 / 015 / 020a / 020b).

    Backward-compatible opt-in capabilities:
        1. Optional training-only multi-scale deep supervision (`train.deep_sup_opt`).
        2. Per-iteration scalar internal diagnostics (`diag_basr_*`, `diag_fcsf*`).
        3. Optional gradient norm clipping (`train.grad_clip_norm`).
        4. Optional contrastive loss linear warmup (`train.cr_warmup_iters`).
        5. Optional Ampere BF16/FP16 AMP (`train.use_amp`, `train.amp_dtype`) and TF32 (`train.allow_tf32`).
    """

    def init_training_settings(self):
        super().init_training_settings()
        train_opt = self.opt['train']
        ds_opt = train_opt.get('deep_sup_opt') or {}
        default_w = float(ds_opt.get('loss_weight', 0.0))
        raw_weights = ds_opt.get('weights')
        if raw_weights is not None:
            self.deep_sup_weights = {str(k): float(v) for k, v in raw_weights.items()}
        elif default_w > 0:
            self.deep_sup_weights = {'1/4': default_w, '1/2': default_w}
        else:
            self.deep_sup_weights = {}
        self.deep_sup_fft_weight = float(ds_opt.get('fft_weight', 1.0))
        self.grad_clip_norm = float(train_opt.get('grad_clip_norm', 0.0))
        self.cr_warmup_iters = int(train_opt.get('cr_warmup_iters', 0))
        self.cr_subbatch = int(train_opt.get('cr_subbatch', 0))

        if bool(train_opt.get('allow_tf32', False)):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.use_amp = bool(train_opt.get('use_amp', False))
        dtype_name = str(train_opt.get('amp_dtype', 'bf16')).lower()
        self.amp_dtype = torch.bfloat16 if dtype_name in ('bf16', 'bfloat16') else torch.float16
        self.scaler = torch.cuda.amp.GradScaler(enabled=(self.use_amp and self.amp_dtype == torch.float16))
        if self.use_amp:
            logger = get_root_logger()
            logger.info(
                f'MaritimeSFModel AMP enabled: dtype={self.amp_dtype}, '
                f'tf32={torch.backends.cuda.matmul.allow_tf32}, cr_warmup_iters={self.cr_warmup_iters}'
            )

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad(set_to_none=True)

        amp_on = self.use_amp and self.lq.is_cuda
        with torch.cuda.amp.autocast(enabled=amp_on, dtype=self.amp_dtype):
            self.output = self.net_g(self.lq)

            l_total = 0
            loss_dict = OrderedDict()

            if self.cri_pix:
                l_pix = self.cri_pix(self.output.float(), self.gt.float()) if amp_on else self.cri_pix(self.output, self.gt)
                l_total = l_total + l_pix
                loss_dict['l_pix'] = l_pix
            if self.cri_perceptual:
                l_percep, l_style = self.cri_perceptual(self.output, self.gt)
                if l_percep is not None:
                    l_total = l_total + l_percep
                    loss_dict['l_percep'] = l_percep
                if l_style is not None:
                    l_total = l_total + l_style
                    loss_dict['l_style'] = l_style
            if self.cri_contrastive:
                if self.cr_subbatch > 0 and self.output.shape[0] > self.cr_subbatch:
                    k = self.cr_subbatch
                    l_cr = self.cri_contrastive(self.output[:k], self.gt[:k], self.lq[:k])
                else:
                    l_cr = self.cri_contrastive(self.output, self.gt, self.lq)
                if self.cr_warmup_iters > 0 and current_iter <= self.cr_warmup_iters:
                    l_cr = l_cr * (float(current_iter) / float(self.cr_warmup_iters))
                l_total = l_total + l_cr
                loss_dict['l_cr'] = l_cr
            if self.cri_fft:
                l_fft = self.cri_fft(self.output.float(), self.gt.float()) if amp_on else self.cri_fft(self.output, self.gt)
                l_total = l_total + l_fft
                loss_dict['l_fft'] = l_fft
            if self.cri_grad:
                l_grad = self.cri_grad(self.output.float(), self.gt.float()) if amp_on else self.cri_grad(self.output, self.gt)
                l_total = l_total + l_grad
                loss_dict['l_grad'] = l_grad

            bare = self.get_bare_model(self.net_g)
            aux_outputs = getattr(bare, 'aux_outputs', None) or {}
            if self.deep_sup_weights and aux_outputs:
                h, w = self.gt.shape[-2:]
                pad_h = (4 - h % 4) % 4
                pad_w = (4 - w % 4) % 4
                gt_pad = (
                    F.pad(self.gt, (0, pad_w, 0, pad_h), mode='replicate')
                    if (pad_h or pad_w) else self.gt)
                for scale_key, pred_aux in aux_outputs.items():
                    w_scale = self.deep_sup_weights.get(scale_key, 0.0)
                    if w_scale <= 0:
                        continue
                    gt_s = F.interpolate(
                        gt_pad, size=pred_aux.shape[-2:], mode='bilinear', align_corners=False)
                    l_aux = F.l1_loss(pred_aux.float(), gt_s.float()) if amp_on else F.l1_loss(pred_aux, gt_s)
                    if self.cri_fft and self.deep_sup_fft_weight > 0:
                        l_aux = l_aux + self.deep_sup_fft_weight * self.cri_fft(pred_aux.float(), gt_s.float())
                    l_total = l_total + w_scale * l_aux
                    loss_dict[f"l_aux_{scale_key.replace('/', '_')}"] = l_aux

        if self.scaler.is_enabled():
            self.scaler.scale(l_total).backward()
            if self.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer_g)
                torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)
            self.scaler.step(self.optimizer_g)
            self.scaler.update()
        else:
            l_total.backward()
            if self.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)
            self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        diagnostics = getattr(bare, 'diagnostics', None) or {}
        for key, value in diagnostics.items():
            if value is not None:
                self.log_dict[key] = value.item() if torch.is_tensor(value) else float(value)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
