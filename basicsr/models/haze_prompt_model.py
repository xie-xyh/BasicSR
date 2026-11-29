from collections import OrderedDict
from os import path as osp

import torch
from torch.nn import functional as F

from basicsr.archs import build_network
from basicsr.utils import get_root_logger
from basicsr.utils.dist_util import master_only
from basicsr.utils.registry import MODEL_REGISTRY

from .base_model import BaseModel


@MODEL_REGISTRY.register()
class HazePromptModel(BaseModel):
    """CLIP-LiT stage-1 training with CLIP frozen and only prompt embeddings optimized."""

    def __init__(self, opt):
        super().__init__(opt)
        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)

        load_path = self.opt['path'].get('pretrain_network_g')
        if load_path:
            self.get_bare_model(self.net_g).load_prompt(load_path)
            get_root_logger().info(f'Loaded prompt initialization from {load_path}.')
        if self.is_train:
            self.init_training_settings()

    def init_training_settings(self):
        self.net_g.train()
        if self.opt['train'].get('ema_decay', 0) > 0:
            raise ValueError('EMA is not used for CLIP-LiT stage-1 prompt initialization.')
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = [param for param in self.net_g.parameters() if param.requires_grad]
        if len(optim_params) != 1:
            raise RuntimeError(f'Expected exactly one trainable prompt tensor, got {len(optim_params)}.')
        optim_type = train_opt['optim_g']['type']
        optim_args = {key: value for key, value in train_opt['optim_g'].items() if key != 'type'}
        self.optimizer_g = self.get_optimizer(optim_type, optim_params, **optim_args)
        self.optimizers.append(self.optimizer_g)

    def feed_data(self, data):
        self.images = data['lq'].to(self.device)
        self.labels = data['label'].to(self.device)

    @staticmethod
    def _batch_statistics(logits, labels):
        probabilities = logits.softmax(dim=-1)
        predictions = logits.argmax(dim=-1)
        stats = OrderedDict()
        stats['acc'] = (predictions == labels).float().mean()
        for label, prefix in ((0, 'hazy'), (1, 'clean')):
            mask = labels == label
            if mask.any():
                stats[f'acc_{prefix}'] = (predictions[mask] == label).float().mean()
                stats[f'p_{prefix}'] = probabilities[mask, label].mean()
        return stats

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        logits = self.net_g(self.images)
        loss = F.cross_entropy(logits, self.labels, label_smoothing=self.opt['train'].get('label_smoothing', 0))
        loss.backward()
        grad_clip_norm = self.opt['train'].get('grad_clip_norm', 0)
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), grad_clip_norm)
        self.optimizer_g.step()

        loss_dict = OrderedDict(l_prompt=loss.detach())
        with torch.no_grad():
            loss_dict.update(self._batch_statistics(logits, self.labels))
        self.log_dict = self.reduce_loss_dict(loss_dict)

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        if self.opt['rank'] == 0:
            self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        self.net_g.eval()
        totals = dict(
            loss=0.0,
            correct=0,
            count=0,
            hazy_correct=0,
            hazy_count=0,
            clean_correct=0,
            clean_count=0,
            p_hazy=0.0,
            p_clean=0.0)
        with torch.no_grad():
            for data in dataloader:
                self.feed_data(data)
                logits = self.net_g(self.images)
                batch_size = self.labels.shape[0]
                probabilities = logits.softmax(dim=-1)
                predictions = logits.argmax(dim=-1)
                totals['loss'] += F.cross_entropy(logits, self.labels).item() * batch_size
                totals['correct'] += (predictions == self.labels).sum().item()
                totals['count'] += batch_size
                for label, prefix in ((0, 'hazy'), (1, 'clean')):
                    mask = self.labels == label
                    count = mask.sum().item()
                    totals[f'{prefix}_count'] += count
                    totals[f'{prefix}_correct'] += (predictions[mask] == label).sum().item()
                    totals[f'p_{prefix}'] += probabilities[mask, label].sum().item()

        count = totals['count']
        metrics = {
            'loss': totals['loss'] / count,
            'accuracy': totals['correct'] / count,
            'hazy_recall': totals['hazy_correct'] / max(totals['hazy_count'], 1),
            'clean_recall': totals['clean_correct'] / max(totals['clean_count'], 1),
            'p_hazy': totals['p_hazy'] / max(totals['hazy_count'], 1),
            'p_clean': totals['p_clean'] / max(totals['clean_count'], 1)
        }
        logger = get_root_logger()
        logger.info(f'Validation {dataset_name} @ {current_iter}: ' + ', '.join(f'{key}={value:.6f}'
                                                                                for key, value in metrics.items()))
        if tb_logger:
            for key, value in metrics.items():
                tb_logger.add_scalar(f'metrics/{dataset_name}/{key}', value, current_iter)
        if self.is_train:
            self.net_g.train()

    def get_current_visuals(self):
        return OrderedDict()

    @master_only
    def save(self, epoch, current_iter):
        bare_net = self.get_bare_model(self.net_g)
        save_iter = 'latest' if current_iter == -1 else current_iter
        checkpoint = {
            'params': bare_net.prompt_state_dict(),
            'clip_model': bare_net.clip_model_name,
            'context_length': bare_net.context_length,
            'temperature': bare_net.temperature,
            'iter': current_iter
        }
        torch.save(checkpoint, osp.join(self.opt['path']['models'], f'net_g_{save_iter}.pth'))
        bare_net.export_coa_prompt(osp.join(self.opt['path']['experiments_root'], 'haze_prompt.pth'))
        self.save_training_state(epoch, current_iter)
