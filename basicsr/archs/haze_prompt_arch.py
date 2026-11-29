import os
from os import path as osp

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class HazePromptLearner(nn.Module):
    """CLIP-LiT stage-1 prompt pair for hazy/clean image discrimination."""

    def __init__(self,
                 clip_model='ViT-B/32',
                 clip_download_root='~/.cache/clip',
                 context_length=16,
                 prompt_init=None,
                 temperature=100.0,
                 precision='fp32'):
        super().__init__()
        if precision != 'fp32':
            raise ValueError('HazePromptLearner currently supports fp32 only.')
        if context_length < 1 or context_length > 76:
            raise ValueError('context_length must be in [1, 76].')

        import clip

        self.clip_model_name = clip_model
        self.context_length = context_length
        self.temperature = temperature
        self.clip, _ = clip.load(
            clip_model, device=torch.device('cpu'), jit=False, download_root=osp.expanduser(clip_download_root))
        self.clip.float()
        self.clip.requires_grad_(False)
        self.clip.eval()

        initial_text = ' '.join(['X'] * context_length)
        tokens = clip.tokenize([initial_text, initial_text])
        with torch.no_grad():
            embedding = self.clip.token_embedding(tokens).detach().clone()
        self.embedding_prompt = nn.Parameter(embedding)
        self.register_buffer('prompt_tokens', tokens, persistent=False)
        if prompt_init:
            self.load_prompt(prompt_init)

    def load_prompt(self, prompt_path):
        checkpoint = torch.load(osp.expanduser(prompt_path), map_location='cpu')
        if isinstance(checkpoint, dict) and 'params' in checkpoint:
            checkpoint = checkpoint['params']
        if 'module.embedding_prompt' in checkpoint:
            prompt = checkpoint['module.embedding_prompt']
        elif 'embedding_prompt' in checkpoint:
            prompt = checkpoint['embedding_prompt']
        else:
            raise KeyError(f'No embedding_prompt found in {prompt_path}.')
        if prompt.shape != self.embedding_prompt.shape:
            raise ValueError(f'Prompt shape {tuple(prompt.shape)} does not match '
                             f'{tuple(self.embedding_prompt.shape)}: {prompt_path}.')
        with torch.no_grad():
            self.embedding_prompt.copy_(prompt.to(dtype=self.embedding_prompt.dtype))

    def encode_text(self, normalize=True):
        clip_model = self.clip
        prompts = self.embedding_prompt
        x = prompts + clip_model.positional_embedding.to(dtype=prompts.dtype)
        x = x.permute(1, 0, 2)
        x = clip_model.transformer(x)
        x = x.permute(1, 0, 2)
        x = clip_model.ln_final(x).to(dtype=prompts.dtype)
        eot_indices = self.prompt_tokens.argmax(dim=-1)
        batch_indices = torch.arange(x.shape[0], device=x.device)
        x = x[batch_indices, eot_indices] @ clip_model.text_projection
        return F.normalize(x.float(), dim=-1) if normalize else x

    def encode_image(self, images, normalize=True, requires_grad=False):
        if requires_grad:
            features = self.clip.encode_image(images)
        else:
            with torch.no_grad():
                features = self.clip.encode_image(images)
        return F.normalize(features.float(), dim=-1) if normalize else features

    def forward(self, images, return_features=False):
        image_features = self.encode_image(images)
        text_features = self.encode_text()
        logits = self.temperature * image_features @ text_features.t()
        if return_features:
            return logits, image_features, text_features
        return logits

    def train(self, mode=True):
        super().train(mode)
        self.clip.eval()
        return self

    def prompt_state_dict(self):
        return {'embedding_prompt': self.embedding_prompt.detach().cpu()}

    def export_coa_prompt(self, save_path):
        os.makedirs(osp.dirname(osp.abspath(save_path)), exist_ok=True)
        torch.save({'module.embedding_prompt': self.embedding_prompt.detach().cpu().half()}, save_path)
