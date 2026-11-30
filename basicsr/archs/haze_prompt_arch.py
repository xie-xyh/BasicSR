import os
from os import path as osp

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class HazePromptLearner(nn.Module):
    """CLIP-LiT / CoOp-style prompt learner for hazy/clean(/artifact) discrimination.

    Backward compatible with 016a (`num_classes=2, learn_context_only=False`), while
    supporting:
    - Arbitrary `num_classes` (e.g. 3 classes: 0=hazy, 1=natural_clean, 2=artifact)
    - Any OpenAI CLIP backbone (`ViT-B/32`, `RN101`, etc.)
    - Semantic-anchored CoOp mode (`learn_context_only=True` + `init_texts`), where
      only the `context_length` prefix tokens are trainable while `<SOS>`, semantic
      anchor words, `<EOS>`, and `<PAD>` remain frozen CLIP token embeddings —
      preventing off-manifold drift into blue-sky or noise shortcuts.
    """

    def __init__(self,
                 clip_model='ViT-B/32',
                 clip_download_root='~/.cache/clip',
                 context_length=16,
                 prompt_init=None,
                 temperature=100.0,
                 precision='fp32',
                 num_classes=2,
                 learn_context_only=False,
                 init_texts=None):
        super().__init__()
        if precision != 'fp32':
            raise ValueError('HazePromptLearner currently supports fp32 only.')
        if context_length < 1 or context_length > 74:
            raise ValueError('context_length must be in [1, 74].')

        import clip

        self.clip_model_name = clip_model
        self.context_length = int(context_length)
        self.temperature = float(temperature)
        self.num_classes = int(num_classes)
        self.learn_context_only = bool(learn_context_only)
        self.init_texts = list(init_texts) if init_texts else None

        self.clip, _ = clip.load(
            clip_model, device=torch.device('cpu'), jit=False, download_root=osp.expanduser(clip_download_root))
        self.clip.float()
        self.clip.requires_grad_(False)
        self.clip.eval()

        prefix = ' '.join(['X'] * self.context_length)
        if self.init_texts is not None:
            if len(self.init_texts) != self.num_classes:
                raise ValueError(f'len(init_texts)={len(self.init_texts)} != num_classes={self.num_classes}')
            prompt_strs = [f'{prefix} {txt}' for txt in self.init_texts]
        else:
            prompt_strs = [prefix] * self.num_classes

        tokens = clip.tokenize(prompt_strs)
        with torch.no_grad():
            full_embedding = self.clip.token_embedding(tokens).detach().clone()  # [C, 77, D]

        self.register_buffer('prompt_tokens', tokens, persistent=False)
        self.register_buffer('init_embedding_ref', full_embedding.clone(), persistent=False)

        if self.learn_context_only:
            # CoOp-style: [SOS] (pos 0) and suffix+EOS+PAD (pos 1+ctx:) are frozen buffers;
            # only positions 1..1+ctx are learnable nn.Parameter.
            self.register_buffer('token_prefix', full_embedding[:, :1, :].clone(), persistent=False)
            self.register_buffer('token_suffix', full_embedding[:, 1 + self.context_length:, :].clone(),
                                 persistent=False)
            self.ctx_prompt = nn.Parameter(full_embedding[:, 1:1 + self.context_length, :].clone())
            self.embedding_prompt = None
        else:
            self.ctx_prompt = None
            self.embedding_prompt = nn.Parameter(full_embedding)

        if prompt_init:
            self.load_prompt(prompt_init)

    def get_full_prompt_embedding(self) -> torch.Tensor:
        if self.learn_context_only:
            return torch.cat([self.token_prefix, self.ctx_prompt, self.token_suffix], dim=1)
        return self.embedding_prompt

    def prompt_anchor_l2(self) -> torch.Tensor:
        """L2 drift from initial semantic anchor embedding (regularizes against shortcut drift)."""
        full = self.get_full_prompt_embedding()
        if self.learn_context_only:
            ref = self.init_embedding_ref[:, 1:1 + self.context_length, :]
            return ((self.ctx_prompt - ref) ** 2).mean()
        return ((full - self.init_embedding_ref) ** 2).mean()

    def load_prompt(self, prompt_path):
        checkpoint = torch.load(osp.expanduser(prompt_path), map_location='cpu')
        raw_ckpt = checkpoint
        if isinstance(checkpoint, dict) and 'params' in checkpoint:
            checkpoint = checkpoint['params']

        # Restore exact EOT token indices if saved (critical for semantic-anchored prompts)
        saved_tokens = None
        if isinstance(raw_ckpt, dict) and 'prompt_tokens' in raw_ckpt:
            saved_tokens = raw_ckpt['prompt_tokens']
        elif isinstance(checkpoint, dict) and 'prompt_tokens' in checkpoint:
            saved_tokens = checkpoint['prompt_tokens']

        if 'module.embedding_prompt' in checkpoint:
            prompt = checkpoint['module.embedding_prompt']
        elif 'embedding_prompt' in checkpoint:
            prompt = checkpoint['embedding_prompt']
        elif 'ctx_prompt' in checkpoint and self.learn_context_only:
            ctx = checkpoint['ctx_prompt']
            if ctx.shape != self.ctx_prompt.shape:
                raise ValueError(f'ctx_prompt shape {tuple(ctx.shape)} != {tuple(self.ctx_prompt.shape)}')
            with torch.no_grad():
                self.ctx_prompt.copy_(ctx.to(dtype=self.ctx_prompt.dtype))
            if saved_tokens is not None and saved_tokens.shape == self.prompt_tokens.shape:
                self.prompt_tokens.copy_(saved_tokens.to(dtype=self.prompt_tokens.dtype))
            return
        else:
            raise KeyError(f'No embedding_prompt found in {prompt_path}.')

        expected_c = prompt.shape[0]
        if expected_c != self.num_classes:
            # Auto-adapt num_classes when loading an exported 2- or 3-class prompt
            self.num_classes = expected_c
            if saved_tokens is not None:
                self.prompt_tokens = saved_tokens.to(device=self.prompt_tokens.device, dtype=self.prompt_tokens.dtype)
            else:
                import clip
                prefix = ' '.join(['X'] * self.context_length)
                self.prompt_tokens = clip.tokenize([prefix] * expected_c).to(self.prompt_tokens.device)
            if self.learn_context_only:
                self.learn_context_only = False
                self.ctx_prompt = None
                self.embedding_prompt = nn.Parameter(prompt.float().clone())
                return
            self.embedding_prompt = nn.Parameter(prompt.float().clone())
            return

        if saved_tokens is not None and saved_tokens.shape == self.prompt_tokens.shape:
            self.prompt_tokens.copy_(saved_tokens.to(device=self.prompt_tokens.device, dtype=self.prompt_tokens.dtype))

        if self.learn_context_only:
            with torch.no_grad():
                self.token_prefix.copy_(prompt[:, :1, :].to(dtype=self.token_prefix.dtype))
                self.ctx_prompt.copy_(prompt[:, 1:1 + self.context_length, :].to(dtype=self.ctx_prompt.dtype))
                self.token_suffix.copy_(prompt[:, 1 + self.context_length:, :].to(dtype=self.token_suffix.dtype))
        else:
            if prompt.shape != self.embedding_prompt.shape:
                raise ValueError(f'Prompt shape {tuple(prompt.shape)} does not match '
                                 f'{tuple(self.embedding_prompt.shape)}: {prompt_path}.')
            with torch.no_grad():
                self.embedding_prompt.copy_(prompt.to(dtype=self.embedding_prompt.dtype))

    def encode_text(self, normalize=True):
        clip_model = self.clip
        prompts = self.get_full_prompt_embedding()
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
        full = self.get_full_prompt_embedding().detach().cpu()
        state = {
            'embedding_prompt': full,
            'prompt_tokens': self.prompt_tokens.detach().cpu(),
        }
        if self.learn_context_only:
            state['ctx_prompt'] = self.ctx_prompt.detach().cpu()
        return state

    def export_coa_prompt(self, save_path):
        os.makedirs(osp.dirname(osp.abspath(save_path)), exist_ok=True)
        full = self.get_full_prompt_embedding().detach().cpu().half()
        payload = {
            'module.embedding_prompt': full,
            'prompt_tokens': self.prompt_tokens.detach().cpu(),
            'clip_model': self.clip_model_name,
            'num_classes': self.num_classes,
            'context_length': self.context_length,
            'init_texts': self.init_texts,
        }
        torch.save(payload, save_path)
