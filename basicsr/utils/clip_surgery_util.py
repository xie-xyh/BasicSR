"""CLIP Surgery (V-V attention), RN101 multi-stage feature extraction, and
Weather-Matched Orthogonalized Zero-Shot Maritime Prompt Banks.

Designed for 016/017 CLIP-guided real-world maritime dehazing without external
vendored CLIP dependencies: operates directly on OpenAI `clip.load(...)` models
in FP32 with full differentiability through the visual encoder.
"""
import math

import torch
from torch.nn import functional as F


# Weather-matched maritime prompt banks:
# Every (hazy, clear) pair holds weather/lighting/scene constant so the average
# directional difference cancels sky-color shortcuts ("blue sky") and isolates
# atmospheric haze removal. The 3rd class explicitly targets Wave-1/2 artifacts
# (sandpaper grain, color blotches, over-darkening, chromatic cast).
ZERO_SHOT_MARITIME_BANKS = {
    'vanilla': {
        'hazy': ['a photo with haze'],
        'clear': ['a clear photo'],
    },
    'maritime_ortho_2c': {
        'hazy': [
            'a hazy foggy overcast maritime photo over water',
            'a hazy foggy daylight photo of ships on the sea',
            'a hazy foggy sunset photo over the river and water',
            'a hazy misty photo of a harbor and boats on water',
            'a low-visibility foggy overwater photo washed out by white mist',
            'a hazy dim photo of dark water and distant shore in fog',
        ],
        'clear': [
            'a clear crisp overcast maritime photo over water',
            'a clear sharp daylight photo of ships on the sea',
            'a clear natural sunset photo over the river and water',
            'a clear sharp photo of a harbor and boats on water',
            'a high-visibility clear overwater photo with natural colors and clean sky',
            'a clear crisp photo of dark water and distant shore without fog',
        ],
    },
    'maritime_ortho_3c': {
        'hazy': [
            'a hazy foggy overcast maritime photo over water',
            'a hazy foggy daylight photo of ships on the sea',
            'a hazy foggy sunset photo over the river and water',
            'a hazy misty photo of a harbor and boats on water',
            'a low-visibility foggy overwater photo washed out by white mist',
            'a hazy dim photo of dark water and distant shore in fog',
        ],
        'clear': [
            'a clear crisp overcast maritime photo over water with clean smooth sky',
            'a clear sharp daylight photo of ships on the sea with clean smooth sky',
            'a clear natural sunset photo over the river and water without noise',
            'a clear sharp photo of a harbor and boats on water with natural colors',
            'a high-visibility clear overwater photograph with natural tones and smooth sky',
            'a clear crisp natural photograph of dark water and distant shore without noise',
        ],
        'artifact': [
            'a grainy noisy overwater photo with rough sandpaper texture in the sky',
            'a maritime photo with artificial orange and blue color blotches in the sky',
            'an overly dark muddy maritime photo with harsh contrast and color cast',
            'a corrupted photograph with heavy digital noise grain and unnatural colors',
            'a low-quality photo with blotchy chromatic noise in smooth sky and water',
            'an over-processed hazy photo with harsh halos and dirty green-yellow stains',
        ],
    },
    # Wave-4 empirically verified RN101 physical-dehaze bank (7-axis probe: dPhys35=+0.040, dPhys60=+0.061, dGrain=-0.066)
    'maritime_qa_2c': {
        'hazy': [
            'a hazy foggy photo of an overcast grey sea and harbor with poor visibility',
            'a misty daytime photo of ships on calm ocean obscured by thick fog',
            'a heavily veiled hazy photograph of a coastline and vessels in sea fog',
            'a washed-out low-contrast foggy maritime photograph',
            'a murky hazy photo where distant ships are obscured by mist',
            'a dull milky atmospheric haze photo with faded contrast',
        ],
        'clear': [
            'a clear crisp photo of an overcast grey sea and harbor with sharp visibility',
            'a haze-free daytime photo of ships on calm ocean under grey clouds',
            'a crystal clear photograph of a coastline and vessels with no mist',
            'a crisp high-contrast maritime photograph with clear visibility',
            'a sharp clear photo with distinct distant ships and horizon',
            'a haze-free clear sea and harbor photo with strong clarity',
        ],
    },
}

# Verified CLIP-IQA style multi-attribute zero-shot antonym pairs for maritime dehazing
ZERO_SHOT_MARITIME_QA_PAIRS = {
    'weather_matched': (
        [
            'a clear crisp photo of an overcast grey sea and harbor with sharp visibility',
            'a haze-free daytime photo of ships on calm ocean under grey clouds',
            'a crystal clear photograph of a coastline and vessels with no mist',
        ],
        [
            'a hazy foggy photo of an overcast grey sea and harbor with poor visibility',
            'a misty daytime photo of ships on calm ocean obscured by thick fog',
            'a heavily veiled hazy photograph of a coastline and vessels in sea fog',
        ],
    ),
    'crisp_contrast': (
        [
            'a crisp high-contrast maritime photograph with clear visibility',
            'a sharp clear photo with distinct distant ships and horizon',
            'a haze-free clear sea and harbor photo with strong clarity',
        ],
        [
            'a washed-out low-contrast foggy maritime photograph',
            'a murky hazy photo where distant ships are obscured by mist',
            'a dull milky atmospheric haze photo with faded contrast',
        ],
    ),
    'color_natural': (
        [
            'a photograph with natural balanced neutral white-balance colors',
            'a realistic maritime photo with natural grey clouds and authentic colors',
        ],
        [
            'a photograph with unnatural cyan or artificial blue color cast',
            'an over-tinted maritime photo with fake neon blue or orange color shift',
        ],
    ),
}


def clip_feature_surgery(image_tokens: torch.Tensor, text_features: torch.Tensor,
                         redundant_feats: torch.Tensor = None) -> torch.Tensor:
    """CLIP Surgery redundant-feature-subtracted similarity map.

    Args:
        image_tokens: L2-normalized [B, 1+N, D] (index 0 = CLS/global, 1: = spatial patches).
        text_features: L2-normalized [C, D].
        redundant_feats: optional precomputed [1, D] redundant feature vector.

    Returns:
        similarity: [B, 1+N, C] spatial similarity logits (before temperature scaling).
    """
    if redundant_feats is not None:
        return image_tokens @ (text_features - redundant_feats).t()

    # Softmax-weighted redundant bias across classes using CLS/global token
    prob = image_tokens[:, :1, :] @ text_features.t()  # [B, 1, C]
    prob = (prob * 2.0).softmax(dim=-1)
    w = prob / prob.mean(dim=-1, keepdim=True)  # [B, 1, C]

    b, n_i, d = image_tokens.shape
    n_t = text_features.shape[0]
    feats = image_tokens.view(b, n_i, 1, d) * text_features.view(1, 1, n_t, d)
    feats = feats * w.view(b, 1, n_t, 1)
    mean_redundant = feats.mean(dim=2, keepdim=True)
    feats = feats - mean_redundant
    return feats.sum(dim=-1)  # [B, 1+N, C]


def encode_vit_surgery(clip_model, images: torch.Tensor, num_surgery_layers: int = 6,
                       normalize: bool = True) -> torch.Tensor:
    """Differentiable V-V self-attention CLIP Surgery on a standard OpenAI CLIP ViT.

    Faithfully implements the dual-path V-V attention in Li et al. (CLIP Surgery)
    without mutating the underlying OpenAI CLIP module weights.

    Returns:
        tokens: [B, 1 + grid*grid, D], where token 0 is standard CLS and 1: are
            spatially localized CLIP Surgery patch embeddings.
    """
    visual = clip_model.visual
    x = visual.conv1(images.to(visual.conv1.weight.dtype))  # [B, W, g, g]
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # [B, N, W]
    cls_tok = visual.class_embedding.to(x.dtype).view(1, 1, -1).expand(x.shape[0], -1, -1)
    x = torch.cat([cls_tok, x], dim=1)

    pos = visual.positional_embedding.to(x.dtype)
    if pos.shape[0] != x.shape[1]:
        old_side = int(round((pos.shape[0] - 1) ** 0.5))
        new_side = int(round((x.shape[1] - 1) ** 0.5))
        pos_grid = pos[1:].reshape(1, old_side, old_side, -1).permute(0, 3, 1, 2)
        pos_grid = F.interpolate(pos_grid, size=(new_side, new_side), mode='bilinear', align_corners=False)
        pos_grid = pos_grid.permute(0, 2, 3, 1).reshape(new_side * new_side, -1)
        pos = torch.cat([pos[:1], pos_grid], dim=0)
    x = visual.ln_pre(x + pos)

    x_ori = x.permute(1, 0, 2)  # [L, B, W]
    resblocks = visual.transformer.resblocks
    n_blocks = len(resblocks)
    surgery_start = max(0, n_blocks - int(num_surgery_layers))

    x_cs = None
    for idx, blk in enumerate(resblocks):
        if idx < surgery_start:
            x_ori = blk(x_ori)
            continue

        if x_cs is None:
            x_cs = x_ori

        # Dual-path V-V attention on ln_1(x_ori)
        h_in = blk.ln_1(x_ori).permute(1, 0, 2)  # [B, L, W]
        bsz, seq_len, width = h_in.shape
        n_heads = blk.attn.num_heads
        head_dim = width // n_heads
        scale = head_dim ** -0.5

        qkv = F.linear(h_in, blk.attn.in_proj_weight, blk.attn.in_proj_bias)
        q, k, v = qkv.reshape(bsz, seq_len, 3, n_heads, head_dim).permute(2, 0, 3, 1, 4)

        attn_ori = (q @ k.transpose(-2, -1)) * scale
        attn_ori = attn_ori.softmax(dim=-1)
        out_ori = (attn_ori @ v).transpose(1, 2).reshape(bsz, seq_len, width)
        out_ori = F.linear(out_ori, blk.attn.out_proj.weight, blk.attn.out_proj.bias).permute(1, 0, 2)

        attn_vv = (v @ v.transpose(-2, -1)) * scale
        attn_vv = attn_vv.softmax(dim=-1)
        out_vv = (attn_vv @ v).transpose(1, 2).reshape(bsz, seq_len, width)
        out_vv = F.linear(out_vv, blk.attn.out_proj.weight, blk.attn.out_proj.bias).permute(1, 0, 2)

        x_ori = x_ori + out_ori
        x_ori = x_ori + blk.mlp(blk.ln_2(x_ori))
        x_cs = x_cs + out_vv  # CLIP Surgery omits FFN on the V-V branch

    # Combine standard CLS token with surgery spatial tokens
    tokens = torch.cat([x_ori[:1], x_cs[1:]], dim=0).permute(1, 0, 2)  # [B, 1+N, W]
    tokens = visual.ln_post(tokens)
    if visual.proj is not None:
        tokens = tokens @ visual.proj
    return F.normalize(tokens.float(), dim=-1) if normalize else tokens.float()


def encode_rn101_stages_and_surgery(clip_model, images: torch.Tensor, normalize: bool = True):
    """Run OpenAI CLIP ModifiedResNet (RN50/RN101) returning:
      - global_feat: [B, D] standard global CLIP image embedding
      - surgery_tokens: [B, 1+49, D] global + spatially localized V-V attnpool tokens
      - stages: list of 5 intermediate feature maps [stem, layer1, layer2, layer3, layer4]
        for CoA / CLIP-LIT `L_clip_MSE` perceptual preservation.
    """
    visual = clip_model.visual
    x = images.to(visual.conv1.weight.dtype)

    x = visual.relu1(visual.bn1(visual.conv1(x)))
    x = visual.relu2(visual.bn2(visual.conv2(x)))
    x = visual.relu3(visual.bn3(visual.conv3(x)))
    f0 = visual.avgpool(x)

    f1 = visual.layer1(f0)
    f2 = visual.layer2(f1)
    f3 = visual.layer3(f2)
    f4 = visual.layer4(f3)
    stages = [f0, f1, f2, f3, f4]

    # Standard global feature from attnpool
    ap = visual.attnpool
    bsz, ch, hh, ww = f4.shape
    x_flat = f4.reshape(bsz, ch, hh * ww).permute(2, 0, 1)  # [HW, B, C]
    x_flat = torch.cat([x_flat.mean(dim=0, keepdim=True), x_flat], dim=0)  # [1+HW, B, C]
    pos = ap.positional_embedding[:, None, :].to(x_flat.dtype)
    if pos.shape[0] != x_flat.shape[0]:
        old_s = int(round((pos.shape[0] - 1) ** 0.5))
        pos_grid = pos[1:, 0].reshape(1, old_s, old_s, -1).permute(0, 3, 1, 2)
        pos_grid = F.interpolate(pos_grid, size=(hh, ww), mode='bilinear', align_corners=False)
        pos_grid = pos_grid.permute(0, 2, 3, 1).reshape(hh * ww, 1, -1)
        pos = torch.cat([pos[:1], pos_grid], dim=0)
    x_pos = x_flat + pos  # [1+HW, B, C]

    # Standard attnpool CLS output
    q = F.linear(x_pos[:1], ap.q_proj.weight, ap.q_proj.bias)
    k = F.linear(x_pos, ap.k_proj.weight, ap.k_proj.bias)
    v = F.linear(x_pos, ap.v_proj.weight, ap.v_proj.bias)
    n_heads = ap.num_heads
    head_dim = ch // n_heads
    scale = head_dim ** -0.5

    q_h = q.reshape(1, bsz, n_heads, head_dim).permute(1, 2, 0, 3)  # [B, H, 1, d]
    k_h = k.reshape(1 + hh * ww, bsz, n_heads, head_dim).permute(1, 2, 0, 3)  # [B, H, L, d]
    v_h = v.reshape(1 + hh * ww, bsz, n_heads, head_dim).permute(1, 2, 0, 3)  # [B, H, L, d]

    attn_cls = (q_h @ k_h.transpose(-2, -1)) * scale
    cls_out = (attn_cls.softmax(dim=-1) @ v_h).transpose(1, 2).reshape(bsz, 1, ch)
    cls_out = F.linear(cls_out, ap.c_proj.weight, ap.c_proj.bias)  # [B, 1, D]

    # V-V self-attention across spatial tokens (CLIP Surgery on ModifiedResNet)
    attn_vv = (v_h @ v_h.transpose(-2, -1)) * scale
    vv_out = (attn_vv.softmax(dim=-1) @ v_h).transpose(1, 2).reshape(bsz, 1 + hh * ww, ch)
    vv_out = F.linear(vv_out, ap.c_proj.weight, ap.c_proj.bias)  # [B, 1+HW, D]

    tokens = torch.cat([cls_out, vv_out[:, 1:, :]], dim=1).float()
    global_feat = cls_out[:, 0, :].float()
    if normalize:
        global_feat = F.normalize(global_feat, dim=-1)
        tokens = F.normalize(tokens, dim=-1)
    return global_feat, tokens, stages


def encode_zero_shot_bank(clip_model, bank_name: str, device) -> dict:
    """Encode a ZERO_SHOT_MARITIME_BANKS entry into normalized class prototypes & H2C delta.

    Returns dict with:
      - `class_feats`: [C, D] normalized class prototypes (0=hazy, 1=clear[, 2=artifact])
      - `delta_text`: [1, D] normalized weather-orthogonalized H2C direction vector
        computed as norm(mean_k (norm(t_clear_k) - norm(t_hazy_k)))
      - `class_names`: list of class names
    """
    import clip

    if bank_name not in ZERO_SHOT_MARITIME_BANKS:
        raise ValueError(f'Unknown bank_name={bank_name!r}; available: {list(ZERO_SHOT_MARITIME_BANKS)}')
    bank = ZERO_SHOT_MARITIME_BANKS[bank_name]
    class_names = ['hazy', 'clear'] + (['artifact'] if 'artifact' in bank else [])

    with torch.no_grad():
        per_class = {}
        for cname in class_names:
            toks = clip.tokenize(bank[cname]).to(device)
            feats = F.normalize(clip_model.encode_text(toks).float(), dim=-1)
            per_class[cname] = feats

        class_protos = torch.stack([F.normalize(per_class[c].mean(dim=0), dim=-1) for c in class_names], dim=0)
        # Matched-weather pairwise difference cancels sky/weather confounders
        n_pairs = min(per_class['hazy'].shape[0], per_class['clear'].shape[0])
        pair_diffs = per_class['clear'][:n_pairs] - per_class['hazy'][:n_pairs]
        delta_text = F.normalize(pair_diffs.mean(dim=0, keepdim=True), dim=-1)

    return {
        'class_feats': class_protos,
        'delta_text': delta_text,
        'class_names': class_names,
    }


def encode_zero_shot_qa_pairs(clip_model, pair_names, device) -> torch.Tensor:
    """Encode a list of ZERO_SHOT_MARITIME_QA_PAIRS into [K, 2, D] (index 0=neg, 1=pos)."""
    import clip

    pairs = []
    with torch.no_grad():
        for pname in pair_names:
            if pname not in ZERO_SHOT_MARITIME_QA_PAIRS:
                raise ValueError(f'Unknown QA pair {pname!r}; available: {list(ZERO_SHOT_MARITIME_QA_PAIRS)}')
            pos_list, neg_list = ZERO_SHOT_MARITIME_QA_PAIRS[pname]
            tp = F.normalize(clip_model.encode_text(clip.tokenize(pos_list).to(device)).float(), dim=-1)
            tn = F.normalize(clip_model.encode_text(clip.tokenize(neg_list).to(device)).float(), dim=-1)
            tp = F.normalize(tp.mean(dim=0), dim=-1)
            tn = F.normalize(tn.mean(dim=0), dim=-1)
            pairs.append(torch.stack([tn, tp], dim=0))  # [2, D]
    return torch.stack(pairs, dim=0)  # [K, 2, D]
