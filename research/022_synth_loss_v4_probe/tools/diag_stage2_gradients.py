#!/usr/bin/env python3
"""Stage-2 PV-LoRA gradient norm & pairwise cosine conflict audit on 020b@80k + MaritimeRealHazy/train.

Tests every candidate unsupervised Stage-2 loss term (016d 3c vs 016e 2c vs zs_maritime_ortho_2c,
direct_h2c vs BiLaLoRA true diff_h2c, qa_pairs, CLIPPerceptual, AntiGrainGuard, syn_replay)
to eliminate collinear redundancy and negative gradient conflicts BEFORE running probe trainings.
"""
import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import cv2
import numpy as np
import torch
from torch.nn import functional as F
import yaml

cv2.setNumThreads(0)

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from basicsr.archs import build_network
from basicsr.losses import build_loss


def build_balanced_manifest():
    mcsv = REPO / 'datasets/MaritimeRealHazy/manifests/split_manifest.csv'
    rows = [r for r in csv.DictReader(open(mcsv, encoding='utf-8')) if r['split'] == 'train']
    minor_sources = {
        'foggy_shipinsseg_realfog', 'wsodd', 'small_shipinsseg', 'marishipinsseg',
        'marine_obj_insseg', 'lars_v1', 'mvtd_keyframes', 'shore_livecams',
        'mcships_lite', 'ots_sea_clean', 'waterscenes_mini', 'ots_sea_real',
    }
    out = []
    for r in rows:
        fade = float(r['fade_384'])
        cid = r['v3_scene_cluster_id']
        src = r['source']
        if cid == 'v3sc_00415':
            w = 1
        else:
            w = 1
            if fade >= 3.0:
                w = 3
            elif fade >= 2.2:
                w = 2
            if src in minor_sources:
                w = min(4, w + 1)
        for _ in range(w):
            out.append(r['rel_path'])
    random.Random(20261210).shuffle(out)
    out_p = REPO / 'datasets/MaritimeRealHazy/manifests/train_balanced.txt'
    out_p.write_text('\n'.join(out) + '\n', encoding='utf-8')
    sc = Counter(x.split('/')[0] for x in out)
    tot = len(out)
    print(f'[BALANCED] Wrote {tot} entries -> {out_p}')
    print('  Top sources (%):', [(k, v, round(100.0 * v / tot, 1)) for k, v in sc.most_common(8)])
    return out


def load_real_batch(n=8, crop_size=480, seed=2026):
    rels = [ln.strip() for ln in open(REPO / 'datasets/MaritimeRealHazy/manifests/train_balanced.txt') if ln.strip()]
    rng = random.Random(seed)
    # Pick diverse sources with moderate-to-heavy fog
    seen_src = set()
    chosen = []
    for r in rels:
        s = r.split('/')[0]
        if s not in seen_src:
            chosen.append(r)
            seen_src.add(s)
        if len(chosen) >= n:
            break
    tensors = []
    for rel in chosen:
        bgr = cv2.imread(str(REPO / 'datasets/MaritimeRealHazy/train' / rel), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if min(h, w) < crop_size:
            sc = crop_size / float(min(h, w))
            rgb = cv2.resize(rgb, (max(crop_size, int(round(w * sc))), max(crop_size, int(round(h * sc)))), interpolation=cv2.INTER_CUBIC)
            h, w = rgb.shape[:2]
        y0 = (h - crop_size) // 2
        x0 = (w - crop_size) // 2
        rgb = rgb[y0:y0 + crop_size, x0:x0 + crop_size]
        tensors.append(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255.0))
    return torch.stack(tensors, dim=0), chosen


def grad_vec(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    flat = []
    for g, p in zip(grads, params):
        if g is None:
            flat.append(torch.zeros_like(p).reshape(-1))
        else:
            flat.append(g.detach().float().reshape(-1))
    return torch.cat(flat, dim=0)


def main():
    build_balanced_manifest()
    device = torch.device('cuda:0')

    # Build 020b@80k wrapped in PV-LoRA (+dec2, strict_bounds=true)
    opt020b = yaml.safe_load(open(REPO / 'options/train/MaritimeSFNet/train_MaritimeSFNet_020b_M61clean_2Loss_MHv2_100k_B8G2.yml'))
    bb_opt = dict(opt020b['network_g'])
    bb_opt.pop('type', None)
    bb_opt['use_deep_supervision'] = False
    bb_opt['activation_checkpointing'] = 'high_res'

    net = build_network({
        'type': 'MaritimeLoRANet',
        'backbone_opt': bb_opt,
        'backbone_ckpt': str(REPO / 'experiments/020b_MaritimeSFNetV2_M61clean_2Loss_MHv2_100k_B8G2/models/net_g_80000.pth'),
        'backbone_param_key': 'params_ema',
        'lora_mode': 'lowfreq_physics_veil_dec2',
        'rank': 8,
        'group_ranks': {'ms_lfm': 8, 'aniso_lk': 8, 'fcsf_low': 8, 'dec2': 4},
        'smooth_affine_opt': {
            'hidden': 32, 'grids': [8, 16], 'max_alpha': 0.75, 'min_alpha': 0.0,
            'airlight_min': 0.35, 'shadow_eps': 0.08, 'strict_bounds': True,
        },
    }).to(device).train()

    # Tiny perturbation so lora_b & smooth_calibrator are non-zero (realistic mid-step gradient check!)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if p.requires_grad and p.abs().max() == 0:
                p.normal_(0.0, 1e-3)

    trainable = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    params = [p for _, p in trainable]
    cal_mask = torch.cat([
        torch.full((p.numel(),), 1 if 'smooth_calibrator' in n else 0, dtype=torch.bool)
        for n, p in trainable
    ]).to(device)
    lora_mask = ~cal_mask

    clip_root = str(REPO / 'experiments/pretrained_models/clip')
    x_hazy, chosen = load_real_batch(n=6, crop_size=480)
    x_hazy = x_hazy.to(device)
    print('[BATCH] Real scenes:', chosen)

    with torch.no_grad():
        z_base = net.backbone(x_hazy).clamp(0.0, 1.0)
    y = net(x_hazy)

    # Instantiate candidate guidance losses (unit weights = 1.0 so we see raw gradient scales!)
    g_016d_dir = build_loss({
        'type': 'MaritimeCLIPGuidanceLoss', 'clip_model': 'RN101', 'prompt_source': 'learned',
        'prompt_path': str(REPO / 'experiments/016d_HazePrompt_RN101_PairedCoOp3_OWH_4k_B16G1/haze_prompt.pth'),
        'clip_download_root': clip_root, 'context_length': 8, 'temperature': 30.0,
        'loss_mode': 'ce', 'binary_hc_ce': True, 'prob_weight': 1.0, 'h2c_weight': 1.0,
        'direct_h2c': True, 'artifact_weight': 1.0, 'num_local_crops': 0,
    }).to(device).eval()

    g_016e_diff = build_loss({
        'type': 'MaritimeCLIPGuidanceLoss', 'clip_model': 'RN101', 'prompt_source': 'learned',
        'prompt_path': str(REPO / 'experiments/016e_HazePrompt_RN101_M61Paired2C_4k_B16G1/haze_prompt.pth'),
        'clip_download_root': clip_root, 'context_length': 8, 'temperature': 30.0,
        'loss_mode': 'ce', 'binary_hc_ce': True, 'prob_weight': 1.0, 'h2c_weight': 1.0,
        'direct_h2c': False, 'h2c_anchor': 'x_hazy', 'artifact_weight': 0.0, 'num_local_crops': 0,
    }).to(device).eval()

    g_016e_dir = build_loss({
        'type': 'MaritimeCLIPGuidanceLoss', 'clip_model': 'RN101', 'prompt_source': 'learned',
        'prompt_path': str(REPO / 'experiments/016e_HazePrompt_RN101_M61Paired2C_4k_B16G1/haze_prompt.pth'),
        'clip_download_root': clip_root, 'context_length': 8, 'temperature': 30.0,
        'loss_mode': 'ce', 'binary_hc_ce': True, 'prob_weight': 0.0, 'h2c_weight': 1.0,
        'direct_h2c': True, 'artifact_weight': 0.0, 'num_local_crops': 0,
    }).to(device).eval()

    g_zs_ortho = build_loss({
        'type': 'MaritimeCLIPGuidanceLoss', 'clip_model': 'RN101', 'prompt_source': 'zero_shot',
        'bank_name': 'maritime_ortho_2c', 'clip_download_root': clip_root, 'temperature': 30.0,
        'loss_mode': 'ce', 'binary_hc_ce': True, 'prob_weight': 1.0, 'h2c_weight': 1.0,
        'direct_h2c': False, 'h2c_anchor': 'x_hazy', 'artifact_weight': 0.0, 'num_local_crops': 0,
    }).to(device).eval()

    g_qa = build_loss({
        'type': 'MaritimeCLIPGuidanceLoss', 'clip_model': 'RN101', 'prompt_source': 'zero_shot',
        'bank_name': 'maritime_ortho_2c', 'clip_download_root': clip_root, 'temperature': 30.0,
        'loss_mode': 'ce', 'prob_weight': 0.0, 'h2c_weight': 0.0, 'artifact_weight': 0.0,
        'qa_pairs': ['weather_matched', 'crisp_contrast', 'color_natural'], 'qa_weight': 1.0,
        'num_local_crops': 0,
    }).to(device).eval()

    c_percep = build_loss({
        'type': 'CLIPRN101PerceptualLoss', 'loss_weight': 1.0,
        'stage_weights': [0.0, 0.5, 1.0, 1.0, 0.5], 'loss_type': 'cosine',
        'clip_download_root': clip_root,
    }).to(device).eval()

    c_ag = build_loss({
        'type': 'AntiGrainGuardLoss', 'hf_inc_weight': 1.0, 'res_hf_weight': 0.2,
        'smooth_only_hf': True, 'smooth_edge_tau': 0.015,
        'chroma_weight': 1.0, 'chroma_margin': 0.010,
        'neutral_shift_weight': 1.0, 'range_weight': 1.0,
    }).to(device).eval()

    terms = {}
    lp_d, lh_d_dir, la_d, _ = g_016d_dir(y, x_hazy, z_base)
    terms['016d_ce'] = lp_d
    terms['016d_dir_h2c'] = lh_d_dir
    terms['016d_art'] = la_d

    lp_e, lh_e_diff, _, _ = g_016e_diff(y, x_hazy, z_base)
    _, lh_e_dir, _, _ = g_016e_dir(y, x_hazy, z_base)
    terms['016e_ce'] = lp_e
    terms['016e_diff_h2c'] = lh_e_diff
    terms['016e_dir_h2c'] = lh_e_dir

    lp_z, lh_z_diff, _, _ = g_zs_ortho(y, x_hazy, z_base)
    terms['zs2c_ce'] = lp_z
    terms['zs2c_diff_h2c'] = lh_z_diff

    l_qa, _, _, _ = g_qa(y, x_hazy, z_base)
    terms['qa_3pairs'] = l_qa

    terms['clip_percep'] = c_percep(y, z_base)
    l_hf, l_ch, _ = c_ag(y, z_base)
    terms['ag_hf'] = l_hf
    terms['ag_chroma'] = l_ch

    vecs = {}
    print('\n=== STAGE-2 UNIT-WEIGHT GRADIENT NORMS (020b@80k PV-LoRA) ===')
    print(f"{'Term':<15s} | {'Val':>8s} | {'||g||_all':>9s} | {'||g||_lora':>10s} | {'||g||_veil':>10s}")
    print('-' * 64)
    for k, val in terms.items():
        v = grad_vec(val, params)
        vecs[k] = v
        na = float(v.norm().item())
        nl = float(v[lora_mask].norm().item())
        nc = float(v[cal_mask].norm().item())
        print(f"{k:<15s} | {val.item():8.4f} | {na:9.4f} | {nl:10.4f} | {nc:10.4f}")

    keys = list(terms.keys())
    print('\n=== PAIRWISE GRADIENT COSINE MATRIX (all trainable params) ===')
    hdr = f"{'':<14s}" + ''.join(f"{k[:8]:>9s}" for k in keys)
    print(hdr)
    cos_mat = {}
    for k1 in keys:
        cos_mat[k1] = {}
        row = f"{k1:<14s}"
        v1 = vecs[k1]
        for k2 in keys:
            v2 = vecs[k2]
            c = float(F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()) if (v1.norm() > 0 and v2.norm() > 0) else 0.0
            cos_mat[k1][k2] = round(c, 3)
            row += f"{c:+9.3f}"
        print(row)

    out_p = REPO / 'research/022_synth_loss_v4_probe/eval_hust_020b/stage2_gradient_audit.json'
    out_p.write_text(json.dumps({
        'norms': {k: {'val': round(float(terms[k].item()), 5),
                      'all': round(float(vecs[k].norm().item()), 5),
                      'lora': round(float(vecs[k][lora_mask].norm().item()), 5),
                      'veil': round(float(vecs[k][cal_mask].norm().item()), 5)} for k in keys},
        'cosine': cos_mat,
    }, indent=2), encoding='utf-8')
    print(f'\n[SAVED] {out_p}')


if __name__ == '__main__':
    main()
