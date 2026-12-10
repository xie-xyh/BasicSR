#!/usr/bin/env python3
"""Diagnostic benchmark comparing CLIP prompts on unseen real maritime hazy vs real clear
(specifically auditing Overcast Grey-Sky Clear Specificity + Same-Scene M6.1 Pairwise Win Rate).
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import cv2
import numpy as np
import torch
from torch.nn import functional as F

cv2.setNumThreads(0)

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from basicsr.archs.haze_prompt_arch import HazePromptLearner
from basicsr.utils.clip_surgery_util import encode_zero_shot_bank


def compute_auc(scores_pos, scores_neg):
    """Exact ROC-AUC for P(score_pos > score_neg)."""
    pos = np.asarray(scores_pos, dtype=np.float64)
    neg = np.asarray(scores_neg, dtype=np.float64)
    # Mann-Whitney U via sorting
    all_s = np.concatenate([pos, neg])
    all_y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(all_s)
    all_s = all_s[order]
    all_y = all_y[order]
    # Handle ties with average ranks
    n = len(all_s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and all_s[j] == all_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    r_pos = ranks[all_y == 1].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def is_overcast_clear(rgb: np.ndarray) -> bool:
    """Detect overcast / neutral grey-sky clear maritime images (top 35% sky low sat & low blue tint)."""
    h = rgb.shape[0]
    sky = rgb[:max(8, int(h * 0.35)), :, :].astype(np.float32) / 255.0
    r, g, b = sky[:, :, 0], sky[:, :, 1], sky[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    bmr = float((b - r).mean())
    return (float(sat.mean()) < 0.14) and (abs(bmr) < 0.05) and (float(sky.mean()) > 0.42)


def encode_images_rn101(clip_model, paths, device, batch_size=32):
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
    feats = []
    overcast_flags = []
    buf = []

    def flush():
        if not buf:
            return
        x = torch.stack(buf, dim=0).to(device)
        x = (x - mean) / std
        with torch.no_grad():
            f = F.normalize(clip_model.encode_image(x).float(), dim=-1)
        feats.append(f.cpu())
        buf.clear()

    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        overcast_flags.append(is_overcast_clear(rgb))
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255.0)
        t = F.interpolate(t.unsqueeze(0), size=(224, 224), mode='bicubic', align_corners=False, antialias=True).squeeze(0)
        buf.append(t)
        if len(buf) >= batch_size:
            flush()
    flush()
    return torch.cat(feats, dim=0), np.array(overcast_flags, dtype=bool)


def score_prompt(name, text_feats, temp, f_real_hazy, f_real_clear, ov_mask, f_owh, f_m61_lq):
    # Binary 0=hazy, 1=clear slice
    tf2 = text_feats[:2]  # [2, D]
    def p_clear(f):
        logits = temp * (f @ tf2.t())
        probs = logits.softmax(dim=-1)
        margin = (logits[:, 1] - logits[:, 0]).numpy()
        return probs[:, 1].numpy(), margin

    pc_rh, mg_rh = p_clear(f_real_hazy)
    pc_rc, mg_rc = p_clear(f_real_clear)
    pc_owh, mg_owh = p_clear(f_owh)
    pc_m61, mg_m61 = p_clear(f_m61_lq)

    auc_real = compute_auc(mg_rc, mg_rh)
    auc_ov = compute_auc(mg_rc[ov_mask], mg_rh)
    recall_rh = float((pc_rh < 0.5).mean())
    recall_owh = float((pc_owh < 0.5).mean())
    spec_rc = float((pc_rc >= 0.5).mean())
    spec_ov = float((pc_rc[ov_mask] >= 0.5).mean())
    pair_win = float((mg_rc > mg_m61).mean())
    pair_margin = float((mg_rc - mg_m61).mean())

    res = {
        'prompt': name,
        'real_auc': round(auc_real, 4),
        'overcast_auc': round(auc_ov, 4),
        'real_hazy_recall': round(recall_rh, 4),
        'owh_hazy_recall': round(recall_owh, 4),
        'real_clear_spec': round(spec_rc, 4),
        'overcast_clear_spec': round(spec_ov, 4),
        'm61_pair_win': round(pair_win, 4),
        'm61_pair_margin': round(pair_margin, 3),
        'mean_p_clear_real_hazy': round(float(pc_rh.mean()), 4),
        'mean_p_clear_real_clear': round(float(pc_rc.mean()), 4),
        'mean_p_clear_overcast': round(float(pc_rc[ov_mask].mean()), 4),
    }
    return res


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    clip_root = str(REPO / 'experiments/pretrained_models/clip')

    # Gather paths
    rh_val_rels = [ln.strip() for ln in open(REPO / 'datasets/MaritimeRealHazy/manifests/val.txt') if ln.strip()]
    rh_val_paths = [REPO / 'datasets/MaritimeRealHazy/val' / r for r in rh_val_rels]

    syn_val_rels = [ln.strip().split()[0] for ln in open(REPO / 'datasets/MaritimeHazeV2/synthetic/meta_info_val.txt') if ln.strip()]
    rc_val_paths = [REPO / 'datasets/MaritimeHazeV2/synthetic/val/gt' / r for r in syn_val_rels]
    m61_val_paths = [REPO / 'datasets/MaritimeHazeV2/synthetic/val/lq_m61' / (os.path.splitext(r)[0] + '.png') for r in syn_val_rels]

    owh_paths = sorted(p for p in (REPO / 'datasets/OWH/real-test').iterdir() if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})

    # Load CLIP RN101 once
    import clip
    clip_model, _ = clip.load('RN101', device=device, jit=False, download_root=clip_root)
    clip_model.float().eval()

    t0 = time.time()
    print(f'[AUDIT] Encoding {len(rh_val_paths)} real_hazy, {len(rc_val_paths)} real_clear, {len(owh_paths)} OWH, {len(m61_val_paths)} syn_m61...', flush=True)
    f_rh, _ = encode_images_rn101(clip_model, rh_val_paths, device)
    f_rc, ov_mask = encode_images_rn101(clip_model, rc_val_paths, device)
    f_owh, _ = encode_images_rn101(clip_model, owh_paths, device)
    f_m61, _ = encode_images_rn101(clip_model, m61_val_paths, device)
    print(f'[AUDIT] Encoded in {time.time() - t0:.1f}s; overcast clear subset = {int(ov_mask.sum())}/{len(ov_mask)}', flush=True)

    results = []
    # 1. Zero-shot vanilla & maritime_ortho_2c
    for bname in ('vanilla', 'maritime_ortho_2c'):
        b = encode_zero_shot_bank(clip_model, bname, device=device)
        results.append(score_prompt(f'zs_{bname}', b['class_feats'].cpu(), 30.0, f_rh, f_rc, ov_mask, f_owh, f_m61))

    # 2. Learned prompts: 016d (3c binary slice) & 016e_2c (new 2c)
    for label, ppath in [
        ('016d_3c_old_owh', REPO / 'experiments/016d_HazePrompt_RN101_PairedCoOp3_OWH_4k_B16G1/haze_prompt.pth'),
        ('016e_2c_new_m61', REPO / 'experiments/016e_HazePrompt_RN101_M61Paired2C_4k_B16G1/haze_prompt.pth'),
        ('016f_2c_hybrid', REPO / 'experiments/016f_HazePrompt_RN101_M61HybridReal2C_4k_B16G1/haze_prompt.pth'),
    ]:
        if not ppath.is_file():
            print(f'[SKIP] Missing {ppath}')
            continue
        learner = HazePromptLearner(
            clip_model='RN101', clip_download_root=clip_root, context_length=8,
            prompt_init=str(ppath), temperature=30.0, precision='fp32'
        ).to(device).eval()
        with torch.no_grad():
            tf = learner.encode_text(normalize=True).cpu()
        results.append(score_prompt(label, tf, 30.0, f_rh, f_rc, ov_mask, f_owh, f_m61))

    out_dir = REPO / 'research/022_synth_loss_v4_probe/eval_hust_020b'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / 'prompt_audit_016e_vs_016d.json'
    out_json.write_text(json.dumps({'overcast_count': int(ov_mask.sum()), 'results': results}, indent=2), encoding='utf-8')

    print('\n=== PROMPT DIAGNOSTIC AUDIT (RN101, temp=30.0) ===')
    hdr = f"{'Prompt':<20s} | {'RealAUC':>7s} | {'OvAUC':>7s} | {'RH_Rec':>6s} | {'OWH_Rec':>7s} | {'RC_Spec':>7s} | {'Ov_Spec':>7s} | {'M61Win':>6s} | {'M61Mgn':>6s}"
    print(hdr)
    print('-' * len(hdr))
    for r in results:
        print(f"{r['prompt']:<20s} | {r['real_auc']:7.4f} | {r['overcast_auc']:7.4f} | {r['real_hazy_recall']:6.4f} | {r['owh_hazy_recall']:7.4f} | {r['real_clear_spec']:7.4f} | {r['overcast_clear_spec']:7.4f} | {r['m61_pair_win']:6.4f} | {r['m61_pair_margin']:6.3f}")


if __name__ == '__main__':
    main()
