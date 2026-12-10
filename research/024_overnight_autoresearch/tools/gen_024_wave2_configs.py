#!/usr/bin/env python3
"""Generate Wave-2 AutoResearch configs (L1..L4) on the winning Wave-1 architecture + best 020b ckpt."""
import argparse
import copy
from pathlib import Path
import yaml

REPO = Path('/home/yxy/xyy/Learn/BasicSR')
OUT_DIR = REPO / 'research/024_overnight_autoresearch/configs'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch-template', required=True, help='Path to winning Wave-1 YAML config')
    ap.add_argument('--backbone-ckpt', required=True, help='Relative path to best 020b checkpoint')
    ap.add_argument('--tag', default='w2')
    ap.add_argument('--iters', type=int, default=1800)
    args = ap.parse_args()

    base = yaml.safe_load((REPO / args.arch_template).read_text())
    base['network_g']['backbone_ckpt'] = args.backbone_ckpt
    base['network_g']['backbone_opt']['activation_checkpointing'] = True
    base['train']['total_iter'] = args.iters
    base['train']['scheduler']['periods'] = [args.iters]
    base['train']['clip_guide_opt']['prompt_path'] = 'experiments/016f_HazePrompt_RN101_M61HybridReal2C_4k_B16G1/haze_prompt.pth'
    base['train']['clip_guide_opt']['prob_weight'] = 1.2
    base['train']['clip_guide_opt']['h2c_weight'] = 3.2
    base['train']['clip_guide_opt']['direct_h2c'] = False
    base['train']['antigrain_opt']['hf_inc_weight'] = 4.2
    base['train']['antigrain_opt']['res_hf_weight'] = 0.9
    base['train']['antigrain_opt']['neutral_shift_weight'] = 8.5
    base['train']['syn_replay_opt'] = {'loss_weight': 0.25, 'every_iter': 4}

    # L1: Pure 016f_2c hybrid prompt + 4 native-res crops + Sky-Neutral lock (clean prompt ablation)
    l1 = copy.deepcopy(base)
    l1['name'] = f'{args.tag}_l1_016f_skylock_c4_{args.iters}'
    l1['train']['clip_guide_opt']['num_local_crops'] = 4
    l1['train']['sky_clarity_opt'] = {
        'type': 'SkySafeFogClarityLoss',
        'dcp_weight': 0.0,
        'contrast_weight': 0.0,
        'sat_weight': 0.0,
        'sky_neutral_weight': 8.0,
    }
    l1['dist_params']['port'] = 29651
    (OUT_DIR / f'{args.tag}_l1_016f_skylock_c4.yml').write_text(yaml.safe_dump(l1, sort_keys=False))

    # L2: 016f_2c + SkySafeFogClarityLoss (calibrated weights: ld~0.18, lc~0.055, ls~0.023 + sky neutral lock)
    l2 = copy.deepcopy(base)
    l2['name'] = f'{args.tag}_l2_016f_skysafe_clarity_{args.iters}'
    l2['train']['clip_guide_opt']['num_local_crops'] = 3
    l2['train']['sky_clarity_opt'] = {
        'type': 'SkySafeFogClarityLoss',
        'dcp_weight': 0.50,
        'dc_target': 0.06,
        'dc_kernel': 11,
        'contrast_weight': 3.0,
        'contrast_kernel': 15,
        'contrast_gain': 1.35,
        'max_contrast': 0.19,
        'edge_tau': 0.018,
        'sat_weight': 0.60,
        'sat_gain': 1.25,
        'max_sat': 0.45,
        'sky_neutral_weight': 9.0,
    }
    l2['dist_params']['port'] = 29652
    (OUT_DIR / f'{args.tag}_l2_016f_skysafe_clarity.yml').write_text(yaml.safe_dump(l2, sort_keys=False))

    # L3: L2 + Anti-Goodhart Hinge-Capped Differentiable MUSIQ prior (w=1.0 -> l_iqa~0.077, cap=66.5)
    l3 = copy.deepcopy(l2)
    l3['name'] = f'{args.tag}_l3_016f_skysafe_musiq_{args.iters}'
    l3['train']['iqa_opt'] = {
        'type': 'DifferentiableIQALoss',
        'metric_name': 'musiq',
        'loss_weight': 1.0,
        'target_cap': 66.5,
        'scale_divisor': 100.0,
        'every_iter': 2,
        'resize_to': 384,
    }
    l3['dist_params']['port'] = 29653
    (OUT_DIR / f'{args.tag}_l3_016f_skysafe_musiq.yml').write_text(yaml.safe_dump(l3, sort_keys=False))

    # L4: L2 + Anti-Goodhart Hinge-Capped Differentiable NIQE NSS prior (w=0.30 -> l_iqa~0.061, cap=3.6)
    l4 = copy.deepcopy(l2)
    l4['name'] = f'{args.tag}_l4_016f_skysafe_niqe_{args.iters}'
    l4['train']['iqa_opt'] = {
        'type': 'DifferentiableIQALoss',
        'metric_name': 'niqe',
        'loss_weight': 0.30,
        'target_cap': 3.6,
        'scale_divisor': 10.0,
        'every_iter': 2,
        'resize_to': 0,
    }
    l4['dist_params']['port'] = 29654
    (OUT_DIR / f'{args.tag}_l4_016f_skysafe_niqe.yml').write_text(yaml.safe_dump(l4, sort_keys=False))

    print(f'[WROTE] {args.tag}_l1..l4 using {args.arch_template} + {args.backbone_ckpt}')


if __name__ == '__main__':
    main()
