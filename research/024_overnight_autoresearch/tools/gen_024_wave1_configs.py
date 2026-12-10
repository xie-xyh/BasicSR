#!/usr/bin/env python3
"""Generate 016f_2c hybrid prompt config + Wave-1 AutoResearch configs on hust."""
from pathlib import Path
import copy
import yaml

REPO = Path('/home/yxy/xyy/Learn/BasicSR')
OUT_DIR = REPO / 'research/024_overnight_autoresearch/configs'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. 016f_2c hybrid prompt config (75% paired M6.1 + 25% ultra-clean MaritimeRealHazy/train)
cfg_016e = yaml.safe_load((REPO / 'options/train/HazePrompt/train_HazePrompt_016e_rn101_m61_paired_2c.yml').read_text())
cfg_016f = copy.deepcopy(cfg_016e)
cfg_016f['name'] = '016f_HazePrompt_RN101_M61HybridReal2C_4k_B16G1'
cfg_016f['datasets']['train']['name'] = 'MHv2-M61-HybridReal1060-2c-train'
cfg_016f['datasets']['train']['real_hazy_root'] = 'datasets/MaritimeRealHazy/train'
cfg_016f['datasets']['train']['real_hazy_meta'] = 'datasets/MaritimeRealHazy/manifests/train_balanced.txt'
cfg_016f['datasets']['train']['real_hazy_mix_prob'] = 0.25
cfg_016f['train']['prompt_reg_weight'] = 0.12
cfg_016f['dist_params']['port'] = 29526
p_016f = REPO / 'options/train/HazePrompt/train_HazePrompt_016f_rn101_hybrid_2c.yml'
p_016f.write_text(yaml.safe_dump(cfg_016f, sort_keys=False, allow_unicode=True))
print(f'[WROTE] {p_016f}')

# 2. Wave-1 base template from P5a, upgraded to 020b@95k backbone
base = yaml.safe_load((REPO / 'research/023_stage2_lora_hust/configs/probe_023_p5a_016e2c_both_push.yml').read_text())
base['network_g']['backbone_ckpt'] = 'experiments/020b_MaritimeSFNetV2_M61clean_2Loss_MHv2_100k_B8G2/models/net_g_95000.pth'
base['path']['experiments_root'] = 'experiments/autoresearch_024'
base['logger']['tb_logdir'] = 'tb_logger/autoresearch_024'
base['datasets']['train']['num_worker_per_gpu'] = 4
base['network_g']['smooth_affine_opt'] = {
    'hidden': 32,
    'grids': [8, 16, 32],
    'max_alpha': 0.88,
    'min_alpha': 0.0,
    'airlight_min': 0.35,
    'shadow_eps': 0.08,
    'strict_bounds': True,
}

# R1: Higher rank (16/16/16/8) + multi-scale veil [8,16,32], max_alpha=0.88
r1 = copy.deepcopy(base)
r1['name'] = 'w1_r1_dec2_r16_msveil_1k8'
r1['network_g']['lora_mode'] = 'lowfreq_physics_veil_dec2'
r1['network_g']['group_ranks'] = {'ms_lfm': 16, 'aniso_lk': 16, 'fcsf_low': 16, 'dec2': 8}
r1['dist_params']['port'] = 29641
(OUT_DIR / 'w1_r1_dec2_r16_msveil.yml').write_text(yaml.safe_dump(r1, sort_keys=False))

# R2: Unlock basr_head + dec2_aniso_lk + learnable per-group gates
r2 = copy.deepcopy(base)
r2['name'] = 'w1_r2_dec2_basr_r16_gated_1k8'
r2['network_g']['lora_mode'] = 'pv_dec2_basr'
r2['network_g']['enable_group_gates'] = True
r2['network_g']['group_ranks'] = {
    'ms_lfm': 16, 'aniso_lk': 16, 'fcsf_low': 16,
    'dec2': 8, 'dec2_aniso': 8, 'basr': 8,
}
r2['dist_params']['port'] = 29642
(OUT_DIR / 'w1_r2_dec2_basr_r16_gated.yml').write_text(yaml.safe_dump(r2, sort_keys=False))

# R3: Full decoder (fcsf1+dec1) + encoder (enc1/2) + basr_head + learnable gates
r3 = copy.deepcopy(base)
r3['name'] = 'w1_r3_fulldec_basr_gated_1k8'
r3['network_g']['lora_mode'] = 'pv_full_dec_basr'
r3['network_g']['enable_group_gates'] = True
r3['network_g']['group_ranks'] = {
    'enc': 8, 'ms_lfm': 16, 'aniso_lk': 16, 'fcsf_low': 16,
    'dec2': 8, 'dec2_aniso': 8, 'fcsf1': 4, 'dec1': 4, 'basr': 8,
}
r3['dist_params']['port'] = 29643
(OUT_DIR / 'w1_r3_fulldec_basr_gated.yml').write_text(yaml.safe_dump(r3, sort_keys=False))

# R4: Full network (incl. bot_seg) + learnable gates + pure BiLaLoRA diff H2C + 3 local crops
r4 = copy.deepcopy(base)
r4['name'] = 'w1_r4_all_gated_pureh2c_1k8'
r4['network_g']['lora_mode'] = 'pv_all_gated'
r4['network_g']['enable_group_gates'] = True
r4['network_g']['group_ranks'] = {
    'enc': 8, 'bot_seg': 8, 'ms_lfm': 16, 'aniso_lk': 16, 'fcsf_low': 16,
    'dec2': 8, 'dec2_aniso': 8, 'fcsf1': 4, 'dec1': 4, 'basr': 8,
}
r4['train']['clip_guide_opt']['prob_weight'] = 0.0
r4['train']['clip_guide_opt']['h2c_weight'] = 8.5
r4['train']['clip_guide_opt']['num_local_crops'] = 3
r4['train']['antigrain_opt']['hf_inc_weight'] = 3.5
r4['dist_params']['port'] = 29644
(OUT_DIR / 'w1_r4_all_gated_pureh2c.yml').write_text(yaml.safe_dump(r4, sort_keys=False))

print('[WROTE] Wave-1 configs R1..R4 cleanly!')
