# OWH 官方 2,711 对合成图终评

BasicSR `test.py`，RGB、原尺寸、crop_border=0；无旋转或翻转集成。Dense/Mist/Moderate 分别为 905/892/914 对。括号表示相对 015e 的 PSNR 差值。

| 模型 | Dense PSNR / SSIM | Mist PSNR / SSIM | Moderate PSNR / SSIM | 加权 PSNR (Δ) |
|---|---:|---:|---:|---:|
| 015e_MaritimeSFNetV2_OWHscreened_100k_B16G2_official | 26.3822 (+0.0000) / 0.9109 | 33.0898 (+0.0000) / 0.9781 | 29.6744 (+0.0000) / 0.9493 | 29.6991 (+0.0000) |
| 018a_015e_control_8k_official | 26.3933 (+0.0111) / 0.9110 | 33.1015 (+0.0117) / 0.9781 | 29.6913 (+0.0169) / 0.9494 | 29.7124 (+0.0133) |
| 017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_official | 24.0065 (-2.3757) / 0.8947 | 25.6881 (-7.4017) / 0.9587 | 25.0598 (-4.6146) / 0.9299 | 24.9149 (-4.7842) |
| 017n_MaritimeLoRA_PairedCoOp3_Veil_015e_official | 26.2987 (-0.0835) / 0.9101 | 32.4845 (-0.6053) / 0.9762 | 29.4868 (-0.1876) / 0.9484 | 29.4089 (-0.2903) |

## 日志与配置

- `015e_MaritimeSFNetV2_OWHscreened_100k_B16G2_official`：`results/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2_official/test_015e_MaritimeSFNetV2_OWHscreened_100k_B16G2_official_20261201_093910.log`；配置 `options/test/MaritimeSFNet/test_MaritimeSFNet_015e_owh_official.yml`；checkpoint `experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth` (`params_ema`).
- `018a_015e_control_8k_official`：`results/018a_015e_control_8k_official/test_018a_015e_control_8k_official_20261201_095946.log`；配置 `options/test/MaritimeSFNet/test_MaritimeSFNet_018a_control_owh_official.yml`；checkpoint `experiments/probes/probe_018a_015e_control_8k_B16G1/models/net_g_latest.pth` (`params_ema`).
- `017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_official`：`results/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_official/test_017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_official_20261201_095242.log`；配置 `options/test/MaritimeLoRA/test_MaritimeLoRA_017o_owh_official.yml`；checkpoint `experiments/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1/models/net_g_latest.pth` (`params_ema`).
- `017n_MaritimeLoRA_PairedCoOp3_Veil_015e_official`：`results/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_official/test_017n_MaritimeLoRA_PairedCoOp3_Veil_015e_official_20261201_100342.log`；配置 `options/test/MaritimeLoRA/test_MaritimeLoRA_017n_owh_official.yml`；checkpoint `experiments/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_2400_B4G1/models/net_g_latest.pth` (`params_ema`).
