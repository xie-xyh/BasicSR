# 017 — MaritimeSFNet-LoRA：面向真实海雾无参考指标突破的多方案自动探索

> **研究目标**：以合成 OWH 上 100k 预训练的高精度 `MaritimeSFNet`（当前先用 `014d`，后续无缝迁移至 `015e`）为冻结基座，借助非配对真实海雾/清晰数据（`OWI` 零泄漏真实雾池 + `OWH/Unpaired/train/clean` 真实清海池）与多种 LoRA/损失范式（`016a/haze_prompt.pth` + BiLaLoRA H2C + 非配对真实 NSS/VGG 统计对齐 + CoA/BiProLoRA 双域回放 + 物理接口定位），在 **`OWH/real-test`（500 张真实海雾）** 上全面突破 **FADE↓ / NIQE↓ / BRISQUE↓**，同时维持 **MUSIQ / MANIQA / CLIP-IQA** 与无偏色自然观感，并守住合成域防遗忘底线。

---

## 1. 基线计分板（`real-test` 500 张 + 合成防遗忘参照）

| 模型 / 方案 | FADE ↓ | NIQE ↓ | BRISQUE ↓ | MUSIQ ↑ | MANIQA ↑ | CLIP-IQA ↑ | 016a P(hazy) ↓ | 合成 Dense PSNR | 视觉质量门 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `real-test` 原始雾图 | 4.3725 | 5.9878 | 47.58 | 53.23 | 0.3899 | 0.4862 | 0.9132 | — | 重度真实海雾 |
| `004a` (DEANetV3-LFM 60k) | 2.4160 | 4.9396 | 33.53 | 52.27 | 0.3515 | 0.3466 | 0.7746 | 24.86 (official) | 轻微蓝紫残雾 |
| `005c` (004a + FreqDA 图像空间) | 2.1760 | 4.9320 | 33.54 | 52.88 | 0.3550 | 0.3560 | — | 23.80 (−1.06) | 温和无偏色 |
| **`014d` 基座 (MaritimeSFNet 100k)** | **2.7537** | **5.4142** | **41.96** | **53.26** | **0.3688** | **0.4531** | **0.7937** | **25.82 (official)** | 合成极强，真实偏保守留残雾 |

**核心诊断**：`014d` 在合成 OWH 上遥遥领先，且深度感知指标（MUSIQ / MANIQA / CLIP-IQA）全面高于 `004a`，但在 `real-test` 上因真实海雾 3.8× 通道离散度与偏蓝大气光，导致 `FADE (2.75)` / `NIQE (5.41)` / `BRISQUE (41.96)` 与 `016a P(hazy) (0.794)` 仍残留大量真实域偏移。LoRA 适配的核心任务即是在**不破坏 `014d` 清晰船体几何与自然色调**的前提下，同步压低 `FADE / NIQE / BRISQUE / P(hazy)`。

---

## 2. 架构与工程实现

- **网络**：`basicsr/archs/maritime_lora_arch.py`（`MaritimeLoRANet`）
  - 加载 `014d`（或 `015e`）`params_ema` → 执行 `fold_reparam()` 无损折叠全部 5 分支 `AnisoRepConv3×3` → 完全冻结 4.555M 主干；
  - 注入零初始化 `ConvLoRA2d`（step 0 严格恒等 `0.00e+00`，支持 `disable_lora()` 零显存开销计算冻结参考 $z_0=F_0(x)$，支持 `merge_lora()` 推理期零额外耗时合并）；
  - 原生支持 5 种挂载模式对照：`physics_4groups`（Ours 物理四接口）、`physics_gated`（BiLaLoRA 式可学习模块门控）、`dual_lora`（PiSA-SR 式色调/细节双 LoRA）、`full_plus_physics`（物理接口 + 解码器轻量适配）、`uniform_all`（全网均匀 LoRA 消融对照）。
- **数据集**：`basicsr/data/unpaired_real_dehaze_dataset.py`（`UnpairedRealDehazeDataset`）
  - 主流读取零泄漏真实雾池 `datasets/OWI/train`（1,858 张，已剔除 `OverwaterHaze-ACCV2020/train/hazy` 与 `real-test` 的 17 对 ORB≥20 近重复泄漏图）；
  - 可选并行采样 `datasets/OWH/Unpaired/train/clean`（2,441 张真实清海图）与合成 OWH 配对回放流；
  - 海事方向保护：默认 `use_hflip: true, use_rot: false`。
- **损失套件**：`basicsr/losses/maritime_lora_loss.py`
  1. `CLIPHazePromptLoss`：CoA/CLIP-LIT 概率损失 + BiLaLoRA（CVPR 2026）方向对齐 $\mathcal{L}_{\text{H2C}}$ + 可选真实清晰质心对齐，支持全图+随机裁剪双视角防 ViT-B/32 块伪影；
  2. `NormalizedVGGStructureLoss`：通道归一化 VGG 内容锁（对齐冻结基座 $z_0$，锁几何不锁去雾）+ 非配对真实清晰域一/二阶特征矩对齐；
  3. `MSCNNaturalnessLoss`：两尺度（1× / 1/2×）可微 MSCN 自然场景统计量对齐（直接面向真实清海图缩小 NIQE/BRISQUE 统计域差）；
  4. `ChromaAndRangeGuardLoss`：色相方向 hinge 护栏（彻底杜绝 `005b` 式青绿偏色）+ 平滑区加权高频噪声护栏（防止天海背景放大噪点拉高 NIQE/BRISQUE）+ 动态范围护栏。
- **训练模型**：`basicsr/models/maritime_lora_model.py`（`MaritimeLoRAModel`），仅保存 LoRA 轻量权重（< 2 MB），完整接入 BasicSR + SwanLab（`project: dehaze`, `mode: online`）。

---

## 3. Auto-Research 并行探索矩阵（`hust` GPU 1 · 48 GB RTX 4090）

### Wave 1：四大正交范式并行基线（同时跑 4 组，单组 3,000 iter，每 600 iter 在 `OWI-val100` 实时记录 FADE/NIQE/BRISQUE 到 SwanLab）

| 编号 | 配置文件 | LoRA 模式 | 核心损失范式 | 核心验证假设 |
|---|---|---|---|---|
| **`017a`** | `train_MaritimeLoRA_017a_clip_h2c.yml` | `physics_4groups` (`r=8`) | `CLIP(prob + H2C)` + `VGG_cnt(norm)` + `Chroma/HF/Range Guard` | 验证纯 `016a/haze_prompt.pth` + BiLaLoRA H2C 在真实海雾上的净去雾力与防偏色稳定性 |
| **`017b`** | `train_MaritimeLoRA_017b_clip_nss.yml` | `physics_4groups` (`r=8`) | `017a` + **真实清海图 `VGG_style` + `MSCN_NSS`** + 温和 `Hinge-DCP` | 验证引入 `OWH/Unpaired/train/clean` 自然场景统计对齐能否实现 `FADE / NIQE / BRISQUE` 三指标同步大降 |
| **`017c`** | `train_MaritimeLoRA_017c_dual_gated.yml` | `physics_gated` (`r=8`) | `017b` + **合成 OWH 每 4 步回放** + `CLIP_clean_align` + 模块门控 | 对标 CoA/BiLaLoRA/BiProLoRA：检验双域稳压 + 自动门控是否拿到最佳真实/合成帕累托前沿 |
| **`017d`** | `train_MaritimeLoRA_017d_nss_phys_dec.yml` | `full_plus_physics` (+`dec1/2` `r=4`) | **零 CLIP**：强 `VGG_style` + `MSCN_NSS` + `Hinge-DCP` + `Dispersion` + 合成回放 | 验证脱离 `016a` 提示词的纯视觉统计/物理路线 + 解码器轻量 LoRA 能否更直接压低 `NIQE / BRISQUE / FADE` |

### Wave 2（依据 Wave 1 实测数据自动迭代）
- 方向 1：挂载位消融（`physics_4groups` vs `full_plus_physics` vs `uniform_all` vs `dual_lora`）与秩/学习率精调；
- 方向 2：若 `016a` 提示词在低残雾区出现梯度钝化，用零泄漏 `OWI/train` + Wave-1 残雾难负样本迭代精炼 `016b/haze_prompt.pth`（CLIP-LIT / BiProLoRA Stage 2），或引入直接对比学习/非提示词纯 NSS+物理基线做交叉验证；
- 方向 3：待 `d533` 上 `015e` 100k 完赛后，一键将胜出 LoRA 配方迁移至 `015e` 终版基座。

---

## 4. 实验记录（持续更新）

*(Wave 1 验证与评测完成后自动回填)*
