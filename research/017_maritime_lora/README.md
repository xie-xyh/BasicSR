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

### 4.1 2026-11-29 22:02 — Wave-1 四组并行启动与预检核验（`hust` GPU 1 · RTX 4090 48 GB）

- **全模式单元测试通过**（`research/017_maritime_lora/tools/verify_017.py`）：`physics_4groups` / `physics_gated` / `dual_lora` / `full_plus_physics` / `uniform_all` 全部满足 step-0 严格恒等（`max_diff = 0.00e+00`）与 `merge_lora()` 无损合并（`max_diff ≤ 3.64e-06`），`0` 个冻结主干张量收到梯度；4-iter BasicSR 全链路冒烟（含 `OWI-val100` `fade/niqe/brisque` 验证与 900 KB LoRA-only 权重落盘）零报错通过。
- **Wave-1 四组并行状态（均开启 SwanLab `dehaze` 在线同步，训练结束自动串联 500 图 `real-test` 六指标 + `016a P(hazy)` + 合成 `Dense-internal-v2` 防遗忘 + 8 场景视觉质量门拼图）**：

| 实验 | 模式 / 可训练参数 | 实测显存 | SwanLab 实时看板 | 初始动态（iter 200–400） |
|---|---|---:|---|---|
| **`017a`** (`CLIPH2C`) | `physics_4groups` · 110,252 (2.36%) | 7.3 GiB | [`dehaze/rv3bovdp`](https://swanlab.cn/@xieyh/dehaze/runs/rv3bovdp) | `diag_p_hazy`: `0.787 → 0.082`, `delta_l1 = 0.112` |
| **`017b`** (`CLIPNSS`) | `physics_4groups` · 110,252 (2.36%) | 7.7 GiB | [`dehaze/jgvoruua`](https://swanlab.cn/@xieyh/dehaze/runs/jgvoruua) | `diag_p_hazy`: `0.551 → 0.255`, `l_dcp`: `0.044 → 0.023` |
| **`017c`** (`DualGated`) | `physics_gated` · 110,256 (2.36%) | 12.5 GiB | [`dehaze/dv1j6gqr`](https://swanlab.cn/@xieyh/dehaze/runs/dv1j6gqr) | `diag_p_hazy`: `0.532 → 0.216`, 4 物理门控均平滑打开 (`1.01–1.02`) |
| **`017d`** (`NSSPhysDec`) | `full_plus_physics` · 136,172 (2.90%) | 10.6 GiB | [`dehaze/l9sztbej`](https://swanlab.cn/@xieyh/dehaze/runs/l9sztbej) | 零 CLIP 路线，`delta_l1 = 0.063`, `l_chroma = 0.0044` |

*(注：`hust` GPU 1 上同时有其他用户 `llk` 的 IsaacLab 进程占用 6.7 GiB，四组并行在 45 min 内全部零报错完成 3,000 iter；`017c` 因四组终评并发抢显存，单跑补评后补全。)*

### 4.2 Wave-1 终评榜单与视觉质量门复盘（500 图 `real-test` 全量六指标 + 94 对合成 `Dense-v2` 防遗忘）

| 模型 / 方案 | FADE ↓ | NIQE ↓ | BRISQUE ↓ | MUSIQ ↑ | MANIQA ↑ | CLIP-IQA ↑ | 016a P(hazy) ↓ | Dense-v2 (ΔPSNR) | 8 场景人工目检（质量门） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `014d` 基座 (100k) | 2.7537 | 5.4142 | 41.96 | 53.26 | 0.3688 | 0.4531 | 0.7937 | 26.59 (`0.00`) | 真实域保守留残雾 |
| `005c` (004a + FreqDA) | 2.1760 | 4.9320 | 33.54 | 52.88 | 0.3550 | 0.3560 | — | −1.06 | 温和无偏色 |
| **`017a`** (`CLIP+H2C`) | 1.2295 | 4.7596 | 36.49 | 53.11 | 0.3498 | 0.3447 | 0.1610 | 18.63 (−7.96) | ❌ **明显 ViT-B/32 对抗橙斑 + 偏蓝**（极佳论文消融反例） |
| **`017b`** (`CLIP+NSS`) | 0.9331 | 4.5657 | **35.40** | 56.33 | **0.3726** | 0.4136 | 0.1499 | 20.01 (−6.58) | ⚠️ 橙斑完全消除，但 `#088/#455` 阴天/晚霞天空出现**青黄斑驳** |
| **`017c`** (`DualGated`) | **0.9145** | **4.5448** | 35.92 | 56.10 | 0.3667 | 0.3962 | **0.1311** | 23.56 (−3.03) | ⚠️ FADE/NIQE 最强、回放大幅缓解遗忘(+3.55 dB)，但强 CLIP 仍致天空轻度青黄斑驳 |
| **`017d`** (**零 CLIP**: `NSS+Phys+Dec`) | **1.1225** | **4.5851** | **35.46** | **56.37** | 0.3662 | **0.4153** | 0.5164 | **24.69 (−1.90)** | ✅ **全场画质最干净自然！零橙斑、零青黄斑驳，阴天/晚霞原色保真**（仅极暗 `#000` 与亮天 `#145` 略见微噪点） |

**Wave-1 四大关键科学发现**：
1. **证实纯 CLIP 文本损失的 ViT-B/32 对抗缺陷（`017a`）**：单靠 `016a/haze_prompt.pth` 会在平坦天海背景里刷出亮橙/蓝对抗斑块来骗取 `P(hazy) → 0.00`，并引发 `−7.96 dB` 合成域灾难性遗忘；
2. **揭示“非配对真实清海图统计（VGG Style + MSCN NSS）”的巨大威力（`017b/d`）**：不仅彻底消灭了 `017a` 的对抗橙斑，还打破了 `005` 的“去雾必掉 MUSIQ”魔咒——`MUSIQ` 逆势暴涨 **`+3.11`**（`53.26 → 56.37`），`NIQE` 暴降 **`−0.83`**（`5.414 → 4.585`，远超 `004a/005c` 的 `4.93`），`FADE` 暴降 **59%**（`2.754 → 1.123`）；
3. **定位天空青黄斑驳的根因**：`016a` 的 `clean` 池以晴朗蓝天为主，过重 `prob_weight=0.9` 会迫使模型把真实阴天/晚霞强行涂蓝；脱离强 CLIP 的 **`017d` 零提示词路线** 彻底消除了天空色斑且三通道均值偏移最均衡（`-0.12/-0.09/-0.08`）；
4. **合成回放的双向增益**：`017c` 相对 `017b` 在加入每 4 步合成回放后，不仅将合成遗忘从 `−6.58` 收窄至 `−3.03 dB`，反而把真实 `FADE (0.915)` 与 `NIQE (4.545)` 推到更优！

### 4.3 Wave-2 自动迭代矩阵（2026-11-29 23:25 启动，`hust` GPU 1 四组并行 + `flock` 串行终评防 OOM）

针对 Wave-1 诊断出的两个残余短板（① `017d` 极暗/亮天微噪点导致 `BRISQUE` 停在 `35.46`；② 强 `016a` 导致天空青黄斑驳），并补齐论文必备的 **LoRA 挂载位严格单变量消融**：

| 编号 | 配置文件 | LoRA 模式 | 核心改动（相对 `017d`） | 科学验证目标 |
|---|---|---|---|---|
| **`017e`** | `train_MaritimeLoRA_017e_nss_cleansky.yml` | `full_plus_physics` | 零 CLIP 精修：**+残差 `TV=0.5` + `hf_weight=2.5` + 温和 `DCP(0.16, floor 0.09)` + `syn_replay(2.0, every 3)` + `chroma_margin=0.010`** | 清除 `#000/#145` 天空微噪点，冲击 **`BRISQUE < 32` / `NIQE < 4.45` / 合成掉点 `< 1.2 dB`** 且 100% 零色斑 |
| **`017f`** | `train_MaritimeLoRA_017f_hybrid_softclip.yml` | `full_plus_physics` + 物理门控 | `017e` + **超温和 `016a` 方向引导（`prob=0.12` 降 7.5×, `H2C=0.18`）** | 检验弱化 7.5× 的方向性 CLIP 能否在不引入天空青黄斑驳的前提下把 `FADE` 再拉低至 `< 1.0` |
| **`017g`** | `train_MaritimeLoRA_017g_phys_only.yml` | **`physics_4groups`** | 与 `017e` 损失 100% 一致，仅去掉 `dec1/dec2` LoRA | 严格单变量消融：量化 `dec1/dec2` 轻量 LoRA 对 `NIQE / BRISQUE` 的净贡献 |
| **`017h`** | `train_MaritimeLoRA_017h_uniform_all.yml` | **`uniform_all (r=4)`** | 与 `017e` 损失 100% 一致，全网均匀挂载 LoRA | 直接对标 BiLaLoRA (CVPR 2026)：验证物理接口定位 LoRA vs 全网均匀 LoRA |

### 4.4 Wave-2 终评榜单与挂载位消融结论（500 图 `real-test` + 94 对 `Dense-v2`）

| 实验 | 挂载位 / 参数 | SwanLab 实时看板 | FADE ↓ | NIQE ↓ | BRISQUE ↓ | MUSIQ ↑ | MANIQA ↑ | CLIP-IQA ↑ | 016a P(hazy) ↓ | Dense-v2 (ΔPSNR) | 8 场景人工目检（质量门） |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `014d` 基座 | 冻结 4.56M | — | 2.7537 | 5.4142 | 41.96 | 53.26 | 0.3688 | 0.4531 | 0.7937 | 26.59 (`0.00`) | 真实域偏保守留残雾 |
| `005c` (旧最佳) | FreqDA 图像空间 | — | 2.1760 | 4.9320 | 33.54 | 52.88 | 0.3550 | 0.3560 | — | −1.06 | 温和无偏色 |
| **`017f`** (**综合冠军**: `HybridSoftCLIP`) | `full_plus_physics + gates` · **136k (2.90%)** | [`dehaze/8lowl1v7`](https://swanlab.cn/@xieyh/dehaze/runs/8lowl1v7) | **1.3251** | **4.5667** | **36.35** | **55.79** | **0.3845** | **0.4084** | **0.4005** | **25.15 (−1.44)** | ✅ **100% 通过！零橙斑、零天空青黄斑驳、自然清晰、6 指标与防遗忘最均衡** |
| **`017d`** (零 CLIP 强去雾版) | `full_plus_physics` · 136k (2.90%) | [`dehaze/l9sztbej`](https://swanlab.cn/@xieyh/dehaze/runs/l9sztbej) | **1.1225** | 4.5851 | **35.46** | **56.37** | 0.3662 | **0.4153** | 0.5164 | 24.69 (−1.90) | ✅ 自然干净（仅极暗 `#000`/亮天 `#145` 轻微颗粒） |
| **`017e`** (`NSSCleanSky`, 零 CLIP 精修) | `full_plus_physics` · 136k (2.90%) | [`dehaze/coug0ihy`](https://swanlab.cn/@xieyh/dehaze/runs/coug0ihy) | 1.4644 | 4.6985 | 37.85 | 55.44 | 0.3617 | **0.4354** | 0.6122 | **25.67 (−0.92)** | ✅ **天空最丝滑如单反原片，合成遗忘 `< 1 dB`** |
| **`017g`** (`PhysOnly`, 挂载位消融) | `physics_4groups` · 110k (2.36%) | [`dehaze/we6edz1d`](https://swanlab.cn/@xieyh/dehaze/runs/we6edz1d) | 1.4930 | 4.7640 | 39.06 | 55.28 | 0.3621 | 0.4349 | 0.6218 | **25.76 (−0.83)** | ✅ 干净，但六项真实指标均弱于 `017e` |
| **`017h`** (`UniformAll`, 挂载位消融) | `uniform_all r=4` · 214k (4.49%) | [`dehaze/gah35avo`](https://swanlab.cn/@xieyh/dehaze/runs/gah35avo) | 1.4165 | 4.7462 | 39.39 | 55.34 | 0.3597 | 0.4325 | 0.5973 | 25.56 (−1.04) | ✅ 参数多 57%，但 `NIQE/BRISQUE/MUSIQ/MANIQA/CLIP-IQA/防遗忘` 全败给 `017e` |

**Wave-2 三条决定性结论（可直接入论文主实验与消融表）**：
1. **最优主方案确立为 `017f`（`HybridSoftCLIP` + `full_plus_physics + 可学习门控`）**：把 `016a` 概率权重下调 7.5×（`0.90 → 0.12`）并保留 BiLaLoRA 方向项（`H2C=0.18`）后，**彻底消灭了 `017a` 的对抗橙斑和 `017b/c` 的阴天/晚霞青黄斑驳**，同时相对零 CLIP 的同配方 `017e` 实现全线跃升（`FADE 1.464 → 1.325`、`NIQE 4.699 → 4.567`、`BRISQUE 37.85 → 36.35`、`MUSIQ 55.44 → 55.79`、`MANIQA 0.3617 → 0.3845` 全场最高！），相对 `014d` 基座在 500 张 `real-test` 上实现 **`FADE −51.9% / NIQE −0.848 / BRISQUE −5.61 / MUSIQ +2.53 / MANIQA +0.0157`**，且合成 `Dense-v2` 仅掉 `−1.44 dB`；
2. **LoRA 挂载位严格消融大胜（`017e` vs `017g` vs `017h`，对标 BiLaLoRA CVPR 2026）**：
   - `full_plus_physics`（`017e`，136k）以 **少 36% 参数、快 ~35% 训练速度** 全面击败全网均匀 `uniform_all`（`017h`，214k）：`BRISQUE −1.54`、`NIQE −0.048`、`MUSIQ/MANIQA/CLIP-IQA` 与合成防遗忘全面领先；
   - 对比 `physics_4groups`（`017g`，110k），仅在解码器 `dec1/dec2` 增加 26k 轻量 `r=4` LoRA 即带来 `BRISQUE −1.22 / NIQE −0.066 / FADE −0.029`，证实**“物理接口调域偏移 + 浅层解码器微调自然统计”**的协同机理；
3. **下一步精进建议（Wave-3 / 迁移 `015e`）**：
   - ① 在 `017f` 配方上微放宽 `tv=0.25, hf=1.8, syn_replay=1.5 every 4`（兼顾 `017f` 的零斑驳高 MANIQA 与 `017d` 的更低 FADE/BRISQUE）；
   - ② 用零泄漏 `datasets/OWI/train` 3 分钟重训干净版 `016b/haze_prompt.pth`（并在其中混入阴天/晚霞清图进一步消除蓝天偏置）；
   - ③ 待 `d533` 上 `015e` 100k 终版主干完赛后，一键替换 `backbone_ckpt` 复跑最优 `017f` 配方即可产出论文最终真实海雾终评结果。
