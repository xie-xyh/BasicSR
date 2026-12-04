# 017 — 低频残雾微调框架（`PV-LoRA` / `MaritimeLoRA`）：面向真实海雾的跨域适配与多方案探索

> **研究目标**：以合成 OWH 上 100k 预训练的空频双域去雾主干 `ASF-Net`（先用 `014d`，终版迁移至 `015e`）为冻结基座，借助非配对真实海雾/清晰数据与低频微调机制（最终定型为**严格冻结高频路径 + 卷积低秩微调层 + 低频残雾校准头**的 `PV-LoRA` 框架），在 **`OWH/real-test`（500 张真实海雾）** 上全面突破 **FADE↓ / NIQE↓ / BRISQUE↓**，同时维持 **MUSIQ / MANIQA / CLIP-IQA** 与零颗粒、无偏色自然观感，并守住合成域防遗忘底线。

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

## 2. 架构与工程实现（含直观名称对照）

| 直观模块 / 约束名称 | 直观作用说明 | 代码实现 / 配置键 |
|---|---|---|
| **卷积低秩微调层** | 仅挂载在**傅里叶低频滤波**、**十字条形大核**与**中深层跳连**上，支持一键开关、推理期无损合并 | `ConvLoRA2d` (`disable_lora()`, `merge_lora()`) |
| **低频残雾校准头** | `8×8 + 16×16` 双尺度粗网格预测平滑校准强度，实现暗部保护、无偏色的残余白雾消除，物理隔绝高频颗粒 | `ResidualVeilCalibrator` (`lowfreq_physics_veil`) |
| **语义去雾引导** | 同场景配对 + 雾/清/伪影三类识别，杜绝蓝天偏色捷径与沙砾噪点 | `016d-CoOp3` + `CLIPHazePromptLoss(binary_hc_ce=True)` |
| **多尺度结构保持约束** | CLIP-RN101 5 尺度特征通道余弦对齐，放行去雾对比度增强同时锁住船体与岸线几何 | `CLIPRN101PerceptualLoss(loss_type='cosine')` |
| **平滑区防颗粒与防偏色约束** | 仅抑制天空海面平滑区高频噪点、放行船体细节，并约束 RGB 中性偏色 | `AntiGrainGuardLoss(smooth_only_hf=True, neutral_shift_weight=8.0)` |

- **网络**：`basicsr/archs/maritime_lora_arch.py`（`MaritimeLoRANet`）
  - 加载 `014d`（或 `015e`）`params_ema` → 执行 `fold_reparam()` 无损合并全部 5 分支**多方向重参数卷积**（`AnisoRepConv3x3`）→ 完全冻结主干（`015e` 折叠后 4.65M）；
  - 注入零初始化**卷积低秩微调层**（`ConvLoRA2d`，step 0 严格恒等 `0.00e+00`，支持 `disable_lora()` 零显存开销计算冻结参考 $z_0=F_0(x)$，支持 `merge_lora()` 推理期零额外耗时合并）；
  - 原生支持多种挂载模式对照：`physics_4groups`（四低频接口）、`physics_gated`（可学习模块门控）、`dual_lora`（色调/细节双 LoRA）、`full_plus_physics`（含浅层解码器）、`uniform_all`（全网均匀对照），以及 Wave-3/4 新增的严格冻结高频模式 `lowfreq_physics_veil`（`PV-LoRA`）。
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
3. **下一步精进建议（Wave-3 / 迁移 `015e`）**：*(以下原始计划已被 §4.5 的 1:1 原像素深度复核推翻，重构为 Wave-3 CLIP 引导修复路线。)*

---

### 4.5 2026-11-30 — 1:1 原生像素视觉复核与深度根因诊断（推翻 Wave-1/2 视觉误判，重构 Wave-3）

> **纠偏说明**：Wave-1/2 人工目检仅查看了 `eval_017_realtest.py` 生成的 `visual_audit_8scenes.png`（将 1920×1080 原图用 `cv2.INTER_AREA` 缩至 420 px 宽，相当于 4.5× 低通滤波），掩蔽了真实像素级伪影。在 **1:1 原生像素裁切复核** 下，`017a–017h` 虽然 FADE/NIQE/BRISQUE 账面下降，但**实际视觉观感全面劣于未微调的 `014d` 基座**：`017a` 出现亮橙/蓝 ViT-B/32 对抗斑，`017b–017h` 全部在天空/平静水面区域出现**大片彩色沙砾颗粒感（`smoothHF` 暴涨至 `014d` 的 2.0–2.5×）与脏色斑驳**。

#### 1. 颗粒感根因定位：`VGG_style + MSCN_NSS` 联手“造噪刷分”（Goodhart 定律）

在 `real-test`（抽样 25 图）上测量各数据集与模型在平滑区（梯度最低 40% 的天海区域）的高频噪声幅值 `smoothHF`（5×5 高通绝对均值 ×1000）：

| 对象 / 实验 | FADE↓ | NIQE↓ | BRISQUE↓ | 全图 `HF` | 平滑区 `smoothHF` | 1:1 原像素视觉特征 |
|---|---:|---:|---:|---:|---:|---|
| `OWH/Unpaired/clean`（640×480 目标池） | 1.926 | 4.414 | 29.92 | 16.26 | **3.46** | 含波浪/树叶/云纹理与 640p JPEG 纹 |
| `OWH/Mixed/clear`（合成清晰 GT） | 1.156 | 3.694 | 28.79 | 32.00 | 6.57 | 丰富高频边缘 |
| `OWH/real-test` 原雾图（中位 1920×1080） | 5.518 | 6.958 | 54.05 | 6.64 | 0.64 | 70%–90% 面积为平滑雾天与水面 |
| `014d` 基座（未微调） | 3.484 | 6.065 | 47.46 | 9.19 | **1.08** | 干净平滑，仅残雾偏保守 |
| `005c`（图像空间低频 FreqDA） | 2.861 | 5.307 | 38.21 | 9.79 | 1.69 | 温和无颗粒 |
| `017a`（纯 CLIP，无 NSS/VGG_style） | 1.349 | 5.043 | 40.91 | 11.01 | 1.80 | 蓝偏 + 亮橙对抗斑，颗粒远轻于 d/e/f |
| **`017d`（零 CLIP，强 VGG_style+MSCN）** | 1.182 | 4.808 | 39.71 | **17.16** | **2.70（+150%）** | **全场颗粒最重**（证明颗粒主要由非配对统计损失驱动） |
| `017e / 017f / 017g` | 1.45–1.69 | 4.75–4.98 | 40.9–43.7 | 13.8–14.5 | **2.07–2.39（+92%~121%）** | 同样大片彩色沙砾颗粒（即使去掉 `dec1/2` LoRA 仍存在） |

在 `017f` step-0 对 `#145` 平滑雾天区（占 59.7% 面积）做逐损失反向梯度剖析（梯度幅值 ×1e5）：

| 损失项 | Loss 值 | 平滑区总梯度 | 平滑区高频梯度（占比） | 机理问题 |
|---|---:|---:|---:|---|
| **`VGG_style` (`w=0.65`)** | **0.9025** | **32.01** | **28.69（89.6%）** | `relu1_2/2_2` 空间 `std` 强迫空白雾天对齐有波浪/树叶的 640p 清晰图，**第一大造噪源** |
| `CLIP_h2c` (`w=0.18`) | 0.1649 | 15.97 | 12.91（80.8%） | ViT-B/32 全局 `[CLS]` 高频梯度偏重 |
| **`MSCN_NSS` (`w=0.75`)** | 0.1461 | 6.98 | **6.87（98.4%）** | `log(sigma + 1e-3)` 在空白雾天（$\sigma\approx 0.002$）梯度是边缘区的 **33×**，且未像真实 NIQE 那样剔除低锐度天空块，直接用沙砾噪声刷低 NIQE/BRISQUE/FADE |
| `CLIP_prob` (`w=0.12`) | 0.1187 | 5.12 | 4.16（81.3%） | `017a` 在 `w=1.0` 时高达 **47.76**，引发 ViT 32×32 对抗橙斑 |
| `l_vgg_cnt` / `l_hf` / `l_tv` | 0.06 / 0.01 / 0.003 | — | — | `_inst_norm` 除掉方差导致对噪声放大失明；`l_hf/l_tv` 量级比造噪损失小 **20–100×**，完全压不住 |

#### 2. 物理放大量化：LoRA 撬开 `fcsf1` 高频跳连并使 `BASR` 增益高频 `gainHF` 暴涨 **5.05×**

对 `017f` 进行**逐组 LoRA 因果开关**并 hook 拆解输出头 $\hat{J} = G(x)\odot I(x) + B(x)$（以 `#145` 上半幅平滑雾天为例）：
- `014d`（关 LoRA）：`outHF=8.37 | (G*I)HF=7.29 | biasHF=2.12 | gainHF=2.30 | fcsf1_β=0.271`
- `017f`（仅开 `ms_lfm`）：`outHF=14.77 | (G*I)HF=11.76 | biasHF=4.15 | gainHF=7.18 | fcsf1_β=0.411`
- `017f`（全开 ALL）：`outHF=18.88 | (G*I)HF=14.92 | biasHF=5.33 | gainHF=11.61（×5.05！）| fcsf1_β=0.480`
- **架构与 LoRA 挂载隐患**：
  1. `ConvLoRA2d` 中 `eff_rank = min(rank, in_c, out_c)`：而 `basr_head.head`（`36→6`）与 `basr_head.scene_mlp.2`（`18→6`）输出通道仅 6，`rank=8` 直接退化为 **100% 全秩微调**（权重相对漂移高达 `28.96%`，`fcsf1.scene_gate.3` 达 `15.64%`，`ms_lfm.mod.2` 达 `14.05%`）；
  2. 学习率 `lr = 2.5e-4 ~ 3e-4` 远高于官方 BiLaLoRA（`1e-6`，高出 250–300×），导致 `fcsf1` 高频跳连门控被顶开（`0.27 → 0.48–0.60`），浅层噪点经 `basr_head` 逐像素 3×3 卷积放大成高频抖动增益图 $G(x)$，乘到亮雾天 $I(x)\approx 0.8$ 上引爆全图颗粒；
  3. 迁移至 `015e`（含 `basr_g_max=6.0` 与全分辨率残差精修头 `basr_refine`）时，必须严格冻结 `fcsf1`、`dec1`、`dec2`、`basr_head.head` 与 `basr_refine`，仅在低频/全局路径及受低通限频约束的仿射层上适配。

#### 3. `016a` 提示词尺寸/增强错配与语义捷径实证

1. **尺度与增强错配**：`016a` 在 640×480 **整图**上训练，且误开了 `use_rot: true`（50% 垂直翻转 + 90° 转置 + ±90° 旋转 + `0.5–1.5` 拉伸）；而 `017` 训练输入为 `256×256` 随机裁切块外加 `0.65–0.95`（最小 `166×166`）局部子块。实测对真实清晰图 `OWH/Unpaired/clean`，`016a` 误判率 `P(hazy)` 从整图 **`0.1481`** 飙升至 `256` 裁切 **`0.2101`（+42%）**、`170` 子块 **`0.2904`（近 2×）**；
2. **蓝天捷径与噪声盲区**：实测 `016a` 文本嵌入与语义句的余弦差 `sim_clean − sim_hazy` 中，最高的是 **`"a photo with blue sky"`（`+0.2309`）**，远超 `"a clear photo"`（`+0.1787`）与 `"a clear maritime photo"`（`+0.1630`）；且 `"a grainy noisy photo"` 也偏向 `clean`（`+0.1064`），直接向 `014d` 输出叠加 $\sigma=0.04$ 高斯噪点或整体压暗涂蓝，`016a` 的 `P(hazy)` 反而下降（`0.7801 → 0.7714 / 0.7707`）；
3. **代码细节 Bug**：① `maritime_lora_model.py` 中 `syn_replay` 分支调用 `self.net_g(self.syn_lq)` 会覆盖真实雾图的 `bare_net.diagnostics`；② `eval_017_realtest.py` 仅保存 420px 缩略图，缺少 1:1 原像素裁切门控与 `smoothHF` 量化门控；③ 训练裁切 `256×256` 与预训练主干（`512×512`）及测试图（`1920×1080`）感受野严重错配。

#### 4. 为什么公开论文真实场景常见 `NIQE 3.x / BRISQUE 20.x` 而 `OWH/real-test` 基线偏高？

实测揭示两大客观基准差异：
1. **场景与分辨率系统性偏移**：顶会论文（RIDCP / CoA / BiLaLoRA / CORUN）常测于城市道路 **RTTS**（宽 ~500–640 px，建筑/车辆高频边缘密布），而 `OWH/real-test` 是 70%–90% 空白天海的 **1920×1080** 大图。完全无雾的真实清晰海事图 `OWH/Unpaired/clean` 在 `pyiqa` 下本身就是 `NIQE=4.414 / BRISQUE=29.92`。将同一批 30 张 `014d` 输出图仅从原生 1080p 缩到 `640px` 宽，**BRISQUE 直接从 `43.67` 暴降到 `28.22`（−15.45 分）**，`017f` 从 `36.70` 降至 **`24.46`**；
2. **范式本质差异**：公开顶会视觉干净无颗粒的核心，在于**绝不用 `MSCN_NSS` / 浅层 `VGG_style` 硬拉平滑天空方差**，而是依靠 **CLIP Surgery（空间 patch token 去全局偏置）+ RN101 多尺度特征 MSE 感知锁 + 极小学习率 + 稀疏/低频层定位**（CoA / BiLaLoRA / CLIP-LIT）或物理逼真重雾化伪配对（RIDCP / CORUN / PHATNet）。

---

## 5. Wave-3 重构方案：Zero-Shot vs 去偏/抗伪影提示词 + 低频残雾微调（`PV-LoRA`）+ 多尺度结构保持约束

针对上述诊断，本轮 Auto-Research 在 `d533`（双 RTX 3090，全流程严守 `taskset -c 0-7,12-31`）围绕两个核心科学问题推进：
1. **科学问题 A（语义去雾引导探索，落入 `016`）**：海上场景下究竟是 **Zero-Shot 气候正交化海事提示词组**（保持晴/阴/晚霞/海港气候词一致、数学抵消“蓝天捷径”，并引入 **3 类抗伪影自然度维度 `[hazy, natural_clean, artifact_noisy]`**）更优，还是**修复去偏 + 抗伪影负样本训练后的提示词**（`use_rot=false`、尺度对齐、`RN101`/`ViT-B/32` 对照、上下文 token 锚定）更优？先用定量压力测试（雾/清分离度、蓝天欺骗抗性、颗粒噪声惩罚性、局部裁切不变性、对抗橙斑拒识率）直接打分验证；
2. **科学问题 B（零颗粒架构与损失重构，落入 `017`）**：
   - 修复全部管道 Bug（`diagnostics` 覆盖、`480×480` 尺度对齐、`eval_017_realtest.py` 增加 1:1 原像素裁切门与 `smoothHF/gainHF` 指标）；
   - 彻底移除易造噪的统计风格损失（`MSCN_NSS` 与浅层 `VGG_style`），引入 **多尺度结构保持约束（`CLIPRN101PerceptualLoss` 5 阶段非归一化特征锁）**、**CLIP Surgery 密集 patch token 语义引导**、**`RN101` 卷积 CLIP 语义引导** 与 **平滑区防颗粒与防偏色约束**；
   - 新增严格冻结高频的 **`lowfreq_physics`（冻结高频跳连 `fcsf1`、浅层解码 `dec1/dec2`、平滑增益重建头与浓雾精修头，仅适配低频滤波、十字大核、全图行列感知与深层跳连）** 与 **`lowfreq_affine` / `lowfreq_physics_veil`（叠加粗网格平滑校准头）** 微调模式，配合 `1e-5 ~ 3e-5` 温和学习率。

---

## 6. Wave-3 与 Wave-4 Auto-Research 实证结果（基于 `015e` 100k 终版主干，`d533` 双 3090，2026-11-30）

> **实验基座与协议统一**：所有 Wave-3/4 实验均基于已完训的 `015e`（`MaritimeSFNetV2` 100k DDP `params_ema`，官方合成测试 Dense `26.95 dB / 0.9138`、Mist `32.65 dB / 0.9776`、Moderate `30.32 dB / 0.9510`）；严格在 `d533` 双 RTX 3090 上以 `taskset -c 0-7,12-31` 运行；全部核心模型均通过 **500 图 `OWH/real-test` 全量评估（离线完整 `FADE / NIQE / BRISQUE / @640w / MUSIQ / MANIQA / CLIP-IQA / smooth_hf_ratio / RGB shift / Dense-v2 防遗忘`）+ 1:1 原生像素裁切人工目检**。

### 6.1 迭代演进路径：四次关键机制突破

1. **Wave-3A（`017i` Zero-Shot CS-ViT-B/32 vs `017j` 跨池无配对 `016b` RN101，`lowfreq_physics_affine`）——彻底根治颗粒感，暴露两大残余瓶颈**：
   - 架构改为 `lowfreq_physics_affine`（冻结全分辨率高频路径、0 全秩层）并移除 `MSCN_NSS` / `VGG_style` 后，`smooth_hf_ratio` 从 Wave-1/2 的 `2.0–4.6×` 降至 **`0.98×`**，1:1 像素**彻底消除沙砾颗粒与橙色对抗斑**；
   - 但 1:1 差值图与梯度拆解暴露新瓶颈：① 未归一化 `CLIPRN101PerceptualLoss`（`stem+layer1`）与 CLIP 去雾驱动梯度呈强反向冲突（`cos = -0.4655`），把变化幅度锁死在 `dL1 = 0.003–0.007`；② `016b` 跨池训练（`OWI/train` 阴天监控 vs `OWH/Unpaired/clean` 晴天港湾）引入轻度青蓝偏移 `(-0.0057, +0.0033, +0.0089)`，且其伪影类误含 `contrast_crush` 反而把真实物理去雾当成伪影打压（`dPhys35 = +0.0005, dArt = +0.156`）。
2. **Wave-4 核心结构创新——低频残雾校准头（`ResidualVeilCalibrator` / `lora_mode: lowfreq_physics_veil`，9.34 万可训练参数 = `1.97%`，0 全秩层）**：
   - 将原 3 通道仿射校准升级为**暗部保护、消色差、双尺度粗网格（`8×8 + 16×16`）平滑插值的低频残雾校准头**：
     $$y(x) = z(x) + \alpha(x) \cdot \frac{z(x)}{z(x) + 0.08} \cdot \bigl(z(x) - A(x)\bigr)$$
     其中 $A(x)$ 为输入雾图 8×8 平滑亮通道上包络（50% 消色差混合），单标量场 $\alpha(x) \in [-0.08, 0.75]$ 经零点光滑非对称映射零初始化（step-0 精确恒等误差 `0.00e+00`，且 $\alpha'(0) = 0.415 > 0$）。从结构上同时保证：**粗网格平滑零沙砾颗粒 + 亮天空 $z \approx A$ 自动零扰动不压黑 + 单标量消色差杜绝蓝天/青偏捷径**；
   - 配套新增 **平滑区防颗粒与防偏色约束**（`AntiGrainGuardLoss(smooth_only_hf=True, neutral_shift_weight=8.0)`，仅抑制平滑天海高频噪点、放行船体/岸线真实边缘锐化，同时惩罚不平衡 RGB 均值偏色、允许消色差去雾 $\Delta R \approx \Delta G \approx \Delta B < 0$）与多视角裁切（全图 + 2 路中下海平面局部 224 裁切）。
3. **Wave-4 语义去雾引导突破（`016d` 同场景配对 + 雾/清/伪影三类识别）**：
   - 详见 [`research/016_haze_prompt/README.md`](../016_haze_prompt/README.md) §8：用 `OWH/Mixed/train` 同场景配对消除相机/蓝天混杂、剔除 `contrast_crush` 保留纯伪影（颗粒/橙蓝斑/青偏）、并在下游采用二分类雾/清剥离交叉熵（`binary_hc_ce=True`），使 8 场景反向去雾梯度在 **7/7 真实有雾图上 100% 强正向去雾**，在唯一已清晰场景 `#315` 自动回撤。
4. **Wave-4B 多尺度结构保持约束修复：`CLIPRN101PerceptualLoss(loss_type='cosine')`**：
   - `017m / 017n` 验证 `inst_norm`（均值方差归一化）在平滑雾天近零方差通道上会产生 `0.18–0.22` 数值尖峰压制去雾幅度；将其替换为**逐空间位置通道余弦距离 `1 - cos(f_y, f_z, dim=1)`**（有界 `[0, 2]`、绝不爆炸、对对比度与去雾尺度不变、严格锁住船体岸线几何），彻底释放 `017o` 全部真实去雾潜力。

### 6.2 `015e` 基线与 Wave-3 / Wave-4 官方 500 图 `OWH/real-test` 全量对比表

| 实验 | 提示词机制（`CLIP` 骨干） | 适配器与结构锁 | `FADE` ↓ | `NIQE` ↓ | `BRISQUE` ↓ | `NIQE@640w` ↓ | `BRISQUE@640w` ↓ | `MUSIQ` ↑ | `MANIQA` ↑ | `CLIP-IQA` ↑ | 平滑区 `sHF` 比值 | `dark_clip` | RGB 均值偏移 `(R,G,B)` | 合成 `Dense-v2` PSNR (Δ) | 1:1 视觉结论 | SwanLab |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **`015e` 基座** | 无微调（冻结 100k `params_ema`） | — | 2.5166 | 5.2624 | 41.0701 | 5.5203 | 26.5651 | 54.4053 | 0.3701 | 0.4328 | `1.000×` | 0.363% | `(0, 0, 0)` | 26.9537 (`0.00`) | 干净无噪，但远景浓雾/桥塔残雾明显 | — |
| `017i` (W3A) | 纯 Zero-Shot `ZS-Ortho-3c` (`CS-ViT-B/32`) | `lowfreq_affine` + raw `L_clip_MSE` | 2.5431 | 5.2788 | 41.1698 | 5.5546 | 26.6388 | 54.5876 | 0.3720 | 0.4369 | `0.984×` | 0.288% | `(-1,+1,+2)e-3` | 26.8886 (`-0.07`) | 零颗粒但过保守（`dL1=0.003`） | [`eg689c8d`](https://swanlab.cn/@xieyh/dehaze/runs/eg689c8d) |
| `017j` (W3A) | 跨池无配对 `016b-CoOp3` (`RN101`) | `lowfreq_affine` + raw `L_clip_MSE` | 2.4893 | 5.2695 | 41.1637 | 5.5441 | 26.7876 | 54.7944 | **0.3732** | 0.4367 | `0.980×` | **0.252%** | `(-6,+3,+9)e-3` | 26.7857 (`-0.17`) | 零颗粒，但轻微青蓝偏色且偏保守 | [`nkjf2qmn`](https://swanlab.cn/@xieyh/dehaze/runs/nkjf2qmn) |
| `017m` (W4A) | 纯 Zero-Shot `ZS-QA` (`RN101`, 3视角) | `lowfreq_veil` + `inst_norm` MSE | *(val100: 2.3238 vs base 2.3265)* | *(4.9038)* | *(37.41)* | — | — | — | — | — | `0.997×` | — | 消色差 | — | 零颗粒零偏色，受 `inst_norm` 尖峰限幅 | [`inl1xdj8`](https://swanlab.cn/@xieyh/dehaze/runs/inl1xdj8) |
| `017p` (W4B 负对照) | 纯 Zero-Shot `ZS-QA` (`RN101`, 权重 4.0×) | `lowfreq_veil` + `cosine` 锁 | *(val100: 0.9488)* | *(4.9501)* | *(39.06)* | — | — | — | — | — | `1.071×` | 偏高 | 整体压暗 | — | **过度压暗天空（反面消融）**：证明高权 Zero-Shot 失控 | [`206434t1`](https://swanlab.cn/@xieyh/dehaze/runs/206434t1) |
| **`017q` (W4B 校准 ZS)** | **纯 Zero-Shot `ZS-QA` (`RN101`, 校准权)** | `lowfreq_veil` + `cosine` 锁 | 2.3253 | 5.2329 | 41.4714 | 5.4751 | 26.6660 | 54.4495 | 0.3721 | 0.4387 | **`0.995×`** | 0.309% | **`(-27,-27,-27)e-3`** | 26.5786 (`-0.38`) | **1:1 极净无噪零偏色**，温和去雾但 BRISQUE 略升 | [`9koua31j`](https://swanlab.cn/@xieyh/dehaze/runs/9koua31j) |
| **`017n` (W4A 保守 Pareto)** | **同场景配对 `016d-CoOp3` (`RN101`, `binary_hc_ce`)** | `lowfreq_veil` + `inst_norm` MSE | 2.4014 | 5.2315 | 40.8147 | 5.4993 | 26.1800 | 54.5670 | 0.3703 | 0.4343 | **`1.027×`** | 0.429% | **`(-5,-4,-4)e-3`** | **26.8491 (`-0.10`)** | **全部 8 项指标全线胜基座** + 未见彩色沙砾 + Dense-v2 近零遗忘（`-0.10 dB`；完整三子集代价见 018 复核） | [`rs4jvhol`](https://swanlab.cn/@xieyh/dehaze/runs/rs4jvhol) |
| **`017o` (W4B 终极冠军)** | **同场景配对 `016d-CoOp3` (`RN101`, `binary_hc_ce`)** | **`lowfreq_veil` + `cosine` 锁** | **1.7814** (`-29.2%`) | **5.0291** (`-0.233`) | **40.1107** (`-0.959`) | **5.3621** (`-0.158`) | **24.0889** (`-2.476`) | **54.9373** (`+0.532`) | 0.3649 | **0.4788** (`+10.6%`) | **`1.214×`** | 0.558% | **`(-62,-61,-59)e-3`** | 24.2005 (`-2.75`) | **真实去雾通透度显著提升**：桥塔/货轮/浓雾更清晰，未见彩色沙砾或橙斑；部分图存在压暗与局部色温变化，按强适配专用档使用 | [`41of8pmf`](https://swanlab.cn/@xieyh/dehaze/runs/41of8pmf) |

### 6.3 核心科学结论与交付建议

> **018 后续复核修正（2026-12-01）**：本节原先的“终极冠军 / 主力推荐”只表示 017o 在真实 500 图无参考指标和部分强去雾场景中的优势，**不能解释为通用双域冠军**。官方 OWH 2,711 对测试中，017o 的 Dense/Mist/Moderate PSNR 为 `24.0065 / 25.6881 / 25.0598`，015e 为 `26.3822 / 33.0898 / 29.6744`，尤其 Mist 遗忘显著；其部分真实样本还存在压暗和局部色温变化。最新双域对照、两档用途及风险案例统一以 [`research/018_photometric_pt/REPORT.md`](../018_photometric_pt/REPORT.md) 为准。

1. **颗粒感根治已被彻底证实**：从 Wave-1/2 的 `sHF = 2.0–4.6×`（满屏彩色沙砾与对抗橙斑）收敛到 Wave-4 的 `0.995×`（`017q`）/ `1.027×`（`017n`）/ `1.214×`（`017o`），并在 1:1 原像素裁切上目检过关。关键归因：移除 `MSCN_NSS` / `VGG_style` + 冻结高分辨率解码与 `BASR` 全秩头 + 物理消色差低通残余雾幕头 + 通道余弦结构锁。
2. **离线 Zero-Shot vs 训练 Prompt 的最终定论**：
   - **精心设计的离线 Zero-Shot（`017q`：`RN101` 气候匹配 + 清晰对比度 + 色彩自然多属性对 + 物理残余雾幕头）完全可用且零颗粒零偏色**（`FADE 2.52→2.33`、`NIQE 5.26→5.23`、`sHF=0.995×`、`RGB=(-0.027,-0.027,-0.027)`、`Dense-v2 ΔPSNR=-0.38 dB`），且明显优于跨数据集有偏无配对训练的 `016a / 016b`；
   - **但离线 Zero-Shot 的有效工作窗极窄**：权小偏弱（`017q` BRISQUE 略升 `+0.40`）、权大压黑阴天天空（`017p`）；
   - **同场景配对 + 纯伪影训练的 `016d` 提示词（配合 `binary_hc_ce`）在同架构下全面胜出**：`017n` 以仅 `-0.10 dB` 合成代价实现 **8/8 全指标全绿**；`017o` 进一步将真实 `FADE` 压降 **29.2%**（`2.5166 → 1.7814`）、`NIQE` 降至 `5.029`、`BRISQUE@640w` 降至 **`24.09`**（与 RTTS 顶会论文 `20.x` 同量级）、`CLIP-IQA` 暴涨 `+10.6%`（`0.4328 → 0.4788`），在 `#220` 浓雾跨江大桥、`#035` 集装箱船、`#088` 港机、`#145` 浓雾巡逻艇上呈现肉眼可见的通透度跃升。
3. **双档部署交付建议**：
   - **真实海雾强适配展示专用档推荐 `017o`**（`experiments/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1/models/net_g_latest.pth`，93.4k 可插拔参数；`merge_lora()` 只折叠 `ConvLoRA2d`，`ResidualVeilCalibrator` 仍参与前向，不能宣称全模型零额外延迟；存在合成遗忘与部分样本压暗风险）；
   - **合成/真实双域低遗忘均衡档推荐 `017n`**（`experiments/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_2400_B4G1/models/net_g_latest.pth`，合成 `Dense-v2` 保持 `26.85 dB` 几乎零退化，真实 8 项全优于基座）；
   - **零训练提示词离线基线推荐 `017q`**（无需任何 prompt 训练，完全可迁移至无配对新海域）。

---

## 7. 论文代表图 Top20 筛选与整体对比（2026-11-30）

- 选图文档：[`paper_top20/SELECTION.md`](paper_top20/SELECTION.md)；完整精度清单：`paper_top20/selected_top20_all.csv`，三组各 500 图的未删减排名位于 `paper_top20/all500/`。
- 对 `017o / 017n / 017q` 分别筛选：先要求原生分辨率 `FADE / NIQE / BRISQUE` 三项都严格优于 `015e` 基座，再按三项相对改善率的等权均值排序取 Top20；候选数分别为 `292 / 272 / 128`，每张图均按“原雾图 / 未微调基座 / LoRA 后”三联排列。
- 论文主图入口：`results/017_paper_top20/overview/PAPER_MAIN_017o_top20.png`；六场景人工复核精选：`PAPER_RECOMMENDED_017o_6.png`；同场景五列跨模型总览：`CROSS_MODEL_017o_top20.png`；四场景精简版：`PAPER_CROSS_MODEL_4.png`。
- 每组均交付 20 张独立三联图与同坐标 1:1 原像素局部图（`results/017_paper_top20/{panels,native_crops}/`）。指标 Top20 保持客观排序，人工推荐与压暗/偏色/相近场景提示单独记录，不把精选子集用于替换 500 图整体均值。
- 复现脚本：`research/017_maritime_lora/tools/build_top20_comparison.py`；直接读取既有评估 CSV，源文件 SHA256 与总览图哈希见 `paper_top20/manifest.json`。
