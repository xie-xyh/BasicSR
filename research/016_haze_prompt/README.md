# 016 — OWH 无配对 CLIP 雾提示词初始化

> 目标：复现 CLIP-LiT 阶段一（Prompt Initialization），冻结 CLIP，在 Overwater Haze 的独立有雾/清晰图像池上学习提示词对，导出 CoA 可直接加载的 `haze_prompt.pth`，供后续预训练去雾模型的无监督语义损失使用。

## 1. 方法与原版对应关系

参考实现：[CLIP-LiT](https://github.com/ZhexinLiang/CLIP-LIT)（ICCV 2023 Oral）与 [CoA](https://github.com/YanZhang-zy/CoA)（CVPR 2025）。CoA 明确说明其 haze prompt 训练采用 CLIP-LiT，后续只读取 `embedding_prompt`。

- CLIP：OpenAI `ViT-B/32`，图像编码器和文本编码器全部冻结；内部统一转为 FP32，避免直接优化 FP16 参数的不稳定性。
- 可学习参数：只有 `embedding_prompt`，形状为 `[2, 77, 512]`。两个提示词均由 16 个 `X` token 初始化，完整 token embedding 参与优化，与 CLIP-LiT 一致，而不是只学习自由文本特征向量。
- 类别顺序：`0 = hazy`，`1 = clean`。图像、文本特征均做 L2 归一化，logits 为 `100 * image_features @ text_features.T`，损失为二类交叉熵。
- 训练配置：8000 iter、batch 16、Adam `lr=5e-6`、`weight_decay=0.001`，保持恒定学习率，与 CLIP-LiT 从头初始化提示词的设置一致。
- 加速差异：原版在每个 DataLoader worker 中用 CPU CLIP 提取特征；本实现仅传输预处理图像，在 GPU 的 `no_grad` 中批量提取图像特征，训练目标不变。
- 数据语义：只使用类别标签，不根据文件名配对，也不计算 GT 像素损失，因此属于无配对监督的提示词初始化，而非配对去雾训练。

## 2. 数据准备

原始数据来自 `/home/yxy/xyy/datasets/OverwaterHaze-ACCV2020/train/`，通过 `scripts/data_preparation/setup_owh_unpaired.py` 以目录软链接整理为仓库内路径（无需复制图像）：

```text
datasets/OWH/Unpaired/train/
├── hazy/   # 2090 张，label 0
└── clean/  # 2441 张，label 1
```

重建或核验命令：`python scripts/data_preparation/setup_owh_unpaired.py`。该脚本可重复执行，但不会覆盖已有非软链接目录。

`UnpairedHazePromptDataset` 自动扫描图像，无需复制、重命名或生成配对清单。两个类别分别用固定种子打乱并各留出 5% 验证集，训练/验证路径严格不重叠，不使用官方测试集：

- 训练独立池：1986 hazy + 2319 clean；将较短类别循环采样至 2319，再合并打乱，共 4638 个样本/epoch。
- 验证集：104 hazy + 122 clean，共 226 张，每张仅计算一次。
- 训练增强与 CLIP-LiT 一致：先 LANCZOS resize 到 `256×256`，再独立执行水平/垂直翻转、90° 转置、随机缩放和旋转，最后 resize 到 `224×224` 并使用 CLIP mean/std 归一化。验证不做随机增强。

## 3. 文件与训练

- 网络：`basicsr/archs/haze_prompt_arch.py`
- 数据集：`basicsr/data/unpaired_haze_prompt_dataset.py`
- 训练/验证/保存：`basicsr/models/haze_prompt_model.py`
- 正式配置：`options/train/HazePrompt/train_HazePrompt_016a_owh.yml`
- 独立导出工具：`research/016_haze_prompt/tools/export_haze_prompt.py`

首次运行会把 OpenAI CLIP 权重下载到 `experiments/pretrained_models/clip/ViT-B-32.pt`：

```bash
conda activate basicsr
CUDA_VISIBLE_DEVICES=1 python basicsr/train.py \
  -opt options/train/HazePrompt/train_HazePrompt_016a_owh.yml

# 中断后续训
CUDA_VISIBLE_DEVICES=1 python basicsr/train.py \
  -opt options/train/HazePrompt/train_HazePrompt_016a_owh.yml --auto_resume
```

每 500 iter 在留出集记录 CE、总体准确率、hazy/clean recall 和对应类别平均概率。每 1000 iter 保存轻量 prompt checkpoint；正常结束后清理编号 checkpoint，保留 `net_g_latest.pth`。

## 4. 输出格式与后续使用

训练保存时自动产生：

```text
experiments/016a_HazePrompt_OWHunpaired_8k_B16G1/
├── haze_prompt.pth             # CoA/CLIP-LiT 兼容，最终交付文件
└── models/net_g_latest.pth     # BasicSR 续训/恢复用，仅含 prompt，不重复保存 CLIP
```

`haze_prompt.pth` 的内容为：

```python
{
    'module.embedding_prompt': torch.float16Tensor  # [2, 77, 512]
}
```

FP16 是为了匹配 CoA 原版 CUDA CLIP 的文本编码器 dtype；BasicSR 内部 checkpoint 和训练仍使用 FP32。也可从任意保存的 checkpoint 重新导出：

```bash
python research/016_haze_prompt/tools/export_haze_prompt.py \
  experiments/016a_HazePrompt_OWHunpaired_8k_B16G1/models/net_g_latest.pth \
  experiments/016a_HazePrompt_OWHunpaired_8k_B16G1/haze_prompt.pth
```

后续去雾模型应固定该 prompt，编码去雾结果后最小化 `P(hazy | output)`（或等价地最小化 `1 - P(clean | output)`）。该部分属于 016 后续接入工作，本阶段只负责提示词初始化与导出，不修改任何既有去雾训练损失。

## 5. 实现验证（2026-11-29）

在 `hust` 的 RTX 4090 上使用真实 OWH 数据完成 2 iter 全链路冒烟：数据集扫描/增强、GPU CLIP 前向、CE 反向、Adam 更新、226 张留出集验证、checkpoint 保存与正常收尾均通过。两步后验证 CE 为 `0.691597`、准确率 `0.473451`；这是随机 `X` 初始化附近的冒烟结果，**不是正式 8000 iter 的收敛指标**。

额外断言均通过：

- 可训练参数严格只有 `embedding_prompt`，单次更新最大变化 `5.0068e-6`，被冻结 CLIP 的权重变化为 `0`；
- `haze_prompt.pth` 仅含 `module.embedding_prompt`，形状 `[2,77,512]`、dtype `float16`、文件约 159 KB；BasicSR FP32 checkpoint 约 317 KB；
- 自动导出与独立工具重新导出的张量逐元素完全一致；
- 导出 prompt 可由 `HazePromptLearner.load_prompt()` 恢复，并在 CoA 同款 FP16 CLIP 文本编码路径中输出有限值的 `[2,512]` 特征。

冒烟实验目录已按仓库约定清理；下载的 `experiments/pretrained_models/clip/ViT-B-32.pt` 保留供正式训练使用。

## 6. 正式训练、SwanLab 与官方测试集分类评估

`016a` 已于 2026-11-29 在 `hust` 的 RTX 4090 上完成 8000 iter，训练耗时 **2 分 51 秒**。最终内部留出验证：CE **0.255104**、准确率 **88.4956%**、hazy recall **93.2692%**、clean recall **84.4262%**。核心产物为 `experiments/016a_HazePrompt_OWHunpaired_8k_B16G1/haze_prompt.pth`。

已有 TensorBoard 标量已离线补传至 SwanLab，无需重跑：[`dehaze/mc0wrmb4`](https://swanlab.cn/@xieyh/dehaze/runs/mc0wrmb4)，共 12 个标量、582 个数据点。

使用 `tools/evaluate_haze_prompt.py` 对官方测试集进行零训练分类评估：Mist/Moderate/Dense 各包含成对 hazy/clear，real-test 仅包含 500 张真实雾图；总计 **5922 张**。预处理与训练验证一致，阈值为 `P(hazy) >= 0.5`。结果保存在 `results/016a_haze_prompt_classification/summary.json` 和逐图 `predictions.csv`。

| 测试集 | hazy recall | 平均 P(hazy)（雾图） | clear recall | hazy+clear 总体准确率 |
|---|---:|---:|---:|---:|
| Mist（892 + 892） | **54.93%**（490/892） | 0.5458 | **98.65%**（880/892） | 76.79% |
| Moderate（914 + 914） | **93.44%**（854/914） | 0.8924 | **98.25%**（898/914） | 95.84% |
| Dense（905 + 905） | **99.23%**（898/905） | 0.9757 | **98.34%**（890/905） | 98.78% |
| 三子集合计（2711 + 2711） | **82.70%**（2242/2711） | 0.8062 | **98.41%**（2668/2711） | **90.56%** |
| real-test（500 真实雾图，无 clear） | **97.80%**（489/500） | 0.9263 | — | 不适用 |

结论：平均雾图概率呈 **Mist < Moderate < Dense** 的明确单调关系，且真实海雾召回率较高；但 Mist 有 402/892 被判为 clear，说明当前二分类 prompt 对轻雾不够敏感，不能作为可靠的全浓度雾分类器。real-test 的 97.80% 只是在“该目录全部为真实雾图”前提下的召回率，不代表真实域完整二分类准确率；平均概率也未经过物理雾浓度标定。

复现命令：

```bash
CUDA_VISIBLE_DEVICES=0 python research/016_haze_prompt/tools/evaluate_haze_prompt.py
```

---

## 7. `016b / 016c` 修复与三类抗伪影 CoOp 提示词 + 6 维度 Zero-Shot vs Learned 系统基准（2026-11-30，`d533`）

### 7.1 `016a` 根因修复与三类抗伪影设计

`017` Wave-1/2 的 1:1 原像素复核暴露了 `016a` 的三个关键缺陷：① 误开 `use_rot=true`（垂直翻转/90°旋转破坏海事地平线先验）与整图/裁切尺度错配（256/170 局部裁切误判率暴增 +42%～+96%）；② 自由优化全部 `[2, 77, 512]` 学到了“蓝天捷径”（`"a photo with blue sky"` 区分度 `+0.2309` 远超 `"a clear photo"` `+0.1787`）；③ 二分类结构对**沙砾颗粒噪声**与 **ViT-B/32 对抗橙斑**完全盲区（叠加 $\sigma=0.04$ 噪点甚至能骗低 `P(hazy)`）。

为此在 `016b`（`RN101`）与 `016c`（`ViT-B/32`）中完成五项重构：
1. **零泄漏海雾源**：有雾池换用严格剔除 `real-test` 泄漏的 `datasets/OWI/train`（1,858 张）；
2. **海事正立与尺度对齐**：关闭 `use_rot`/`use_zoom`（仅水平翻转），采用 `crop_size=480` + `bicubic -> 224` 与 `017` 下游预处理逐像素一致；
3. **三类抗伪影监督（`enable_artifact_class: true`）**：动态在清晰海事图上合成第 3 类 `artifact`（彩色/亮度沙砾颗粒、天空霓虹橙蓝对抗斑、青黄脏色斑驳、过度压暗对比度崩塌）；
4. **CoOp 语义锚定上下文学习（`learn_context_only: true`）**：冻结 `<SOS>`、语义类别锚定词（`"hazy foggy maritime photo over water"` / `"clear crisp natural maritime photo over water"` / `"grainy noisy maritime photo with color blotches and artifacts"`）、`<EOS>` 与 padding，仅优化 8 个前缀上下文 token，配合 `prompt_reg_weight=0.1` 防脱流形漂移；
5. **双视觉骨干对照**：同步训练 `RN101`（卷积归纳偏置，无 32×32 ViT 块网格）与 `ViT-B/32`（支持 CLIP Surgery 密集 V-V patch token）。

| 实验 | 骨干 | 训练时长 (`d533` 3090) | 3 类留出验证 Acc | Hazy Recall | Clean Recall | Artifact Recall | SwanLab |
|---|---|---:|---:|---:|---:|---:|---|
| **`016b`** (`RN101_CoOp3`) | `RN101` | 4m 36s | **89.58%** | **89.13%** | 90.16% | 89.34% | [`dehaze/jv72c3aa`](https://swanlab.cn/@xieyh/dehaze/runs/jv72c3aa) |
| **`016c`** (`ViTB32_CoOp3`) | `ViT-B/32` | 4m 44s | **90.77%** | 85.87% | **90.98%** | **94.26%** | [`dehaze/grvykyob`](https://swanlab.cn/@xieyh/dehaze/runs/grvykyob) |

### 7.2 12 路 6 维度提示词科学基准：Zero-Shot vs Weather-Ortho vs CLIP Surgery vs `016b/016c`

使用 `research/016_haze_prompt/tools/benchmark_clip_prompts.py`（`T=25.0`，60 真实雾/清图 + 40 真实 `real-test` + 40 配对合成 Dense 图）零微调评测 6 大维度：
- `AUC↑`：真实 `OWI/val` vs `OWH/Unpaired/clean` ROC-AUC；
- `H2C_cos↑`：真实配对雾→清向量与文本方向 $\Delta t$ 的余弦对齐度；
- `dBlue`：对雾图人为涂蓝后 `P(clean)` 变化（**≤ 0 表示免疫“蓝天捷径”**）；
- `dGrain`：对清晰图加 $\sigma=0.045$ 沙砾噪点后 `P(clean)` 变化（**越负越强力惩罚颗粒感**）；
- `dBlob`：对清晰图天空加霓虹橙斑后 `P(clean)` 变化（**越负越强力拒识对抗斑**）；
- `dCrop480 / dCrop256↓`：整图与 480 / 256 裁切的一致性误差。

| 候选提示策略 | 真实 AUC ↑ | 配对 `H2C_cos` ↑ | `real-test` P(hazy) | 蓝天欺骗 `dBlue` (≤0优) | 颗粒拒识 `dGrain` (越负越优) | 橙斑拒识 `dBlob` (越负越优) | `dCrop480` ↓ | `dCrop256` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ZS-Vanilla (ViT-B/32)`（BiLaLoRA 默认） | 0.846 | +0.1095 | 0.718 | +0.005 | −0.025 | −0.067 | 0.0312 | 0.0568 |
| `ZS-Vanilla (RN101)` | 0.777 | +0.0649 | 0.459 | −0.017 | −0.014 | −0.028 | 0.0241 | 0.0637 |
| **`ZS-Ortho-2c (ViT-B/32)`**（气候正交海事组） | **0.970** | **+0.2337** | 0.681 | +0.010 | −0.026 | −0.076 | 0.0255 | 0.0513 |
| **`ZS-Ortho-2c (RN101)`**（气候正交海事组） | **0.974** | +0.2070 | 0.655 | +0.041 | −0.021 | +0.000 | 0.0219 | 0.0423 |
| `ZS-Ortho-3c (ViT-B/32)`（+3 类伪影 Zero-Shot） | 0.933 | +0.2262 | 0.486 | +0.007 | −0.072 | −0.093 | **0.0191** | 0.0431 |
| `ZS-Ortho-3c (CS-ViT-B/32)`（+CLIP Surgery） | 0.895 | +0.2262 | 0.495 | −0.004 | −0.045 | −0.099 | 0.0229 | 0.0595 |
| `ZS-Ortho-3c (CS-RN101)`（+CLIP Surgery） | 0.962 | +0.1872 | 0.822 | +0.044 | −0.053 | +0.003 | 0.0357 | 0.0670 |
| **`016b-CoOp3 (RN101)`（综合冠军）** | **0.990** | **+0.2845** | 0.833 | **−0.028** | **−0.524** | **−0.510** | 0.0682 | 0.1353 |
| **`016b-CoOp3 (CS-RN101)`**（+CLIP Surgery） | 0.977 | **+0.2845** | **0.973** | **−0.005** | **−0.381** | **−0.350** | 0.0911 | 0.1575 |
| `016c-CoOp3 (ViT-B/32)` | 0.978 | +0.2804 | 0.870 | −0.023 | −0.489 | −0.488 | 0.0786 | 0.2065 |
| `016c-CoOp3 (CS-ViT-B/32)`（+CLIP Surgery） | 0.957 | +0.2804 | 0.502 | **−0.032** | −0.168 | −0.291 | 0.0342 | 0.0849 |

**三条决定性科学结论**：
1. **气候正交化 Zero-Shot 可以大幅拯救朴素 Zero-Shot 的“海面域差”**：在雾/清两端保持相同气候场景词（阴天/晴天/晚霞/海港/暗水），零训练即可将真实 AUC 从 `0.777–0.846` 拉升至 **`0.970–0.974`**、H2C 方向对齐翻 **2.1–3.2×**；
2. **但 Zero-Shot 存在本质盲区——对去雾伪影几乎无免疫力**：即便写出精细的伪影英文描述（`ZS-Ortho-3c`），面对沙砾噪声 `dGrain` 仅 `-0.05 ~ -0.07`，RN101 面对橙色对抗斑 `dBlob ≈ 0.00`，无法阻止下游 LoRA 造噪刷分；
3. **三类抗伪影语义锚定 CoOp（`016b`）兼得两者之长**：以 `RN101` 拿下 **99.0% 真实 AUC**、**`+0.2845` H2C 对齐（朴素 Zero-Shot 的 4.4×）**、**蓝天欺骗负向惩罚（`−0.028`）** 以及 **10× 更强的颗粒/橙斑拒识力（`−0.524 / −0.510`）**；且 `480` 裁切误差（`0.068`）仅为 `256` 裁切（`0.135`）的一半，直接指导 `017` Wave-3 将训练尺寸对齐至 `480×480`。
