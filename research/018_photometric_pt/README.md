# 018 — 015e 光度域随机化续训探针（Gamma / 轻噪声）

> 目的：在保留 015e 合成域能力的前提下，验证 **hazy-only 亮度/Gamma 域随机化**能否缓解合成 OWH 与真实海雾之间的曝光差异。首轮只比较“额外续训”与“额外续训 + Gamma”，不在同一轮混入噪声、JPEG、深度重雾化或 LoRA。

## 1. 实验依据与固定约束

- `research/005_sim2real/channel_stats.csv` 的亮度均值：Dense hazy `0.746`、Moderate hazy `0.720`、Mist hazy `0.661`，real-test 为 `0.605`。这些统计用于提出假设，**不用于从 real-test 反向选择 checkpoint 或反复调参**。
- OWH 已包含 Mist / Moderate / Dense，首轮不再扩大雾浓度范围。
- `015d` 单变量实验证明关闭旋转/上下翻转带来 Dense `+0.872`、Mist `+0.673`、Moderate `+0.577 dB`（`research/015_dense_upper_bound/README.md` §3.3）。本系列固定 `use_hflip: true, use_rot: false`。
- 原始 OWH 图片和清单只读；所有光度增强均在 DataLoader 中在线完成，不落盘覆盖原图，也不修改 GT。

## 2. 探针分组

| 组别 | 配置 | 唯一实验变量 | 状态 |
|---|---|---|---|
| **018a / C0** | `probe_018a_control.yml` | 015e 在原 OWH 上继续训练，排除“额外训练本身”的影响 | **8k 完训**；SwanLab 已同步至 8002 |
| **018b / C1** | `probe_018b_gamma.yml` | 仅增加 hazy-only 对数均匀 Gamma | **4k 止损**；连续两点未通过晋级门 |
| **018c / C2** | `probe_018c_gamma_noise.yml` | Gamma + 低强度灰度噪声 | **不启动**；Gamma 主假设未通过 |

三组公共设置：

- `MaritimeSFNet` 与 015e 完全同构，仅将 activation checkpointing 用于单卡 `bs=16` 的显存控制；每组 `num_gpu=1, batch_size_per_gpu=16`，有效 batch 16，A/B 可在两张 3090 上并行。
- 从 `experiments/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2/models/net_g_latest.pth` 以 `param_key_g: params_ema`、`strict_load_g: true` 加载。
- **这是 weight-only 初始化，不是恢复旧训练状态**：`resume_state: null`，优化器、scheduler 与 EMA 重新初始化，禁止 `--auto_resume` 作为首次启动方式。
- Adam `lr=5e-5`，`betas=[0.9,0.99]`，8k 余弦到 `1e-6`，warmup 500，`total_iter=8000`，`ema_decay=0.999`。
- 损失保持 `L1(1.0) + BandBalancedFFTLoss(1.0) + GradientLoss(0.2)`，训练清单、裁剪、种子与验证清单不变。

## 3. 增强定义

### 018a

`photometric_opt: null`，执行路径与原 `PairedImageDataset` 完全一致。

### 018b

```yaml
photometric_opt:
  gamma:
    prob: 0.5
    range: [0.75, 2.0]
    log_uniform: true
```

`I_aug = clip(I ** gamma, 0, 1)`。Gamma 在对数空间均匀采样：小于 1 提亮，大于 1 压暗；约一半样本保持不变，天然形成原域回放。增强发生在配对裁剪和水平翻转之后、BGR→RGB tensor 转换之前，只作用于 `lq`，GT 不变。

### 018c（候选，未启动）

在 018b 基础上，以 `prob=0.2` 添加 `sigma∈[0.0039,0.0118]`（约 `1–3/255`）的**单通道灰度高斯噪声**，三通道共享同一份噪声。JPEG 接口虽然已支持，但首轮与候选配置均未启用。

## 4. 验证指标与 SwanLab 传输

每 2000 iter 验证一次：

- `OWH-Dense-internal-v2`（94 对）、`OWH-Mist-internal-v2`（94 对）、`OWH-Moderate-internal-v2`（95 对）：PSNR / SSIM；
- `OWI-val100`：FADE / NIQE / BRISQUE。

`SRModel` 现支持每个验证数据集用自己的 `metrics` 覆盖 `val.metrics`，默认配置行为不变；因此有 GT 与无 GT 数据不会误用彼此的指标。

探针配置中的 `use_swanlab: false` **不代表不做云端传输**：它用于避免框架内重复初始化。启动器沿用 `research/011_wavelet_unet/tools/start_swanlab_bridge.sh`，将 `tb_logger/probes/<name>` 的标量持续上传至 SwanLab **`dehaze-probes`（online）**。训练结束后桥接器执行 `swanlab.finish()`。

| 组别 | SwanLab 链接 | 本地桥接日志 |
|---|---|---|
| 018a | [`dehaze-probes/ql9ximu8`](https://swanlab.cn/@xieyh/dehaze-probes/runs/ql9ximu8) | `run_018a_control/swanlab/console.log` |
| 018b | [`dehaze-probes/j6ui20ue`](https://swanlab.cn/@xieyh/dehaze-probes/runs/j6ui20ue) | `run_018b_gamma/swanlab/console.log` |

## 5. 数据与产物保存

每组产物分为两类：

1. **BasicSR 正式训练产物**：`experiments/probes/<name>/`
   - `models/`：每 1000 iter 保存含 `params` 与 `params_ema` 的权重；
   - `training_states/`：每 1000 iter 保存优化器、scheduler、iter 等完整续训状态；
   - 训练日志与启动配置副本。正常完训后的自动清理遵循仓库约定，只保留 `net_g_latest.pth`。
2. **探针运行证据**：`research/018_photometric_pt/run_<组别>/`
   - `console.log`：完整训练与验证日志；
   - `probe.yml`：启动配置副本；
   - `source.sha256`：网络、模型、数据集与增强实现哈希；
   - `data_manifest.sha256`：训练清单和 OWI-val100 清单哈希；
   - `pretrain.sha256`：015e 初始权重哈希；
   - `revision.txt`：Git commit；
   - `swanlab/`：桥接器日志与运行记录。

TensorBoard 标量位于 `tb_logger/probes/<name>/`，SwanLab 本地缓存位于 `swanlog/`。跨机器同步代码和研究记录走 Git；权重、评估图与看板产物使用 `scripts/sync_experiments.sh`，需要训练中间状态时加 `--full`。

## 6. 验证、启动与续跑

```bash
# 配置/增强静态检查
/home/xieyuhang/miniconda3/envs/basicsr/bin/python research/018_photometric_pt/verify_probe.py --config-only

# A/B 两卡实际 4-iter 冒烟：数据→015e 严格加载→混合验证→保存→EMA 重载
/home/xieyuhang/miniconda3/envs/basicsr/bin/python research/018_photometric_pt/verify_probe.py

# 首轮启动（d533；启动器默认 taskset -c 0-7,12-31）
bash research/018_photometric_pt/launch_probe.sh 0 \
  research/018_photometric_pt/probe_018a_control.yml \
  research/018_photometric_pt/run_018a_control
bash research/018_photometric_pt/launch_probe.sh 1 \
  research/018_photometric_pt/probe_018b_gamma.yml \
  research/018_photometric_pt/run_018b_gamma
```

冒烟产物验证成功后自动删除，结果保留在 `verification.json`。正式探针若异常中断，使用相同配置和新的 run 目录，并追加 `--auto_resume`，从最近的 `.state` 恢复。

## 7. 晋级门与后续操作

先比较 018a 与 018b 的同一验证点，不使用 real-test 选模：

1. OWI-val100 FADE 相对 018a 有明确下降（建议至少约 10%）；
2. 平均压暗、RGB 偏移和 1:1 天海区域没有恶化，平滑区不出现新增颗粒；
3. 合成 Dense PSNR 相对 018a 降幅不超过 0.3 dB，Mist/Moderate 不出现明显系统性退化；
4. 仅在 Gamma 有效且仍存在明确相机噪声/压缩问题时启动 018c。若 Gamma 无效，不继续叠加噪声，先复盘亮度分布与数据映射。

后续正式基座是否从头重训，由 018a/b 的结果决定；胜出配方再进入 20k–30k 继续预训练或 60k–100k 正式重训，LoRA 仍放在更强基座之后。

## 8. 实验日志

- 配置、启动器与研究文档已建立；`verification.json` 记录静态检查、增强单元测试、GT 不变性及 A/B 双卡冒烟结果。
- **2026-11-30 22:02 验证通过**：018a 在 GPU 0、018b 在 GPU 1 分别完成 4-iter 全链路冒烟，015e `params_ema` 严格加载、OWH 配对 + OWI 无 GT 混合验证、权重保存与 EMA 严格重载均通过；冒烟产物已清理。
- **2026-11-30 22:04 首轮启动**：018a 在 GPU 0、018b 在 GPU 1 运行，配置副本、源码/清单/权重 SHA256、训练日志和 SwanLab 桥接证据分别保存于 `run_018a_control/` 与 `run_018b_gamma/`。云端 run 为 `ql9ximu8`（018a）与 `j6ui20ue`（018b），最终结果按同验证点对照填写。
- **首批传输已核实**：两组均在 iter 100 写入 TensorBoard 标量，桥接日志分别记录 `synced 1 steps, latest=100`，确认云端并非仅创建空 run。2k 初步对照与替代路线见 §9。


---

## 9. 2k 初步结果与 018d 监督伪配对替代路线

### 9.1 Gamma 首点未通过晋级门

| 模型 | Dense PSNR | Mist PSNR | Moderate PSNR | OWI FADE↓ | OWI NIQE↓ | OWI BRISQUE↓ |
|---|---:|---:|---:|---:|---:|---:|
| 018a 控制 @2k | 26.9529 | 32.6251 | 30.3406 | 2.3079 | 4.9135 | 37.2907 |
| 018b Gamma @2k | 26.4454 | 31.2607 | 29.6279 | 2.6626 | 4.9662 | 37.0311 |

Gamma 首点真实 FADE 相对控制组恶化约 15.4%，三个合成子集同时下降，未满足 §7 的晋级条件。该结果只代表 2k 早期趋势，继续保留到后续检查点复核；**018c 不启动**。多模态复核已保存：

- `results/018_photometric_pt/owi_2k_visual.png`（8 个 OWI 场景全图）
- `results/018_photometric_pt/owi_2k_visual_native1to1.png`（同坐标原像素局部）

目前视觉差异小于指标差异，未见新增颗粒，但也未见稳定的真实去雾收益。若后续连续两个验证点满足“真实 FADE 恶化 >10% 且 Dense PSNR 降幅 >0.3 dB”，`tools/monitor_gamma.py` 将保留断点、停止 018b、写入 `gamma_monitor_decision.json`，随后自动启动 018d；否则继续训练，避免仅凭单点误杀。

**4k 止损已执行**：018b `FADE=2.7985`（控制组 `2.3159`，恶化 20.8%），Dense PSNR `26.3325`（控制组 `27.0095`，低 0.677 dB）。018b 已在保存 4k 权重后停止，018d 随后启动。监控另修复了两个时序边界：验证尚未写全时不得判为继续，以及停止后必须等待显存实际释放再启动新任务。018d 原生 SwanLab：[`dehaze-probes/sxuq3s0i`](https://swanlab.cn/@xieyh/dehaze-probes/runs/sxuq3s0i)。

### 9.2 替代假设：筛选后的教师伪配对 + 监督 LoRA

不再叠加同类 CLIP-LoRA，新增 **018d**（`probe_018d_pseudo_lora.yml`）：以官方 BiLaLoRA **Base**（不是 Base+LoRA）为教师，只对 `datasets/OWI/train` 生成伪清晰图，real-test 不参与教师推理、筛选或训练。

- 教师权重：`/home/xieyuhang/Learn/BiLaLoRA/weight/Base.pth`，SHA256 `f30f27deb2f1932cdb10f1d1645e6306d337b21fd5e2932036e97b81c96fd616`；
- 生成器：`tools/generate_pseudo_bila.py`；原尺寸 PNG 位于 `datasets/OWI/pseudo_bila_base/`，元数据位于 `datasets/OWI/pseudo_bila_base_metadata.json`；
- 筛选器：`tools/audit_pseudo_bila.py`，仅使用 OWI 训练池统计，按亮度变化、饱和度变化、B−R 偏移和暗部截断的鲁棒/绝对门限拒绝异常教师标签；
- 总计 1858 张，**接受 1609 / 拒绝 249**。逐图记录为 `pseudo_bila_audit.csv`，拒绝清单为 `pseudo_bila_rejected.txt`，汇总为 `pseudo_bila_audit_summary.json`。`nt_103` 等明显蓝色强化教师输出已被排除。接受/拒绝各 4 组的多模态审计见 `results/018_photometric_pt/pseudo_audit_sheet.png`；接受侧仍有个别强色彩样本，故训练继续保留内容与颜色约束。

018d 不使用 CLIP 方向损失，采用 `lowfreq_physics_veil`、伪配对 `L1(1.0)`、RN101 余弦内容锁、抗颗粒/颜色/范围约束和每 4 步合成回放，预算 4k、batch 4、单卡。`UnpairedRealDehazeDataset` 新增同 stem 伪 GT 同步裁剪/翻转，`MaritimeLoRAModel` 在收到 GT 时实际计算 `pixel_opt`；旧 017 无 GT 训练路径不变。

- 数据与 2-iter 全链路验证已通过，见 `pseudo_verification.json`：1609 对读取正常、拒绝清单生效、`l_pix` 正常反传、LoRA EMA 保存/重载通过，临时冒烟产物已清理。
- 启动器：`launch_pseudo_lora.sh`，检查数据审计文件、探针目录、断点频率和原生 SwanLab `dehaze-probes`；待 GPU 空位后启动并补充 run 链接。

这条路线用于检验“经过颜色/曝光筛选的监督伪配对，是否比纯无配对语义引导更稳定”。后续仍与 017n/o 的 CLIP 路线及 018a/b 同协议比较，不能预先把教师输出当成真实 GT。

**018d @500 首点**：Dense PSNR/SSIM `26.8288 / 0.9135`，OWI `FADE=2.4412, NIQE=4.9129, BRISQUE=37.3375`。合成遗忘尚小，真实 FADE 尚未超过控制组。8 场景全图与 1:1 复核见 `results/018_photometric_pt/owi_018d_500_visual*.png`，未见明显蓝色复制或新增颗粒，继续观察至 1k/2k。

**018d 在 2k 停止并切换 018e**：`FADE=2.5909`、Dense PSNR `26.6261`，连续多个点差于 500，继续训练已呈教师风格过拟合与遗忘扩大趋势。018e 从 018d@500 重启，改为 `lr=5e-5`、`pixel_opt=0.5`、`syn_replay=2.0`，原生 SwanLab 为 [`dehaze-probes/mr8s6cbh`](https://swanlab.cn/@xieyh/dehaze-probes/runs/mr8s6cbh)。

**018e @500**：`FADE=2.4328`，Dense PSNR `26.8863`，较 018d@500 分别改善 `0.0084` 与 `0.0575 dB`，保守配方暂时遏制遗忘，但真实表现尚未超过控制组，继续观察至 1k/2k。

**018e @2k 完训**：`FADE=2.4364`，Dense PSNR/SSIM `26.9066 / 0.9138`，总体稳定且合成指标为本伪配对路线内最高。最终权重为 `experiments/probes/probe_018e_015e_PseudoBase_LoRAConservative_2k_B4G1/models/net_g_latest.pth`；500 图六指标与 1:1 审计已完成，见 §10。

---

## 10. 500 图真实终评、8k 控制与最终视觉复核

018a 已正常完成 8k，退出码 0；正常清理后保留 `net_g_latest.pth`。8k internal-v2 为 Dense `27.0199 / 0.9140`、Mist `32.6895 / 0.9777`、Moderate `30.3136 / 0.9510`，OWI-val100 为 `FADE=2.3385, NIQE=4.9081, BRISQUE=37.3236`。SwanLab `ql9ximu8` 已同步到 8002，桥接日志记录 `Upload complete: 36945 records`。

两组真实 500 图终评已完成，与既有候选的同协议对照如下；Dense 为 94 对 internal-v2，括号统一为相对 015e 的差值。

| 模型 | FADE↓ | NIQE↓ | BRISQUE↓ | MUSIQ↑ | MANIQA↑ | CLIP-IQA↑ | sHF | Dense PSNR (Δ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 015e | 2.5166 | 5.2624 | 41.0701 | 54.4053 | 0.3701 | 0.4328 | 1.000 | 26.9537 (0) |
| 017n | 2.4014 | 5.2315 | 40.8147 | 54.5670 | 0.3703 | 0.4343 | 1.027 | 26.8491 (-0.1046) |
| 017o | **1.7814** | **5.0291** | **40.1107** | **54.9373** | 0.3649 | **0.4788** | 1.214 | 24.2005 (-2.7532) |
| 017q | 2.3253 | 5.2329 | 41.4714 | 54.4495 | 0.3721 | 0.4387 | 0.995 | 26.5786 (-0.3751) |
| 018a @8k | 2.5437 | 5.2821 | 41.1598 | 54.3796 | 0.3705 | 0.4328 | 0.992 | 27.0199 (+0.0662) |
| 018a @6k | 2.5213 | 5.2769 | 41.1340 | 54.3746 | 0.3705 | 0.4328 | 0.994 | 27.0184 (+0.0647) |
| 018e @2k | 2.6011 | 5.2671 | 41.1140 | 54.4814 | 0.3701 | 0.4329 | 0.994 | 26.9068 (-0.0469) |

- 018e 的真实 FADE 相对 015e **恶化 0.0845（3.36%）**，其他真实指标基本持平；合成只少掉约 0.047 dB、像素干净并不等于真实去雾提升。筛选教师伪配对路线的最终结论为**稳定但不晋级**，不能替代 017n/o。
- 018a@6k 的 FADE 平均变化只有 `-0.0047`（负数表示回退），逐图 bootstrap 95% 区间 `[-0.0095, 0.0000]`；018a@8k 完成终评后 FADE 为 `2.5437`，回退扩大至 `-0.0271`，95% 区间 `[-0.0315, -0.0230]`。两点都没有可辨识的真实域收益，不能仅凭合成约 `+0.065 dB` 宣称跨域改善；8k 的全图与 1:1 局部同样未见新增颗粒或稳定远景收益。
- 统一表：`evaluation_comparison.md/.json`；5,000 次逐图配对 bootstrap：`paired_realtest_statistics.md/.json`。普通主干的自对照零值没有被误写成相对 015e 的提升。
- 普通主干终评曾在合成阶段错误调用 LoRA 专用 `disable_lora()`，已修复并完成“2 真实图 + 2 合成对 + 1:1 图”的端到端回归；记录为 `plain_eval_verification.json` 与本地 `plain_eval_verification.log`，修复提交为 `9751a6a`。018a@8k 的 500 图终评已完成，最终统一表和 `results/018_photometric_pt/real_synthetic_pareto.png` 已包含该检查点；绘图脚本为 `tools/plot_final_pareto.py`。

### 10.1 多模态审查

- `results/018_photometric_pt/final_real_8scenes.png`：六个论文主候选（126/385/100/454/396/243）加两个风险样本（430/137），同场景比较原图、015e、017n、017o、018a@8k、018e。
- `results/018_photometric_pt/final_real_8scenes_native1to1.png`：相同坐标、**未缩放**的 1:1 局部。六主图与两个风险图已逐张查看“原图 / 015e / 017n / 017o”四列，018a/e 另查看其固定天空、桅杆、桥梁和晚霞局部。
- `visual_audit_manifest.json` 记录 48 张源图路径、SHA256 和裁切坐标；`tools/build_final_visual_audit.py` 直接复用已保存原尺寸 PNG，不重新推理或改变评估结果。
- 六主图未见彩色沙砾或橙色对抗斑，017o 的船体、桥梁与港机边缘更突出，但存在亮度下压。`430` 的树冠明显压暗，`137` 蓝紫色温增强且 `sHF=1.545×`，这两个样本不作为自然度主证据。017n 变化较温和，是更保守的双域候选；017o 是强真实适配档，不是所有场景无条件最优。

### 10.2 官方 OWH 2,711 对合成终评（已完成）

四模型均通过 BasicSR `test.py` 完成 Dense 905、Mist 892、Moderate 914 对测试，RGB 原尺寸、`crop_border=0`，不使用旋转或翻转集成。下表为 PSNR，完整 SSIM、逐模型日志与配置/权重 SHA256 见 `official_synthetic_comparison.md/.json`。

| 模型 | Dense | Mist | Moderate | 加权 PSNR（相对 015e） |
|---|---:|---:|---:|---:|
| 015e | 26.3822 | 33.0898 | 29.6744 | 29.6991 |
| 018a @8k | 26.3933 | 33.1015 | 29.6913 | 29.7124（+0.0133） |
| 017n | 26.2987 | 32.4845 | 29.4868 | 29.4089（-0.2903） |
| 017o | 24.0065 | 25.6881 | 25.0598 | 24.9149（-4.7842） |

最终交付结论：

1. **共享主干保留 015e**：018a 的官方加权增益仅 `0.0133 dB`，真实 FADE 反而回退 `0.0271`，不构成更换基座的依据。
2. **默认均衡 LoRA 为 017n**：真实 FADE 改善 `0.1152`，加权合成代价 `0.2903 dB`、Mist 代价 `0.6053 dB`；它是低遗忘而非零遗忘方案，适合需要兼顾合成与真实场景的实验。
3. **强真实适配专用 LoRA 为 017o**：真实 FADE 改善 `0.7352`，真实场景去雾更直观，但加权合成损失 `4.7842 dB`、Mist 损失 `7.4017 dB`，且有部分样本压暗/局部色温变化。不能作为无条件通用最优模型。
4. **018b Gamma、018a 原域续训、018d/e 教师伪配对均未晋级**。这些是当前配置下的负结果，不否定所有光度增强或教师监督。后续若继续研究，应换用独立真实配对数据或人工盲评，不能继续在同一 real-test 上反复选模。

官方日志位于 `results/015e_MaritimeSFNetV2_OWHscreened_100k_B16G2_official/`、`results/018a_015e_control_8k_official/`、`results/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_official/` 与 `results/017n_MaritimeLoRA_PairedCoOp3_Veil_015e_official/`；汇总控制台记录为 `official_test_console.log` 和 `official_018a_console.log`。

---

## 11. 复现入口与交付索引

所有命令均在仓库根目录、`basicsr` 环境执行。`d533` 的任何训练/评估均须使用 `taskset -c 0-7,12-31`；以下命令示例使用 GPU 0，可在显存允许时改为 GPU 1。

### 11.1 真实 500 图与原像素审计

以 017o 为例（017n 替换配置、权重和实验名即可）：

```bash
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-31 \
  /home/xieyuhang/miniconda3/envs/basicsr/bin/python \
  research/017_maritime_lora/tools/eval_017_realtest.py \
  --train-cfg options/train/MaritimeLoRA/train_MaritimeLoRA_017o_paired_coop3_veil_cos.yml \
  --ckpt experiments/017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1/models/net_g_latest.pth \
  --param-key params_ema \
  --exp-name 017o_MaritimeLoRA_PairedCoOp3_VeilCos_015e_2400_B4G1 \
  --base-vis-dir results/015e_MaritimeSFNetV2_100k_base_realtest/visualization/OWH-real-test
```

普通主干（例如 018a@8k）必须加 `--plain-backbone`，并提供已有 015e 的 `--base-vis-dir`，避免把普通网络误走成 LoRA 加载。real-test 只做最终同协议评估，禁止用于反复选模或调参。

### 11.2 官方合成全量与汇总

```bash
# 四模型依次测试；也可在两张卡上拆成互不重复的两组。
set -e
for config in \
  options/test/MaritimeSFNet/test_MaritimeSFNet_015e_owh_official.yml \
  options/test/MaritimeSFNet/test_MaritimeSFNet_018a_control_owh_official.yml \
  options/test/MaritimeLoRA/test_MaritimeLoRA_017o_owh_official.yml \
  options/test/MaritimeLoRA/test_MaritimeLoRA_017n_owh_official.yml; do
  CUDA_VISIBLE_DEVICES=1 taskset -c 0-7,12-31 \
    /home/xieyuhang/miniconda3/envs/basicsr/bin/python basicsr/test.py \
    -opt "$config" --force_yml val:pbar=false
done

/home/xieyuhang/miniconda3/envs/basicsr/bin/python \
  research/018_photometric_pt/tools/summarize_official_tests.py
/home/xieyuhang/miniconda3/envs/basicsr/bin/python \
  research/018_photometric_pt/tools/compare_eval_summaries.py
/home/xieyuhang/miniconda3/envs/basicsr/bin/python \
  research/018_photometric_pt/tools/paired_realtest_stats.py
/home/xieyuhang/miniconda3/envs/basicsr/bin/python \
  research/018_photometric_pt/tools/build_final_visual_audit.py
/home/xieyuhang/miniconda3/envs/basicsr/bin/python \
  research/018_photometric_pt/tools/plot_final_pareto.py
```

### 11.3 权重与校验

`weights_manifest.json` 记录共享主干、两档推荐 LoRA、Zero-Shot 参考和 018 对照的完整路径、权重 SHA256、参数量、配置、真实评估与 SwanLab。LoRA 文件为 775,058 字节、42 个张量、93,409 个存储参数，**不能脱离 015e 单独加载**；使用 `MaritimeLoRANet`、`param_key_g: params_ema`、`strict_load_g: false`。

最终完整性检查（要求全部终评已完成）：

```bash
/home/xieyuhang/miniconda3/envs/basicsr/bin/python \
  research/018_photometric_pt/tools/verify_delivery.py
```

检查覆盖 018a/b 双卡冒烟、普通主干真实＋合成回归、1609/249 伪配对审计、6 个权重的哈希/张量数/有限值、017n/o 训练与测试网络一致性、7 组真实评估、配对统计、48 张视觉源图与两张审计图、四模型官方 2,711 对结果及 018a/e SwanLab 上传完成记录；输出为 `delivery_verification.json`。

**本次已实际执行通过**，`delivery_verification.json` 的 `status` 为 `passed`，八类检查均有记录。`summarize_official_tests.py` 在重复测试时选择最新时间戳的日志，并要求三个子集的样本数和指标完整，避免把中断日志当成完整结果。
