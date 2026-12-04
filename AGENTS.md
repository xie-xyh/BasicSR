# BasicSR 去雾开发指南

这个仓库基于裁剪后的 BasicSR 1.4.2，用于单图像去雾的训练、测试和推理。核心流程是：**YAML 配置 → 按名字创建模块 → 训练或评估 → 保存产物**。`basicsr` 采用可编辑安装，修改源码后会直接生效。

本文记录长期有效的目录、命名和开发约定。某个模型的设计、专用依赖、实验参数与结论放在对应的 `research/` 文档中。上游教程和 `docs/` 可帮助理解原理，当前文件布局和行为以本仓库代码为准。

## 1. 开始开发与完成提交

Mac、`hust` 和 `d533` 共用 `origin`，通过 Git 保持代码一致。

1. 开始前运行 `git status -sb`，确认分支并识别已有改动，再运行 `git pull --ff-only`。保留用户正在进行的工作；分支分叉时，先看清双方提交，再选择合适方式整合。
2. 修改后按本文第 8 节完成验证，运行 `git diff --check`，并检查 `git status` 和最终差异。只暂存本次相关文件。
3. 提交标题使用 `<类型>: <中文说明>`，说明做了什么以及原因。常用类型：`feat` 新功能、`fix` 修复、`refactor` 重构、`docs` 文档、`data` 数据与配置、`chore` 维护工作。可独立验证的改动分开提交。
4. 提交后立即 `git push` 到 `origin`。远端出现新提交时，先同步整合再推送。修改共享历史或强制推送前，取得用户明确同意。
5. 修改本文涉及的目录、配置键或流程时，同步更新本文，让文档始终描述当前行为。

代码、可复用配置和研究记录通过 Git 同步。模型、评估图和看板日志使用 `scripts/sync_experiments.sh` 的 `push`、`pull` 或 `both` 同步；运行前确认目标主机和目录。默认同步会跳过 `experiments/` 中的训练状态和训练验证图，评估结果图会正常同步；需要完整训练产物时使用 `--full`。

## 2. 仓库地图与放置规则

在仓库根目录运行命令。YAML 中的数据、权重和输出路径也按仓库根目录理解，并使用 `~` 表示未设置的可选路径。

| 位置 | 放什么 |
| --- | --- |
| `basicsr/archs/` | 网络结构，也就是怎样把输入图像变成输出图像 |
| `basicsr/models/` | 训练与推理流程，包括输入组装、损失组合、优化、保存和验证 |
| `basicsr/data/` | 数据集、同步增强、采样和数据加载 |
| `basicsr/losses/` | 可供配置调用的损失函数 |
| `basicsr/metrics/` | PSNR、SSIM 和无参考质量指标 |
| `basicsr/utils/` | 被多个模块共用的注册表、配置、图像、日志和分布式工具 |
| `options/train/<方法>/` | 该方法可复用的训练 YAML |
| `options/test/<方法>/` | 与训练配置对应的测试 YAML |
| `research/<编号>_<主题>/` | 设计说明、研究日志、数据协议、专用脚本和实验结论 |
| `datasets/` | 数据集软链接，组织方式见 `datasets/README.md` |
| `experiments/` | 训练权重、续训状态、训练日志和训练验证图 |
| `results/` | 测试日志、指标和测试结果图 |
| `tb_logger/`、`swanlog/` | TensorBoard 与 SwanLab 记录 |
| `scripts/` | 通用训练、测试、数据准备、指标和产物同步脚本 |
| `inference/` | 独立单图推理示例 |
| `docs/` | 配置与框架背景资料 |

放置新内容时，先区分“产品代码”和“研究材料”：会被训练或测试直接导入的通用实现放进 `basicsr/`；可复用配置放进 `options/`；只服务于某条研究线的说明和工具放进对应的 `research/` 目录。生成图片、权重、缓存和日志留在相应产物目录，与源码分开管理。

## 3. 命名约定

统一命名能让配置、权重、日志和研究记录自然对应起来。

- Python 文件使用小写蛇形名，类使用清晰且唯一的 CamelCase 名，指标函数使用 `calculate_*`。沿用所在目录已有的命名风格。
- 注册模块使用固定后缀：`<名字>_arch.py`、`<名字>_model.py`、`<名字>_dataset.py`、`<名字>_loss.py`。普通工具文件使用常规名称，把这些后缀留给需要自动导入的模块。
- 配置文件使用 `options/train/<方法>/train_<方法>_<实验>.yml` 和 `options/test/<方法>/test_<方法>_<实验>.yml` 的形式。研究目录使用 `research/<编号>_<主题>/`。
- 正式实验的 `name` 使用 `<编号>_<模型>_<关键配置>_<数据集>_<迭代数>k_B<单卡批量>G<卡数>`。编号先包含研究系列，再用字母区分同一系列中的变体。
- 同一个实验的 YAML `name`、研究记录、训练目录、测试目录和看板名称保持一致。续训沿用原名；结构、数据或训练目标发生变化时使用新编号和新名字。
- 启动正式实验前，先同步远端并核对最新编号，再把新编号及配置或研究记录提交、推送，完成“占号”。其他机器同步后再启动对应实验。

## 4. 配置怎样驱动代码

训练入口是 `basicsr/train.py`，测试入口是 `basicsr/test.py`。两者复用同一套数据集、模型和注册机制。

```text
读取 YAML 与命令行参数
  → 创建训练、验证或测试数据集
  → 按 model_type 创建模型
  → 按 network_g.type 创建网络，并按 train 中的配置创建损失
  → feed_data 读取一个批次
  → optimize_parameters 完成前向、损失、反向传播和参数更新
  → 按设定频率保存权重、记录日志并运行验证
```

`BaseModel` 提供优化器、学习率、EMA、权重保存与加载、续训等通用能力。`SRModel` 是单图像复原的基础流程；`DehazeModel` 在此基础上提供去雾常用的可选损失和任意尺寸推理处理。

只调整网络时，复用合适的现有模型。需要新增输入、改变训练步骤或调整推理方式时，继承最接近的模型，分别重写 `feed_data`、`optimize_parameters` 或 `test`，并保留基类中仍然需要的初始化、EMA 和保存逻辑。图像经过填充或分块推理后，将结果恢复为原图尺寸，并用非标准尺寸样本验证。

## 5. 注册表：YAML 怎样找到类

注册表可以理解为“名字到实现的通讯录”。YAML 写名字，框架从通讯录找到类或函数。

| 模块 | 文件后缀 | YAML 中的名字 | 注册表 | 构建入口 |
| --- | --- | --- | --- | --- |
| 网络 | `_arch.py` | `network_g.type` | `ARCH_REGISTRY` | `build_network` |
| 模型 | `_model.py` | `model_type` | `MODEL_REGISTRY` | `build_model` |
| 数据集 | `_dataset.py` | `datasets.<划分>.type` | `DATASET_REGISTRY` | `build_dataset` |
| 损失 | `_loss.py` | `train` 中损失项的 `type` | `LOSS_REGISTRY` | `build_loss` |
| 指标 | 常规 `.py` 名称 | `val.metrics.<指标名>.type` | `METRIC_REGISTRY` | `calculate_metric` |

新增模块按以下步骤接入：

1. 将文件直接放进对应目录，使用上表后缀，并给类或函数取一个在所属注册表中唯一的名字。
2. 使用对应的 `@...REGISTRY.register()` 装饰器。前四类模块会按后缀自动导入，无需修改各自的 `__init__.py`。
3. 指标除了注册装饰器，还要在 `basicsr/metrics/__init__.py` 显式导入。
4. 将同一个名字填进 YAML 的 `type`，其余配置项应与构造函数参数一致。

自动导入会加载目录中所有匹配文件。可选依赖按照仓库已有方式处理，并在对应研究文档写明安装要求，保证基础环境能够完成包导入。普通工具文件使用非注册后缀，避免被当作模块入口加载。

## 6. YAML 配置要点

从最接近目标的现有配置复制，再完整核对实验名、三个数据划分、网络参数、权重路径、批量、卡数、训练预算和输出目录。

| 配置段 | 主要内容 |
| --- | --- |
| 顶部 | `name`、`model_type`、`scale`、`num_gpu`、`manual_seed` |
| `datasets.train` | 数据类型与路径、`gt_size`、同步增强、每卡批量、worker、LMDB 或磁盘后端 |
| `datasets.val` / `datasets.test` | 验证或测试数据；可用 `val_2`、`test_2` 等键添加多个数据集；单个数据集可用自己的 `metrics` 覆盖 `val.metrics`，便于有 GT 与无 GT 数据混评 |
| `network_g` | `type` 以及网络构造参数 |
| `path` | 预训练权重、参数键、严格加载、续训状态和自定义输出根目录 |
| `train` | 优化器、学习率调度、EMA、总迭代数、warmup 和损失项 |
| `val` | 验证频率、是否存图、指标及其 `crop_border`、`test_y_channel`、`better` 等口径 |
| `logger` | 打印与保存频率、TensorBoard、SwanLab 和看板目录 |
| `dist_params` | 分布式后端、端口及模型需要的通信选项 |

关键约定：

- 去雾保持输入输出同尺寸，使用 `scale: 1`。`gt_size` 是训练时清晰图的裁剪尺寸。
- `batch_size_per_gpu` 表示单卡批量，实验名中的批量也采用这一口径。分布式卡数、可见 GPU 数和 `num_gpu` 保持一致。
- 学习率、迭代频率等科学计数法沿用 YAML 中的 `!!float`，确保解析为数值。
- `--force_yml section:key=value` 用于临时覆盖已有键；正式实验把最终值写回配置，保证可复现。

## 7. 数据与评估协议

- 配对数据中，`lq` 是有雾输入，`gt` 是清晰目标。普通文件夹模式按同名文件配对；文件名存在固定差异时使用 `filename_tmpl`。裁剪、翻转和旋转对两张图同步执行。训练集可选 `photometric_opt` 在裁剪与翻转后仅扰动 `lq`，支持 `gamma`、`noise`、`jpeg` 三组配置，GT 不变；缺省时不启用。
- 数据集输出统一为 RGB、`C × H × W`、`float32` 张量，默认数值范围为 `[0, 1]`；配置显式归一化时保持输入与网络约定一致。OpenCV 读入的 BGR 图像通过 `img2tensor(..., bgr2rgb=True)` 转换。
- 数据集使用软链接放入 `datasets/`。开跑前核对配对关系、图像尺寸、样本数和划分路径。训练集可用 `filter_min_size: true` 按 `gt_size` 过滤小图，也可用可选 `resize_short_side_range: [s_min, s_max]` 在随机裁剪前对 `gt/lq` 同步执行等比短边缩放（不破坏纵横比，当 `s_min >= gt_size` 时不会误滤小图）；长方形裁剪配合 `use_rot: false`。
- 标准 LQ→GT 训练直接复用 `PairedImageDataset`。需要额外模态、独立图像池或特殊采样时，再增加数据集类，并让返回字典的键与模型的 `feed_data` 对应。`UnpairedRealDehazeDataset` 可选 `dataroot_gt` 读取同 stem 的教师伪清晰图，与真实雾图同步裁剪和翻转；`MaritimeLoRAModel` 在收到 `gt` 时会实际计算 `pixel_opt`，未提供 GT 时保持原有无配对训练行为。
- 使用训练集拟合，内部验证集选模型和调参，官方测试集做最终评估。按清晰原图或场景检查不同划分之间的重复与近重复。
- 对照实验沿用相同的数据清单、输入预处理、指标参数和训练预算，并记录代码版本与配置版本。配对图像使用全参考指标；真实雾图使用无参考指标结合人工看图，耗时指标放在集中评估阶段。

## 8. 运行环境与验证

在仓库根目录激活 `basicsr` 环境。新环境使用 `pip install -e .` 安装本仓库，并按运行机器、`requirements.txt` 和对应研究文档准备 PyTorch、CUDA 与可选依赖。

```bash
conda activate basicsr
python -c "import basicsr; print(basicsr.__version__)"

python basicsr/train.py -opt train.yml
python basicsr/train.py -opt train.yml --debug
python basicsr/train.py -opt train.yml --auto_resume
python basicsr/train.py -opt train.yml --force_yml train:total_iter=100 val:val_freq=50

bash scripts/dist_train.sh 2 train.yml
python basicsr/test.py -opt test.yml
```

`train.yml` 和 `test.yml` 替换为实际路径。`--debug` 会每步打印，并把保存与验证间隔设为 8 步；配合小数据和较小的 `train.total_iter` 完成短测。多卡命令的卡数要与可见 GPU 和 YAML 一致。

启动训练或评估前检查 GPU 可用性，并使用目标机器的启动脚本和 CPU 绑定。`d533` 上手动启动时使用 `taskset -c 0-7,12-31` 包住整条命令，双卡任务同时设置 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`；现有启动脚本已经封装这些设置。

提交前按改动范围验证：

1. 所有代码改动至少通过包导入检查。
2. 网络、模型、损失、数据或训练流程改动，用少量样本跑通“读数据 → 前向 → 损失更新 → 保存 → 重新加载 → 验证”的完整链路，并用测试入口确认指标和结果图。
3. 涉及尺寸对齐时，覆盖不能被下采样倍率整除的真实图像尺寸。涉及分布式行为时，用目标卡数做短测。
4. 调试通过后，先用正式配置短跑，再启动完整训练。保留验证命令和关键结果，清理本次产生且不再需要的临时文件。

## 9. 实验产物、探针与看板

训练默认写入 `experiments/<name>/`：

- `models/`：`net_g_<iter>.pth` 和最终的 `net_g_latest.pth`。
- `training_states/`：包含优化器和调度器的 `<iter>.state`，用于完整续训。
- `visualization/`：训练过程中的验证图。
- 根目录：训练日志和带启动命令的配置副本。

测试默认写入 `results/<name>/`，`val.save_img: true` 时将结果图保存到其 `visualization/` 下。TensorBoard 和 SwanLab 分别使用 `tb_logger/` 与 `swanlog/`。

短期探针使用 `probe_` 前缀，并设置：

```yaml
path:
  experiments_root: experiments/probes
logger:
  tb_logdir: tb_logger/probes
  swanlab:
    project: dehaze-probes
```

正式实验使用常规 `experiments/`、`tb_logger/` 和 SwanLab 项目 `dehaze`。可复用的小样本与验证配置放入对应研究目录，结论写入研究记录；确认不再用于续跑或复现后，再清理临时产物。

SwanLab 通过 `logger.use_swanlab: true` 与 `logger.use_tb_logger: true` 同时开启。本地记录使用 `logger.swanlab.mode: local`，通过 `swanlab watch swanlog` 查看；云端同步使用登录后的 `mode: online`。调试模式使用命令行日志即可。

## 10. 权重、续训与最终评估

- 初始化或微调使用 `path.pretrain_network_g`，它加载网络参数。完整续训使用 `--auto_resume` 查找最新 `.state`，或用 `path.resume_state` 指定状态，从而同时恢复迭代位置、优化器和调度器。
- 跨机器续训时，同步同一步的 `.state` 和模型权重。需要长期保留中间检查点时提前另存；正常完训并完成最终验证后，框架会保留 `net_g_latest.pth`，清理编号权重、训练状态和训练验证图。
- 常规权重使用 `path.param_key_g: params`。启用 EMA 后，权重文件还包含滑动平均参数 `params_ema`，评估时按目标选择，并从加载日志确认实际使用的参数键。
- 结构一致时使用严格加载。部分加载使用 `strict_load_g: false`，并检查日志中的缺失键、额外键和形状差异，确认它们符合设计。
- 最终评估固定数据清单、权重键和指标口径，记录配置、代码版本与结果路径。测试集结果用于报告，模型选择继续使用内部验证集。

## 11. 本机工具说明

### 百度网盘 CLI

- `baidupcs` 已安装在 `~/.local/bin/baidupcs`，该目录已加入 `PATH`；可直接运行 `baidupcs --help`。
- 源码位于 `~/src/BaiduPCS-Go`，Go 工具链位于 `~/.local/opt/go1.27.4`，`go` 和 `gofmt` 也可直接从 `PATH` 调用。
- 默认下载目录为 `~/Downloads/BaiduPCS`。
- 操作网盘前先运行 `baidupcs who` 检查登录状态；常用命令包括 `baidupcs ls /`、`baidupcs download <网盘路径>` 和 `baidupcs transfer <分享链接> <提取码>`。
- 未登录时，让用户在终端交互完成 `baidupcs login`；不要在文件、命令参数或回复中记录、回显密码、Cookie、BDUSS 或 STOKEN。
- 2026-12-02 已验证账号 `xie_xyh` 登录、配额查询和分享转存功能。登录会话由 BaiduPCS-Go 用户配置保存，其他 agent 直接调用 CLI 即可，不要读取或输出配置中的认证信息；会话失效时请用户重新登录。
- 转存功能测试文件位于网盘 `/BaiduPCS-Go/weight.rar`，除非用户明确要求，不要重复转存或删除该文件。
- 已按项目 SVIP 建议设置 `max_parallel=10`、`max_download_load=2`、`cache_size=256KB`，下载不限速；普通 `baidupcs download` 会自动使用这些配置。2026-12-02 同一测试文件的下载耗时由约 28 秒降至约 3.6 秒。
