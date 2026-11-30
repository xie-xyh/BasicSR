# BasicSR 去雾开发指南

这个仓库用来训练、评估和运行单图像去雾模型。一般从一份接近目标的 YAML 配置开始，复用现有的数据和训练流程，再改需要验证的部分。

## 开始和收尾

- Mac、`hust` 和 `d533` 共用 `origin`。每次开发前用 `git status -sb` 确认分支和工作区，再用 `git pull --ff-only` 同步。分支有分叉时，先看清双方提交再合并，保留已有工作。
- 完成验证后运行 `git diff --check`，只暂存本次的文件。提交标题用 `<类型>: <中文说明>`，说清改了什么。可以独立验证的改动分开提交，提交后立即 `git push` 到 `origin`。远端有新提交时先同步并整合，再推送。改写共享历史或强制推送前，先取得用户明确同意。
- 代码、配置和研究记录走 Git。模型、评估图和看板日志用 [产物同步脚本](scripts/sync_experiments.sh) 的 `push`、`pull` 或 `both`，运行前确认目标主机和目录。默认跳过训练状态和训练验证图，评估结果图会同步。确需同步训练中间产物时加 `--full`。

## 找到要改的地方

训练和测试都从 YAML 开始。训练入口是 [train.py](basicsr/train.py)，测试入口是 [test.py](basicsr/test.py)。常用配置在 [options/train](options/train) 和 [options/test](options/test)，单图推理脚本在 [inference](inference)。实验原理、专用依赖和结果去 [research](research) 下找对应记录。

| 要改什么 | 文件位置 | 配置入口 | 注册表 |
| --- | --- | --- | --- |
| 网络怎样生成图像 | `basicsr/archs/*_arch.py` | `network_g.type` | `ARCH_REGISTRY` |
| 怎样训练和推理 | `basicsr/models/*_model.py` | `model_type` | `MODEL_REGISTRY` |
| 怎样读数据 | `basicsr/data/*_dataset.py` | `datasets.<划分>.type` | `DATASET_REGISTRY` |
| 怎样算训练损失 | `basicsr/losses/*_loss.py` | `train` 中相应损失项的 `type` | `LOSS_REGISTRY` |
| 怎样给结果评分 | `basicsr/metrics/` | `val.metrics.<指标名>.type` | `METRIC_REGISTRY` |

新增模块时，用对应注册表的 `@...register()` 装饰类或指标函数，选一个在对应注册表里唯一的名字，再把这个名字填进 YAML。前四类按文件后缀自动导入，普通工具文件用常规文件名。新增指标还要在 [metrics/__init__.py](basicsr/metrics/__init__.py) 显式导入。

只改网络时，优先复用 [SRModel](basicsr/models/sr_model.py) 或 [DehazeModel](basicsr/models/dehaze_model.py)。要增加输入、改训练步骤或调整推理方式，就在现有模型上分别改 `feed_data`、`optimize_parameters` 或 `test`。改推理时，用实际尺寸验证填充、裁回原图和结果保存。多卡训练沿用框架的主进程保存和验证逻辑。

## 配置与数据

- 去雾通常保持原尺寸，配置用 `scale: 1`。雾图是 `lq`，清晰图是 `gt`。配对训练用 `PairedImageDataset`，普通文件夹默认按同名匹配，裁剪与翻转对两张图同步进行。数据集通常返回 RGB、`float32`、`[0, 1]` 的 `C × H × W` 张量，显式配置的归一化除外。
- 按 [数据集说明](datasets/README.md) 用软链接组织数据。开跑前核对配对关系、样本数和裁剪尺寸。普通图片目录里有小图时，可用 `datasets.train.filter_min_size: true` 按 `gt_size` 筛选。长宽不同的训练裁剪设 `use_rot: false`。真实雾图按实际数据用单图或无配对流程。
- 用内部验证集选模型、调参数，官方测试集留作最终评估。训练集与验证、测试集按清晰原图或场景排查重复及近重复。给 OWH 正式结果做对照时，沿用对应的数据清单、指标口径和训练预算，记录所用版本。现有配置可以参考写法，复制后要重新核对三个划分的路径。[OWH 划分与核对记录](research/011_wavelet_unet/AUTO_RESEARCH.md)
- 记录实验编号、`name`、种子、代码版本和配置。正式实验开跑前，先同步最新编号，再把新编号和配置或研究记录提交并推送，其他机器同步后再启动。实验名写明编号、模型、关键改动、数据、迭代数和批量/卡数，方便从目录找到对应配置。

## 运行与检查

在仓库根目录激活 `basicsr` 环境。新环境用 `pip install -e .` 安装本仓库，PyTorch、CUDA 和可选依赖按运行机器与 [requirements.txt](requirements.txt) 核对。可编辑安装会直接读取当前工作区的源码。

下面的 `train.yml` 和 `test.yml` 换成实际配置路径。启动训练或评估前，先看 GPU 是否可用，再应用目标机器已有的 CPU 绑定与多卡通信设置。手动启动时，按机器约定设置环境变量，并用 `taskset` 包住整条命令，让子进程继承绑定。参数以各机器的启动脚本为准，例如 [d533 的启动参数](research/015_dense_upper_bound/tools/launch_formal_ddp.sh#L4-L14)。

```bash
conda activate basicsr
python -c "import basicsr; print(basicsr.__version__)"
python basicsr/train.py -opt train.yml --debug
python basicsr/test.py -opt test.yml
bash scripts/dist_train.sh 2 train.yml
```

- 提交前检查改动，至少通过一次导入。改了模型、损失、数据或训练流程，用少量样本跑几步，确认数据能读入、损失能更新、权重能保存和重新加载，并能完成验证。要验证双卡行为，就用双卡跑短测。多卡命令的卡数要与可见 GPU 和 YAML 的 `num_gpu` 一致。
- `--debug` 会每步打印，并把保存间隔与验证间隔设为 8 步。用小数据和较小的 `train.total_iter` 控制短测长度。调试通过后，先用正式配置短跑，再开完整训练。
- 短期探针用 `probe_` 开头的名字，并设置 `path.experiments_root: experiments/probes`、`logger.tb_logdir: tb_logger/probes`，SwanLab 项目用 `dehaze-probes`，正式实验用 `dehaze`。可复用的小样本放在研究目录，结论写入研究记录，确认无需续跑后可清理临时产物。

## 权重、续训与评估

- 训练输出默认在 `experiments/<name>/`。续训用 `--auto_resume` 找最新的训练状态，或用 `path.resume_state` 指定某个 `.state`。换机器续训时，把该状态和同一步的模型权重一起同步。
- 正常完训且最终验证结束后，框架在确认 `net_g_latest.pth` 存在时保留最新权重，清理中间权重、训练状态和训练验证图。需要留作复现或续训的中间产物，提前另存。
- 测试或仅加载权重时，用 `path.pretrain_network_g` 指定文件，按保存的权重键设置 `path.param_key_g`。常规权重用 `params`，要评估 EMA（训练权重的滑动平均）时用 `params_ema`。
- 测试日志默认在 `results/<name>/`，设 `val.save_img: true` 会在其 `visualization/` 下保存结果图。配对数据用 PSNR、SSIM 等全参考指标。真实雾图可用无参考指标配合看图，耗时指标留到集中评估。
- 用 SwanLab 跟踪训练时，同时开启 `logger.use_swanlab` 和 `logger.use_tb_logger`。本地记录用 `logger.swanlab.mode: local`，看板用 `swanlab watch swanlog`。需要云端同步时登录并设 `mode: online`。调试模式只看命令行日志。
