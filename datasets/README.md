# Dataset preparation

推荐通过软链接把数据组织到 `datasets/`，避免复制原始图像。通用形式：

```bash
ln -s /path/to/source /path/in/datasets
```

当前去雾数据约定：

```text
datasets/
├── OWH/
│   ├── Dense/{train,test}/{hazy,clear}       # 合成配对数据
│   ├── Mist/{train,test}/{hazy,clear}
│   ├── Moderate/{train,test}/{hazy,clear}
│   ├── Mixed/{train,test}/{hazy,clear}       # 三个合成子集合并
│   ├── Unpaired/train/{hazy,clean}           # ACCV2020 独立图像池，016 提示词训练
│   └── real-test/                            # 500 张真实雾图，无 GT
└── OWI/
    ├── train/                                # 005 真实域适配池，1858 张，单图平铺
    └── val/                                  # 400 张，单图平铺
```

## OWH 无配对 hazy/clean 图像池

源数据：`/home/yxy/xyy/datasets/OverwaterHaze-ACCV2020/train/`。执行：

```bash
python scripts/data_preparation/setup_owh_unpaired.py
```

生成目录软链接：`OWH/Unpaired/train/hazy`（2090 张）与 `OWH/Unpaired/train/clean`（2441 张）。两类图像只作为 hazy/clean 类别池使用，**同名文件不代表同一场景，禁止按文件名构造 GT 配对**。`UnpairedHazePromptDataset` 内部独立采样并按固定种子留出验证集。

## OWI 与 OWH/Unpaired 的区别

`OWI` 是 `research/005_sim2real/tools/build_domain_pool.py` 从 ACCV2020 的真实雾来源中经过测试集泄漏剔除、近清晰图过滤和固定划分后得到的真实域适配池，供 `RealHazyDataset`/`SingleImageDataset` 使用。它不是 016 所需的 hazy/clean 双类别数据，不应被覆盖或改成配对目录。
