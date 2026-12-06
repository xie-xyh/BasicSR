# 多源海事清晰底图与真实海雾补充数据集清洗准备报告

> **重要性质说明**：本目录记录的是**数据集源数据准备、多信号筛选清洗、可溯源落档与双门禁核验工程（非模型训练实验）**，不占用正式实验编号。当前任务严格止步于高质量清晰底图库与真实海雾补充库的落档与核验，**尚未包含后续加雾合成管线**。

---

## 1. 任务目标与最终产出总览

在主机 `d533`（`/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/`）上，累计完成 **20 个海事/水面视觉数据源、共 92,501 张原始图像** 的获取、解包清洗、双卡 RTX 3090 全量多信号特征评分（`YOLO11m` + `CLIP-RN101` 6 轴零样本与 512 维嵌入 + `pyiqa MUSIQ` + `pyfade FADE_384` + 天空/曝光/分块锐度/哈希）、零泄漏去重与三轮视觉闭环标定，形成以下完全可溯源、按来源分层存放的目录视图：

| 输出池 / 分桶 | 磁盘相对路径（`datasets/MaritimeSourcePool/` 下） | 最终数量 | 其中实拍干净源（无图库水印） | 说明与推荐用途 |
|---|---|---:|---:|---|
| **主力清晰底图（阴天/柔和中性光）** | `curated_clear/tierA_overcast_neutral/<source>/` | **10,615** | **10,007**（含 **6,242** 非 OWH 外源 + **3,765** 过滤后 OWH） | **主力推荐底图**：白天阴天/多云/柔和中性光、非大船主导（单船 `<= 0.32`）、高画质（`MUSIQ >= 50`）、严格无雾、横屏/方图 |
| **晴朗蓝天清晰备选池** | `curated_clear/tierB_bright_sunny/<source>/` | **7,958** | **6,815** | 同样清晰无雾、非大船主导、高画质，但偏晴朗高饱和蓝天；独立留档便于人工按需抽选或消融对比 |
| **下游分割/检测评测隔离集** | `curated_clear/holdout_downstream_eval/lars_v1/` | **100** | **100** | 来自 `LaRS v1` 官方 `val` 划分（配套天空/水面/船只像素级掩码），严格隔离不混入训练底图 |
| **高置信真实海雾补充集** | `curated_real_hazy/high_conf_real_hazy/<source>/` | **3,178** | **2,845** | **零泄漏新增真实海雾**（与 `OWH/real-test`、`OWH` 测试集、`OWI/train`、`OWI/val` 零重叠），视觉随机抽检纯度极高，可直接扩充真实海雾评测集 |
| **轻雾/薄雾待人工复核池** | `curated_real_hazy/mild_hazy_review/<source>/` | **5,155** | **4,772** | 轻雾、远景薄雾与清晰/有雾过渡带样本，独立隔离防止污染清晰底图，供人工快速择优 |
| **已审计拒绝池（可全量追溯复原）** | `rejected_audit/<reason>/<source>/` | **65,495** | — | 按 8 类明确拒绝原因分桶软链接保存（低分辨率/竖屏 21,109、去重/防泄漏 20,988、大船主导特写 15,382、非海事/陆地 4,583、低画质/边框 1,996、夜间/极暗 708、雨天/强眩光 674、非 RGB 传感流 55） |
| **总计审计图像** | `raw_sources/<source>/`（只读原件） | **92,501** | — | 100% 账实一致，`verification_report.json` 全部检查项 `passed` |

### 关键资源占用（`d533`）
- 新增解包原始源总占盘：**仅 15 GB**（验证解包无误后已即时清理大体积 `.zip` 压缩包，现有 `OWH` 与 `OWH-ACCV2020` 直接软链接零复制）；
- 视图软链接 + 审计清单 + 45 张视觉拼图共占 **~480 MB**；
- `d533` 根分区 `/` 最终剩余可用空间：**494.83 GB**（73% 已用，充裕安全）。

---

## 2. 全部 20 个海事数据源清单、分布统计与画质特征备注

下表列出全部 20 个数据源的来源渠道、原始规模、分辨率与指标中位数、最终各桶保留数及**人工抽检实测画质/水印/OSD 提示**（便于人工按需开关单个来源目录）：

| 数据源（`source`） | 获取方式 | 原始占盘 | 原始图数 | 分辨率中位数 | 单船占比 p50 | MUSIQ p50 | FADE p50 | `tierA` | `tierB` | `holdout` | `hazyH` | `hazyM` | `ship` 拒 | 画质 / 水印 / OSD / 传感备注 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`owh_mixed_clear`** | 本地软链接 (`OWH/Mixed/train/clear`) | 软链 | 24,381 | 800×534 | **0.41** | 66.8 | 0.89 | **3,765** | 2,104 | 0 | 218 | 960 | **13,943** | 实拍干净无图库水印；原库 **61.8%** 为大船主导特写，经 YOLO 过滤后 13,943 张大船特写被剥离，同时揪出 218 张混入“清晰集”的真海雾 |
| **`mvtd_keyframes`** | HF 镜像 `hf-mirror.com`（182 序列抽帧） | 1.2G | 3,640 | 1920×1088 | 0.02 | 66.3 | 1.19 | **1,082** | 483 | 0 | 45 | 265 | 40 | **极佳实拍**：阿联酋/海湾宽水面 USV 与快艇，1080p/1088²，无水印、无时间 OSD |
| **`seaships7000`** | 百度网盘 SVIP（`SeaShips(7000)`） | 1.3G | 7,000 | 1920×1080 | 0.03 | 62.8 | 0.79 | **982** | 588 | 0 | 1 | 236 | 13 | 实拍岸基 1080p 内河/珠江货船监控，近重复已去重 5,048 张；含角落时间戳/机位 OSD |
| **`waterscenes_mini`** | 百度网盘 SVIP（`WaterScenes`） | 1.0G | 5,412 | 1920×1080 | 0.01 | 61.2 | 1.02 | **950** | 414 | 0 | 299 | 215 | 16 | 实拍 USV 1080p 宽河道/湖泊/桥梁，无水印无 OSD；阴天比例极高，含部分桥下/运河场景 |
| **`owh_accv2020_clean`** | 本地软链接 (`OverwaterHaze-ACCV2020`) | 软链 | 2,441 | 640×480 | 0.00 | 61.0 | 1.14 | **893** | 427 | 0 | 48 | 285 | 209 | 实拍干净无水印，自然海滨/湖泊/河岸多样风景（640×480） |
| **`lars_v1`** | 官方直链多路断点下载（含像素掩码） | 1.0G | 4,006 | 1280×958 | 0.00 | 62.9 | 0.84 | **754** | 944 | **100** | 196 | 366 | 41 | **极佳实拍（ICCV 2023）**：配套 `lars_v1_annotations` 像素级天空/水面/障碍/船掩码；`val` 划分 100 张清晰图已自动隔离至 `holdout_downstream_eval` |
| **`wsodd`** | 百度网盘 SVIP（`WSODD`） | 1.8G | 7,467 | 1920×1080 | 0.00 | **69.5** | 0.87 | **736** | 1,184 | 0 | 476 | 795 | 66 | **极佳实拍**：1080p–3K 湖泊/近海多天气水面，无图库水印，极少数帧带小角标时间；已自动拦截 88 张与 `OWH/real-test` 重叠样本 |
| **`wutdet_partA`** | 百度网盘 SVIP（`WUTDet Part A` 2026） | 2.0G | 5,025 | 1920×1080 | 0.00 | 62.2 | 1.76 | **594** | 409 | 0 | **1,316** | 1,429 | 62 | **实拍金矿（含大量 2560×1440）**：港口/锚地/远距小船，同时贡献 **1,316 张高置信 1080p–1440p 真实海雾/江雾**；含左上角细小时间 OSD |
| **`marishipinsseg`** | 百度网盘 SVIP（`MariShipInsSeg`） | 262M | 4,001 | 640×430 | 0.18 | 68.6 | 0.62 | 266 | 447 | 0 | 31 | 87 | 302 | ⚠️ **网络采集船舶集**：约 20% 图像含底边图库水印（昵图/视觉中国等），建议人工审阅后决定是否合入 |
| **`marine_obj_insseg`** | 百度网盘 SVIP（`Boat-Train/Test`） | 4.2G | 10,689 | 500×375 | 0.29 | 65.2 | 0.77 | 243 | 614 | 0 | 34 | 159 | 428 | ⚠️ **网络采集船艇集**：约 30–40% 含图库底栏水印（昵图/全景/红动/Dreamstime），且 7,916 张低于 448px；按目录隔离供择优 |
| **`shore_livecams`** | GitHub 镜像 `gh-proxy.com` | 139M | 525 | 1920×1080 | 0.00 | 68.2 | 1.09 | **177** | 129 | 0 | 19 | 91 | 5 | **极佳实拍**：德国北海/波罗的海/基尔运河/易北河 HD/FHD/4K 实时海岸摄像，无水印无 OSD |
| **`modd2_keyframes`** | 官方直链（28 校正序列，步长 12 抽帧） | 154M | 1,957 | 1278×958 | 0.00 | 48.7 | 1.35 | 63 | 92 | 0 | 15 | 49 | 47 | 实拍 USV 左目，Point Grey 传感略带青绿色调偏且部分帧易过曝，独立成目录供按需保留或排除 |
| **`small_shipinsseg`** | 百度网盘 SVIP（`Small ShipInsSeg`） | 376M | 5,257 | 640×480 | 0.12 | 67.1 | 0.77 | 55 | 42 | 0 | 266 | 112 | 34 | ⚠️ 含 4,182 张内部精确 SHA256 重复已去重；部分实拍海雾质量不错，少数网图带 Dreamstime 水印 |
| **`mcships_lite`** | 百度网盘 SVIP（`McShips`） | 634M | 7,996 | 500×336 | 0.37 | 64.0 | 0.71 | 44 | 40 | 0 | 2 | 25 | 154 | ⚠️ 网络军舰/民船集，7,125 张低于 448px 或竖屏，少量带网站角标 |
| **`ots_sea_clean`** | OSF 直链（仅提取 `clear/`，跳过合成雾） | 58M | 434 | 550×412 | 0.00 | 67.3 | 0.94 | 10 | 17 | 0 | 4 | 13 | 0 | RESIDE 海洋/湖泊子集清晰 GT（严禁提取其合成雾）；多为 412px 以下，留存高分辨率子集 |
| **`multiaqua_sample`** | 官方样例包直链（步长 3 抽帧） | 135M | 83 | 1216×1080 | 0.02 | 52.1 | 0.95 | 1 | 24 | 0 | 0 | 0 | 1 | 已自动剔除 55 张灰度鱼眼 (`stereo_front_left`) 与紫偏振 (`polarization_camera`) 帧，仅保留 2208×1242 彩色 `zed` RGB 帧 |
| **`foggy_shipinsseg_realfog`** | 百度网盘 SVIP（仅取 `realfog/`） | 187M | 671 | 806×604 | 0.09 | 54.8 | **3.54** | 0 | 0 | 0 | **205** | 67 | 21 | **纯真实雾源（硬禁入清晰桶）**：已跳过其合成雾 `fog_train`/`fog_test`，保留 205 张高置信实拍海雾 |
| **`owh_accv2020_natural_test`** | 本地软链接 (`OWH-ACCV2020/test`) | 软链 | 188 | 640×480 | 0.00 | 56.0 | **2.75** | 0 | 0 | 0 | 1 | 1 | 0 | **纯真实雾源**：186/188 与 `OWI/train` 或 `OWI/val` 重叠，防泄漏门控成功精准拦截 |
| **`ots_sea_real`** | OSF 直链 (`OTS_SEA_real.zip`) | 232K | 3 | 690×457 | 0.35 | 63.8 | 2.83 | 0 | 0 | 0 | 2 | 0 | 0 | **纯真实雾源**：保留 2 张新增真实海雾 |
| **`mastr1325`** | 官方直链（含像素掩码） | 30M | 1,325 | 512×384 | 0.00 | 55.1 | 1.87 | 0 | 0 | 0 | 0 | 0 | 0 | 全量固定分辨率 `512×384`（`min_side < 448`），已完整评分并留档于 `rejected_audit/low_resolution/mastr1325/`（若后续降底线至 384px 可 3 秒一键召回） |
| **合计（20 源）** | — | **15G** | **92,501** | — | — | — | — | **10,615** | **7,958** | **100** | **3,178** | **5,155** | **15,382** | — |

### 暂缓 / 未纳入数据源说明
- **需人工申请/审批协议（按要求暂不处理）**：`SeaClips`（WACV 2026，HuggingFace gated 协议）、`SeePerSea`（2025，官网填表审批）、`FloW-Img`（需邮件/表单申请）。
- **直连网络受限（无代理时超时，可后续按需补充）**：`ABOships-PLUS`（Zenodo 需海外代理）、`SMD-Plus`（Google Drive 需海外代理）、`NFVessel`（夸克网盘分享，当前 `d533` 未配置夸克 CLI）。

---

## 3. 核心实证发现与三轮标定日志

本次并非盲拍默认阈值，而是基于 92,501 张实测分布与三轮视觉拼图逐图复核，解决并固化了 **6 个关键工程发现**：

1. **量化证实 OWH 船舶主导偏置**：`OWH/Mixed/train/clear`（24,381 张）单船面积占比中位数高达 `0.408`（p75=`0.551`、p90=`0.672`），61.8% 超过 0.35；相比之下外部多源（`LaRS`、`MVTD`、`WSODD`、`WUTDet`、`WaterScenes`、`SeaShips`、`ShoreLivecams`）单船占比中位数仅为 `0.00–0.03`。通过 `BOUNDARY_ship_ratio_025_to_042.jpg` 边界视觉审计，最终将单船阈值收紧至 `<= 0.32`（多船并集 `<= 0.42`），使主力池 `tierA_overcast_neutral` 中**外部宽海景占比提升至 64.5%**（6,850 张外源 vs 3,765 张过滤后 OWH）。
2. **`016d` 雾霾提示词存在 OWH 域过拟合**：`016d` 在 `owh_mixed_clear` 上中位数为 `0.14`，但在所有非 OWH 清晰数据集（`LaRS`、`WSODD`、`MVTD`、`ShoreLivecams`）上中位数飙升至 `0.81–0.93`；而 **`CLIP-RN101` 零样本 `p_hazy_zs` 与统一尺度 `FADE_384` 高度跨域不变**（清晰源 `p_hazy_zs` p50=`0.21–0.38`，真实雾源 p50=`0.52–0.59`、`FADE_384` p50=`2.74–3.54`）。因此在 Round 2 将 `p_hazy_016d` 降级为诊断列，改用跨域不变的 2D `(fade_384, p_hazy_zs)` 边界。
3. **消除 CLIP 嵌入各向异性与裸 dHash 伪泄漏（Round 2 → Round 3）**：
   - 原始 `CLIP-RN101` 嵌入存在海事域锥形聚集（随机海事对余弦 p50=`0.7006`），对全库嵌入减去均值向量 $\mu$ 重归一化后随机对降至 `-0.0259`；
   - Round 2 暴露出无 CLIP 保护的裸 `dHash <= 5` 会因平坦水平海平线阴天梯度在无关数据集间产生 **~6,300 条伪泄漏误杀**（如 2025/2026 年的 `wutdet_partA` 最高真实中心化余弦仅 `0.7322`，却因 dHash 误报 1,724 条泄漏）；
   - Round 3 为 dHash 加上 `cos >= 0.85` 守卫后，伪泄漏彻底归零，总 `leak_hits` 从 6,717 精准收敛至 **406 条真实重叠**（精准捕获 `owh_accv2020_natural_test` 186/188 ↔ `OWI`、`wsodd` 88 ↔ `OWH/real-test`、`owh_mixed_clear` 89 ↔ `OWH/test`）。
4. **修复 `p_natural_hq` 对 1080p 实拍岸基/USV 图像的误杀**：Round 2 视觉审阅 `GLOBAL_09_rejected_low_quality.jpg` 发现 `p_natural_hq < 0.28` 误杀了 **4,117 张 `MUSIQ = 61–73` 的极清晰 1080p 图像**（CLIP 将清晰岸基/港口/USV 相机归向低质量监控提示词）。Round 3 改为以客观无参考画质 `MUSIQ >= 50.0` + `top20_sharpness >= 0.0010` + `black_border_frac <= 0.35` 为主力，`p_natural_hq >= 0.10` 仅做极端伪影兜底，成功挽救数千张高清阴天实拍图。
5. **修复阴天高亮灰白天误判晴天**：Round 2 中 `sky_overexp_frac > 0.22` 将 597 张 `waterscenes_mini` 纯阴天（`p_overcast = 0.85–0.92`，饱和度近 0）误分入 `tierB_bright_sunny`。Round 3 限定仅在非强阴天（`p_overcast < 0.65`）或极端过曝（`> 0.65`）时按眩光分流，使 `waterscenes_mini` 阴天档从 92 张恢复至 950 张。
6. **视觉审计揪出的脏流隔离**：强制禁止 3 个纯雾源流入 `curated_clear`；隔离 `multiaqua_sample` 的 55 张灰度鱼眼与紫偏振流；将画幅下限从 `0.65` 收紧至 `0.90` 清除竖屏网图特写；将 `non_maritime_obj_ratio` 从 `0.35` 收紧至 `0.25` 拦截海边人像举伞自拍。

---

## 4. 目录结构与人工核验 / 删改 / 一键重划分指南

### 4.1 `d533` 上的数据落档结构
```text
/home/xieyuhang/Learn/BasicSR/datasets/MaritimeSourcePool/
├── raw_sources/                       # 【只读原始源】20 个审计源 + 2 个辅助标注目录
│   ├── lars_v1/ + lars_v1_annotations/
│   ├── mvtd_keyframes/
│   ├── wutdet_partA/
│   ├── wsodd/
│   ├── waterscenes_mini/
│   ├── seaships7000/
│   ├── shore_livecams/
│   ├── owh_mixed_clear -> .../OWH/Mixed/train/clear
│   └── ...                            # 逐源含义与原始数量见 §2
├── curated_clear/                     # 【筛选后的清晰底图，全相对软链，按源分目录】
│   ├── tierA_overcast_neutral/<source>/    # 10,615 张（主力推荐）
│   ├── tierB_bright_sunny/<source>/        #  7,958 张（晴朗备选）
│   └── holdout_downstream_eval/lars_v1/    #    100 张（带像素掩码下游外测）
├── curated_real_hazy/                 # 【零泄漏真实海雾补充集，全相对软链，按源分目录】
│   ├── high_conf_real_hazy/<source>/       #  3,178 张（高置信实拍海雾）
│   └── mild_hazy_review/<source>/          #  5,155 张（轻雾待人工复核）
├── rejected_audit/                    # 【已拒绝样本分桶审计，随时可追溯复原】
│   ├── ship_dominated_closeup/<source>/
│   ├── low_resolution/<source>/
│   ├── duplicate_or_test_leakage/<source>/
│   ├── non_maritime_or_indoor/<source>/
│   ├── low_quality_or_blur/<source>/
│   ├── night_or_dark/<source>/
│   ├── rain_or_glare/<source>/
│   └── non_rgb_sensor_stream/<source>/
├── depth_cache_dav2_large/            # 【派生视差缓存】16,105 张无损 16-bit PNG
│   ├── <source>/<stem>.png            # 10 个来源目录，逐源数量见 §4.1.4
│   └── depth_qa_shard{0,1}.jsonl      # 早期 1,000 图原型 QA，共 1,000 条记录
└── manifests/                         # 【全量特征库、去重索引与清单】
    ├── scores/*.csv + *_rn101.npy     # 40 个 CSV 分片 + 40 个 512d CLIP 嵌入分片
    ├── ref_cache/                     # 5,469 张参考排除集嵌入缓存
    ├── merged_with_dedup.csv          # 92,501 行全量特征 + 泄漏/去重标记
    ├── all_images_audit.csv           # 92,501 行含最终归属桶与原因的完整总账
    ├── curation_summary.json          # 本次阈值与逐源分桶统计汇总
    ├── curated_*.txt                  # 5 个核心输出桶的相对路径清单
    └── real_hazy_{eval_holdout,prior_fit}.txt  # 真实海雾外测与先验拟合划分
```

#### 4.1.1 六个根目录的含义与当前数据量

> 以下为 **2026-12-04 对当前磁盘的递归实数**。图像软链接按一个样本计数；CSV 数量均指数据行，不含表头。`curated_clear/`、`curated_real_hazy/` 与 `rejected_audit/` 是指向原始图像的互斥分类视图，三者合计 **92,501** 张，不能与 `raw_sources/` 重复累加为独立图像。

| 根目录 | 含义 | 当前数据量 |
| --- | --- | ---: |
| `raw_sources/` | 各公开数据源的只读原始文件，保留来源目录、原始标注和软链接关系 | 20 个审计源共 **92,501** 张候选图；另有 **6,931** 张辅助掩码和 **5,068** 张未纳入审计的合成雾图 |
| `curated_clear/` | 通过去重、防泄漏、构图、画质与无雾筛选的清晰底图及隔离评测集 | **18,673** 张软链接：Tier A 10,615 + Tier B 7,958 + holdout 100 |
| `curated_real_hazy/` | 从各源分流出的真实海雾，按高置信与轻雾待复核分层 | **8,333** 张软链接：高置信 3,178 + 轻雾 5,155 |
| `rejected_audit/` | 未进入上述输出池的样本，按首要拒绝原因留档，便于审计和召回 | **65,495** 张软链接，分属 8 个原因目录 |
| `depth_cache_dav2_large/` | 由 `Depth-Anything-V2-Large` 从清晰底图预测的相对视差，不是新采集图像，也不是实测深度真值 | **16,105** 张 16-bit PNG；另有 **1,000** 条早期原型 QA 记录 |
| `manifests/` | 每图特征、CLIP 嵌入、去重/泄漏标记、最终分桶总账与下游划分清单 | 两份主 CSV 各 **92,501** 行；40 个评分明细分片及对应嵌入；7 份 TXT 清单 |

#### 4.1.2 清晰、真实海雾与拒绝视图的子目录

| 子目录 | 具体含义 | 图像数 |
| --- | --- | ---: |
| `curated_clear/tierA_overcast_neutral/` | 阴天、多云或柔和中性光的主力清晰底图 | **10,615** |
| `curated_clear/tierB_bright_sunny/` | 同样清晰无雾，但偏晴朗、高饱和蓝天的备选底图 | **7,958** |
| `curated_clear/holdout_downstream_eval/` | LaRS 官方验证划分隔离集，供分割/检测等下游评测，不混入训练底图 | **100** |
| `curated_real_hazy/high_conf_real_hazy/` | 高置信、零泄漏的真实海雾/江雾实拍图 | **3,178** |
| `curated_real_hazy/mild_hazy_review/` | 轻雾、薄雾及清晰/有雾边界样本，需人工复核后使用 | **5,155** |
| `rejected_audit/low_resolution/` | 分辨率、最短边或横竖画幅不满足清晰底图要求 | **21,109** |
| `rejected_audit/duplicate_or_test_leakage/` | 精确/近重复样本，以及与指定训练、验证或测试参考集重叠的样本 | **20,988** |
| `rejected_audit/ship_dominated_closeup/` | 单船或多船面积占比过高的大船主导特写 | **15,382** |
| `rejected_audit/non_maritime_or_indoor/` | 非海事、室内或陆地目标占比过高的场景 | **4,583** |
| `rejected_audit/low_quality_or_blur/` | MUSIQ、锐度、自然画质或边框检查未通过 | **1,996** |
| `rejected_audit/night_or_dark/` | 夜间、极暗或低亮度样本 | **708** |
| `rejected_audit/rain_or_glare/` | 雨天、镜头水滴、严重过曝或强眩光样本 | **674** |
| `rejected_audit/non_rgb_sensor_stream/` | 灰度鱼眼、偏振等非标准 RGB 传感流 | **55** |
| **合计** | 三个根目录构成 92,501 张审计图像的完整互斥划分 | **92,501** |

#### 4.1.3 `raw_sources/` 中审计源与辅助目录的区别

20 个纳入审计的来源目录，其来源含义、原始图数和逐桶分布已逐一列在 **§2**。此外还需注意以下目录，避免误把它们计入第 21 个审计源或清晰底图：

- `lars_v1_annotations/`：LaRS 配套像素级标注，含 **5,606** 张 PNG 掩码及元数据；与 `lars_v1/` 的 4,006 张 RGB 图像分开存放。
- `mastr1325_masks/`：MaSTr1325 配套 **1,325** 张 PNG 掩码；对应 RGB 图像在 `mastr1325/`。
- `foggy_shipinsseg/`：完整原始包共 **5,739** 张 JPG，其中 **671** 张真实雾图由 `foggy_shipinsseg_realfog/` 通过目录软链接纳入审计，其余 **5,068** 张为明确排除的合成雾图；该完整包不作为额外审计源。
- `owh_mixed_clear/`、`owh_accv2020_clean/`、`owh_accv2020_natural_test/`：指向既有 OWH/ACCV2020 数据的软链接，不复制原始图像。

#### 4.1.4 `depth_cache_dav2_large/` 逐来源数量

| 来源子目录 | 16-bit 视差 PNG 数 |
| --- | ---: |
| `lars_v1/` | 1,517 |
| `modd2_keyframes/` | 140 |
| `mvtd_keyframes/` | 1,557 |
| `owh_accv2020_clean/` | 105 |
| `owh_mixed_clear/` | 7,010 |
| `seaships7000/` | 1,574 |
| `shore_livecams/` | 298 |
| `waterscenes_mini/` | 1,036 |
| `wsodd/` | 1,884 |
| `wutdet_partA/` | 984 |
| **合计** | **16,105** |

当前缓存可拆为 `019` 全量配对池的 **16,000** 张（9 个非 ACCV 来源，缺失为 0）和早期千图原型额外保留的 **105** 张 `owh_accv2020_clean`。因此它既包含 Tier A，也包含 `019` 追加的 Tier B 柔和日光与中景船舶样本，**不是当前 `curated_clear/` 的全量镜像**。`depth_qa_shard0.jsonl` 与 `depth_qa_shard1.jsonl` 各 500 行，只覆盖早期 1,000 图原型，不是 16,105 张缓存的全量 QA 清单。缓存生成与使用方式见 `research/data_maritime_haze_synthesis/` 和 `research/019_maritime_haze/`。

#### 4.1.5 `manifests/` 中清单与缓存的数量口径

| 文件 / 子目录 | 内容与数量 |
| --- | --- |
| `scores/` | 20 源各 2 个分片，共 **40 个 CSV + 40 个 NPY**；CSV 合计 92,501 行图像评分，NPY 保存对应的 512 维 CLIP-RN101 嵌入 |
| `ref_cache/` | `ref_rn101.npy` 为 **5,469 × 512** 参考排除集嵌入，`ref_meta.json` 保存对应元数据 |
| `merged_with_dedup.csv` | **92,501 行**全量特征与去重/泄漏标记 |
| `all_images_audit.csv` | **92,501 行**最终归属桶与原因总账 |
| `curated_clear_tierA_overcast_neutral.txt` | **10,615** 条相对路径 |
| `curated_clear_tierB_bright_sunny.txt` | **7,958** 条相对路径 |
| `curated_clear_holdout_downstream_eval.txt` | **100** 条相对路径 |
| `curated_real_hazy_high_conf.txt` | **3,178** 条相对路径 |
| `curated_real_hazy_mild_review.txt` | **5,155** 条相对路径 |
| `real_hazy_eval_holdout.txt` | **716** 条真实海雾隔离外测路径 |
| `real_hazy_prior_fit.txt` | **3,987** 条先验拟合路径，由 2,129 张新增清洁相机高置信真实海雾与 1,858 张 `OWI/train` 组成 |
| `curation_summary.json` | 当前筛选阈值、13 个输出/拒绝桶总数与 20 源逐桶统计 |

### 4.2 视觉拼图核验入口（`d533`）
已自动生成 **45 张带 YOLO 船舶红绿框与全量数值标注的高清核验拼图**，位于：
`/home/xieyuhang/Learn/BasicSR/research/data_maritime_source_curation/visual_audits/`
- **全局总览拼图**：`GLOBAL_01_tierA_overcast_neutral.jpg` ～ `GLOBAL_10_rejected_non_maritime.jpg`
- **YOLO 船舶占比边界审计拼图**：`BOUNDARY_ship_ratio_025_to_042.jpg`（绿框 `<= 0.32` 保留，红框 `> 0.32` 拒绝）
- **逐数据集专题拼图**：`per_source/<source>_tierA.jpg` 与 `per_source/<source>_real_hazy.jpg`

### 4.3 人工选择、删改与 3 秒无损重划分操作方式
1. **整源剔除/按需组合（推荐首选）**：
   - 若希望零图库水印的**纯实拍核心池（10,007 张 Tier A / 2,845 张高置信真实海雾）**，下游读取时直接跳过 4 个网图源目录（`marine_obj_insseg`、`marishipinsseg`、`mcships_lite`、`small_shipinsseg`）即可；
   - 若不希望带摄像头角落时间 OSD，可再单独排除 `seaships7000` 和/或 `wutdet_partA`；若不喜青绿偏色，可单独排除 `modd2_keyframes`。
2. **人工逐图删除单张软链接**：
   - 直接在 `curated_clear/tierA_overcast_neutral/<source>/` 或 `curated_real_hazy/high_conf_real_hazy/<source>/` 下删除任意软链接文件，**绝对不会删除 `raw_sources/` 下的原始文件**，随时可复原。
3. **3 秒免重算调整任意阈值重建全部目录视图**（无需重跑 GPU 特征提取）：
   ```bash
   cd /home/xieyuhang/Learn/BasicSR
   # 示例：将单船占比收紧到 0.28，或放宽最小边长到 384 以召回 mastr1325
   taskset -c 0-7,12-31 /home/xieyuhang/miniconda3/envs/basicsr/bin/python \
     research/data_maritime_source_curation/tools/build_curated_views.py \
     --merged-csv datasets/MaritimeSourcePool/manifests/merged_with_dedup.csv \
     --pool-root datasets/MaritimeSourcePool \
     --clear-max-ship-single 0.32 \
     --clear-max-ship-union 0.42 \
     --min-side 448
   ```
   重建后立即运行程序验证：
   ```bash
   taskset -c 0-7,12-31 /home/xieyuhang/miniconda3/envs/basicsr/bin/python \
     research/data_maritime_source_curation/tools/verify_curation.py \
     --pool-root datasets/MaritimeSourcePool \
     --out-json research/data_maritime_source_curation/verification_report.json
   ```

---

## 5. 双门禁验证结论

- **程序完整性校验（`verification_report.json`）**：**`status = "passed"`**，`errors = []`
  - 全量审计：`92,501` 张；
  - 损坏软链接：`0`；
  - 清单/JSON/磁盘计数偏差：`0`（`count_mismatches = {}`）；
  - 清晰池与真实海雾池测试集泄漏：`0`；
  - 重复 `SHA256` / 近重复漏网：`0`；
  - 随机抽样 200 张真实 `cv2.imread` 图像解码：`200 / 200` 通过（`0` 失败）；
  - `d533` 剩余磁盘：`494.83 GB`。
- **三轮视觉审计复核**：逐图检查全局 10 桶拼图、YOLO 边界拼图及主要来源分桶拼图，确认 Round-3 产出中：
  - `tierA_overcast_neutral` 画面自然、阴天/柔和中性光一致、大船特写与竖屏网图已清除；
  - `tierB_bright_sunny` 与 `tierA` 光照分层清晰；
  - `high_conf_real_hazy` 均匀随机抽检 25/25 均为真实海雾/江雾实拍场景；
  - 拒绝桶误杀率极低，且全部样本按原因与来源留档可复查。
