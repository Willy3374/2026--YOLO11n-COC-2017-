# YOLO11n 在 COCO 2017 上的复现与消融

本包用于课程提交和结果复测。六组实验均使用完整 COCO train2017 的 118,287 张图训练 30 轮，使用完整 val2017 的 5,000 张图和同一 COCOeval 协议终评。

- [结果分析报告](report.md)
- [六组实验记录表](records/experiment_records.csv)
- [完整验证集复测汇总](records/fullval_retest_summary.json)
- [10 分钟汇报](YOLO11n_10min.pptx)和[逐页讲稿](presentation_notes.md)

## 目录结构

```
.
├── README.md                         # 本文件：环境依赖、数据准备、训练/评估命令、来源与修改
├── report.md                         # 结果分析报告（基线选型、差距归因、消融、负结果、局限与下一步）
├── presentation_notes.md             # 10 分钟汇报逐页讲稿
├── YOLO11n_10min.pptx                # 10 分钟汇报幻灯片
├── requirements-pypi.txt             # Python 依赖锁定清单
│
├── reproduce_yolo11n.py              # 主脚本：数据校验/标签转换、训练与续训、预测导出、COCOeval 汇总
├── download_coco_train.py            # 下载 train2017 官方归档
├── run_yolo11n_full.ps1              # 完整训练入口（参数控制 close_mosaic / scale / seed）
├── run_yolo11n_val.ps1               # 单权重验证入口
├── verify_checkpoints.ps1            # 六组检查点复测入口（先校验 SHA-256，再跑 COCOeval）
│
├── figures/                          # 报告配图
│   ├── training_curves.png           # 逐轮验证 AP 与训练框回归损失曲线
│   └── small_object_examples.png      # 四组小目标预测对照样例
├── licenses/                          # 许可证与样例图片来源
│   ├── Ultralytics-AGPL-3.0.txt
│   └── figure_sources.md
├── provenance/
│   └── experiment_source.bundle      # 实验源代码与原始清单的 Git bundle（来源提交 579d9c5）
│
├── records/                          # 实验记录与复测汇总
│   ├── experiment_records.csv         # 六组实验记录表（配置/种子/GPU/AP/AP50/AP75/时长/Commit）
│   ├── ablation_summary.json          # 消融配对差值与多种子均值、样本标准差计算明细
│   ├── fullval_retest_summary.json    # 完整 val2017 六组复测汇总
│   ├── e2_pause.json                  # E2 中断与续训记录
│   ├── package_validation.json       # 解包后独立复测 E2-s42 的记录
│   ├── manifests/
│   │   ├── train2017.txt              # train2017 118,287 张图像 ID 清单
│   │   └── val2017.txt                # val2017 5,000 张图像 ID 清单
│   └── package_validation_logs/       # 打包复测日志、指标与权重校验值
│
├── runs/                             # 训练与验证运行产物
│   ├── yolo11n_e{0..3}_seed{42,43}/      # 各组训练输出（命名：组别_种子）
│   │   ├── args.yaml                     # Ultralytics 训练参数回显
│   │   ├── experiment.json                # 实验元信息（种子、因素、清单哈希、来源 Commit）
│   │   ├── results.csv                   # 逐轮指标
│   │   ├── training-command.txt           # 实际训练命令
│   │   ├── weights/last.pt                # 最后一轮检查点
│   │   └── train_*.stdout.log             # 训练标准输出日志（含续训分段）
│   ├── yolo11n_e{0..3}_seed{42,43}_val/  # 各组验证输出
│   │   ├── metrics.json                  # COCOeval 六项指标（AP/AP50/AP75/AP_S/AP_M/AP_L）
│   │   ├── cocoeval.log / validation.log # 评估与验证日志
│   │   ├── gpu-check.txt                 # GPU 环境记录
│   │   ├── pip-freeze.txt                # 验证环境依赖快照
│   │   └── weights-sha256.txt            # 检查点 SHA-256 校验值
│   ├── fullval_20261129_*/               # 六组完整 val2017 复测结果
│   └── yolo11n_official_val/             # 官方发布权重的本地复测记录
│
└── weights/
    └── yolo11n.pt                    # 官方 YOLO11n 参考权重
```

### 文件与目录说明

| 路径 | 说明 |
|---|---|
| `reproduce_yolo11n.py` | 命令行主脚本，`prepare` 负责 COCO 数据校验、图像 ID 核对与 YOLO 标签/验证 YAML 生成；训练、续训、预测导出与 COCOeval 汇总由各入口脚本调用。 |
| `run_yolo11n_full.ps1` | 从随机初始化完整训练，按 `RunName / CloseMosaic / Scale / Seed` 传参，训练后自动评估最后一轮权重，中断后同名同参可续训。 |
| `verify_checkpoints.ps1` | 复测附带检查点：校验权重 SHA-256，FP32、640 输入导出预测，用 COCOeval 计算指标并与原记录比对。 |
| `run_yolo11n_val.ps1` | 对单个权重（如官方参考权重）跑验证并汇总指标。 |
| `records/experiment_records.csv` | 核心实验记录表，每行一组实验，含模型/配置路径、改动说明、种子、GPU、训练图像数、训练时长、AP/AP50/AP75/AP_S/AP_M/AP_L、权重哈希、来源 Commit 与产物目录。 |
| `records/ablation_summary.json` | 各组配对差值（如 E2−E0）与两种子均值、样本标准差的计算明细，对应报告中的消融表。 |
| `runs/<case>_seed<seed>/` | 一组训练的全部产物：参数、元信息、逐轮结果、训练命令、检查点与 stdout 日志。 |
| `runs/<case>_seed<seed>_val/` | 对应验证的产物：COCOeval 指标、日志、GPU 与依赖环境快照、权重校验值。 |
| `provenance/experiment_source.bundle` | 来源提交 `579d9c5e51fb40c7e70dce5a8a9417a33a1d52c6` 的 Git bundle，可用 `git clone .\provenance\experiment_source.bundle .\source_snapshot` 还原当时源码。 |

## 代码来源与修改

基线由 Ultralytics 8.4.0 提供，使用官方的 YOLO11n 检测模型 YAML 和训练、验证入口。改动通过训练参数传入。E1 修改 `close_mosaic`，E2 修改 `scale`，E3 同时采用两项设置。实验脚本实现 COCO 数据校验、标签转换、训练和续训、预测导出及 COCOeval 汇总。Ultralytics 按 AGPL-3.0 发布，pycocotools 2.0.11 的上游分发采用 FreeBSD 许可证。[Ultralytics 源码](https://github.com/ultralytics/ultralytics/tree/v8.4.0) · [Ultralytics 许可原文](licenses/Ultralytics-AGPL-3.0.txt) · [pycocotools 许可原文](https://github.com/ppwwyyxx/cocoapi/blob/master/license.txt) · [样例来源](licenses/figure_sources.md)

六组正式训练的提交号均为 `579d9c5e51fb40c7e70dce5a8a9417a33a1d52c6`。源代码和原始清单保存在 [Git bundle](provenance/experiment_source.bundle)。可使用 `git clone .\provenance\experiment_source.bundle .\source_snapshot` 查看该提交。实验记录表链接到每组的配置、训练记录、权重和评价结果。历史日志中的绝对路径用于回溯原机。下面的命令在解包目录生成本机数据配置。

## 环境与依赖

在解包目录打开 PowerShell 7。实验环境是 Windows、Python 3.12.16、RTX 5070 Ti、NVIDIA 驱动 621.01、PyTorch 2.11.0+cu130、torchvision 0.26.0+cu130 和 Ultralytics 8.4.0。GPU 运行要求支持 CUDA 13.0 的 NVIDIA 驱动。安装环境的路径须与下列命令一致。[PyTorch 安装矩阵](https://pytorch.org/get-started/previous-versions/#v2110)

```powershell
conda create --yes --prefix ".\.envs\yolo11" python=3.12.16 pip
$py = Join-Path $PWD '.envs\yolo11\python.exe'
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
& $py -m pip install -r .\requirements-pypi.txt
& $py -m pip check
$env:YOLO_CONFIG_DIR = $PWD.Path
$env:YOLO_AUTOINSTALL = 'false'
```

## 准备 COCO 数据

将官方归档放在 `datasets/downloads`。只复测检查点时准备两份验证相关归档。训练时另需 `train2017.zip`，下载和解压共需约 40 GB 数据空间。[COCO 官方数据页](https://cocodataset.org/#download)

| 归档 | SHA-256 |
|---|---|
| [val2017.zip](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/zips/val2017.zip) | `4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05` |
| [annotations_trainval2017.zip](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) | `113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268` |
| [train2017.zip](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/zips/train2017.zip) | `69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929` |

使用 `Get-FileHash -Algorithm SHA256` 核对归档，然后运行以下命令。已有同一份官方归档时可直接复用。验证准备会核对官方 5,000 个图像 ID，并生成 YOLO 标签和验证 YAML。

```powershell
& $py .\reproduce_yolo11n.py prepare
```

## 复测检查点

```powershell
# 先复测 E2 种子 42
.\verify_checkpoints.ps1 -Case E2 -Seed 42

# 逐一复测全部六组
.\verify_checkpoints.ps1

# 校验官方参考权重
.\run_yolo11n_val.ps1 -RunName yolo11n_official_course_check
```

复测脚本校验权重 SHA-256，要求日志报告 5,000 张图，使用 FP32 和 640 输入导出预测，并用 COCOeval 计算指标。每次运行在 `runs/course_val_*` 写入汇总与相对原记录的差值。样例 E2 种子 42 的预期指标为 AP 24.978257%、AP50 36.304763%、AP75 27.090996%、AP_S 11.979732%。

## 从随机初始化训练

```powershell
& $py .\download_coco_train.py
& $py .\reproduce_yolo11n.py prepare --split train2017 --labels-only

.\run_yolo11n_full.ps1 -RunName course_train_e0_s42 -CloseMosaic 10 -Scale 0.5 -Seed 42
.\run_yolo11n_full.ps1 -RunName course_train_e2_s42 -CloseMosaic 10 -Scale 0.7 -Seed 42
```

其余组按下表传参，每次新训练使用不同的 `RunName`。训练脚本核对并解压完整训练图像，采用 batch 32、SGD 和 AMP。训练后自动评估最后一轮权重。中断后使用同一名称和参数可从已有检查点续训。

| 组别 | CloseMosaic | Scale | 记录中的种子 |
|---|---:|---:|---|
| E0 | 10 | 0.5 | 42、43 |
| E1 | 5 | 0.5 | 42 |
| E2 | 10 | 0.7 | 42 |
| E3 | 5 | 0.7 | 42、43 |

原 E2 在第 2 轮结束后恢复，E2 的发布检查点可直接复测。新训练在恢复状态或硬件软件栈变化时可能产生不同的训练轨迹。课程中的跨人员复测可采用附带权重并记录独立运行环境和六项指标。
