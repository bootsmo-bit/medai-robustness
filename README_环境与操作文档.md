# 环境与操作文档

## 基于 MedMNIST-C 的医疗影像 AI 鲁棒性与公平性评测系统

> 本文档用于课程结课作业的可复现交付。按本文步骤操作，可从零搭建环境、获取公开数据、运行评测并生成论文所需图表。
>
> 配套文件：`environment.yml`、`requirements.txt`、`论文_问题与解决过程及安全性分析.md`
>
> 注意：本系统只使用公开、脱敏、明确标注“非临床用途”的数据集；不涉及真实患者隐私数据。

---

## 1. 项目概述

本系统面向医学工程/AI 课程，实现一个可运行的评测流水线：

1. 用 **MedMNIST 的 RetinaMNIST**（糖尿病视网膜病变分级）训练基线模型；
2. 用 **MedMNIST-C API** 在测试阶段实时施加 9 类医学影像腐蚀、5 个严重度，模拟真实分布漂移；
3. 计算准确率、平衡准确率、二次加权 Kappa、ECE（校准误差）、PSI/KL 漂移指标；
4. 把“腐蚀类型/严重度”作为**模拟子组**，进行鲁棒性与公平性代理评估；
5. 输出 CSV 指标和可视化图，供论文与课堂展示使用。

---

## 2. 目录结构（建议）

```
medai-robustness/
├── environment.yml              # conda 环境模板
├── requirements.txt             # pip 依赖模板
├── requirements_locked.txt      # 本次正式实验实际环境的精确锁定版本
├── README_环境与操作文档.md      # 本文档
├── 论文_问题与解决过程及安全性分析.md
├── configs/
│   └── default.yaml             # 数据集、模型、腐蚀、种子等配置
├── scripts/
│   ├── common.py                # 配置、种子、模型、指标、校准等公共函数
│   ├── corruptions.py           # medmnistc API + OpenCV 降级腐蚀后端
│   ├── train_baseline.py        # 训练基线模型并保存温度参数
│   ├── eval_robustness.py       # 腐蚀鲁棒性评测
│   ├── aggregate_repeats.py     # 多次重复结果聚合（均值±标准差）
│   ├── eval_fairness.py         # 子组/公平性代理指标
│   ├── eval_drift.py            # 漂移检测与告警
│   └── make_figures.py          # 生成论文图表
├── results/
│   ├── baseline_s42.pt / s43.pt / s44.pt   # 三次独立训练的 checkpoint
│   ├── metrics_s42.csv / s43.csv / s44.csv # 三次独立评测的原始指标
│   ├── metrics.csv              # 聚合后的正式指标（均值 + _std）
│   ├── fairness_by_corruption.csv
│   ├── drift_report.csv
│   └── figures/
└── notebooks/
    └── demo.ipynb               # 课堂展示用 Notebook（可选）
```

> 说明：`scripts/` 下脚本已全部实现，第 5 节命令可直接运行。第 6 节保留为手工复现思路，便于理解每一步在做什么。

---

## 3. 环境安装

### 3.1 使用 conda（推荐）

```bash
# 1) 创建环境
conda env create -f environment.yml

# 2) 激活
conda activate medai-robustness

# 3) 验证（medmnistc 为可选依赖，缺失时脚本会自动回退）
python -c "import torch, medmnist, yaml; print(torch.__version__, torch.cuda.is_available())"
```

若你的机器有 NVIDIA GPU，请删除 `environment.yml` 中的 `cpuonly` 行，并改为安装与驱动匹配的 PyTorch/CUDA 版本。验证命令中若 `torch.cuda.is_available()` 为 `True`，说明 GPU 可用。

### 3.2 使用 pip（无 conda 时）

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3.3 生成最终锁定文件（必须做）

跑通全部流程后执行 `pip freeze > requirements_locked.txt`。本次正式实验的锁定文件已生成：**Python 3.10.11 / torch 2.1.0+cpu / torchvision 0.16.0+cpu / numpy 1.26.4 / medmnist 3.0.1**，未安装 `medmnistc`，实际腐蚀后端为 `cv2_fallback_v1`。

若你使用 conda 环境，再额外执行 `conda env export --no-builds > environment_locked.yml`。本机正式实验是在独立 Python 3.10 环境中完成的，因此只交付 `requirements_locked.txt`；不要把它与 `environment.yml` 模板中建议的 torch 2.3.1 混用。

---

## 4. 数据获取与许可

### 4.1 MedMNIST 基础数据

`medmnist` 包会在首次运行时自动下载 RetinaMNIST。也可显式指定：

```python
from medmnist import RetinaMNIST
train = RetinaMNIST(split='train', download=True, size=28)
test  = RetinaMNIST(split='test',  download=True, size=28)
```

- MedMNIST 设计为**教育/快速原型**用途，明确声明“not intended for clinical use”。
- 数据多为 28×28 标准化图像，无需医学背景即可处理。
- 来源：https://medmnist.com/v1

### 4.2 MedMNIST-C 腐蚀（关键：不要下载整包）

MedMNIST-C 的 Zenodo 整包中单个数据集 zip 可达 **14–46 GB**（如 bloodmnist 14.3 GB、chestmnist 46.6 GB、pathmnist 37.9 GB），不适合课程作业下载。

正确做法：使用官方 API **在本地对已加载的小图实时生成腐蚀**。

```bash
pip install medmnistc==0.1.0
```

注意：`medmnistc` 依赖 Wand/ImageMagick。Windows 若未安装 ImageMagick，导入会失败；本项目的 `scripts/corruptions.py` 会自动回退到基于 OpenCV 的实现（`cv2_fallback_v1`），沿用 RetinaMNIST-C 相同的 8 种腐蚀与严重度参数，并在 `metrics.csv` 的 `corruption_source` 列明确标注。论文中必须写清实际使用的是哪个后端，不能把回退结果写成官方 API 结果。

RetinaMNIST 实际提供 8 种腐蚀：`pixelate`、`jpeg_compression`、`gaussian_noise`、`speckle_noise`、`defocus_blur`、`motion_blur`、`brightness_down`、`contrast_down`，每种 5 个严重度。论文中需引用 MedMNIST-C 原始论文（Di Salvo et al., 2024）并说明 API 版本/回退实现。

### 4.3 数据引用（写进论文参考文献）

- Yang et al., *MedMNIST Classification Decathlon*, 2021/2023.
- Di Salvo, Doerrich, Ledig, *MedMNIST-C: Comprehensive benchmark and improved classifier robustness by simulating realistic image corruptions*, MICCAI 2024 Workshop / arXiv:2406.17536.
- 原始 RetinaMNIST 数据来源请见 MedMNIST 官网说明。

---

## 5. 一键复现命令

```bash
# 0) 激活环境
conda activate medai-robustness

# 1) 三次独立训练（每次内部保留 20% 训练数据用于温度标定）
for s in 42 43 44; do
  python scripts/train_baseline.py --config configs/default.yaml --seed $s \
    --ckpt results/baseline_s$s.pt --epochs 30
done

# 2) 三次完整鲁棒性评测（全部腐蚀类型、severity 1–5）
for s in 42 43 44; do
  python scripts/eval_robustness.py --ckpt results/baseline_s$s.pt \
    --corruptions all --severity 1 2 3 4 5 --out results/metrics_s$s.csv
done
# 单独再跑一次带 --examples 的命令生成腐蚀样例拼图

# 3) 聚合三次重复（无后缀列=均值，_std 列=样本标准差）
python scripts/aggregate_repeats.py \
  --inputs results/metrics_s42.csv results/metrics_s43.csv results/metrics_s44.csv \
  --out results/metrics.csv

# 4) 公平性代理指标（按腐蚀类型分组）
python scripts/eval_fairness.py --metrics results/metrics.csv --out results/fairness_by_corruption.csv

# 5) 漂移检测
python scripts/eval_drift.py --metrics results/metrics.csv --out results/drift_report.csv

# 6) 生成论文图表
python scripts/make_figures.py --results results/ --out results/figures/
```

> Windows 用户把 `for` 循环改成依次执行三条命令即可。快速冒烟测试：在训练命令后加 `--epochs 1 --limit 200`，在评测命令后加 `--limit 50`，先确认整条链路能跑通，再去掉参数跑完整实验。

### 5.1 关键参数

| 参数 | 建议值 | 说明 |
|---|---|---|
| `--seed` | 42 / 43 / 44 | 三次独立重复的随机种子，保证可复现 |
| `--size` | 28 | MedMNIST 图像尺寸；GPU 充足可用 64/128 |
| `--epochs` | 30 | 基线训练轮数，正式实验为 30 |
| `--batch-size` | 64 | CPU 训练可降到 32 |
| `--severity` | 1–5 | MedMNIST-C 腐蚀严重度 |
| `--corruptions` | all | 也可指定 `noise,blur` 或单个腐蚀名 |
| `--source` | auto | `medmnistc_api` / `cv2_fallback` / `auto`；结果 CSV 会记录实际后端 |
| `--examples` | 关 | 打开后额外输出腐蚀样例拼图，适合课堂展示 |
| `--limit` | 0 | 限制样本数用于冒烟测试，正式结果必须为 0 |
| `--inputs` | 三份 metrics_s*.csv | `aggregate_repeats.py` 的输入，次数须一致 |

---

## 6. 无脚本时的手工复现步骤（Notebook）

1. 加载 RetinaMNIST train/test；
2. 定义小型 CNN 或 ResNet18，训练 20–50 epoch；
3. 记录干净测试集指标；
4. 对测试集逐个施加 MedMNIST-C 腐蚀（severity 1–5）；
5. 对每个腐蚀×严重度组合记录 balanced accuracy、kappa、ECE；
6. 以腐蚀类型为子组，画 grouped bar chart；
7. 计算干净集与腐蚀集的 PSI/KL，设定告警阈值；
8. 导出 `metrics.csv` 与图表。

---

## 7. 预期输出

- `results/baseline.pt` 与 `baseline_summary.json`： checkpoint 与训练摘要（含温度、各 epoch 曲线）；
- `results/metrics.csv`：每行 = 腐蚀类型 + 严重度 + 指标 + 实际腐蚀后端；
- `results/fairness_by_corruption.csv`：各子组指标及最大-最小差距；
- `results/drift_report.csv`：PSI/KL 与是否触发告警；
- `results/figures/`：`accuracy_vs_severity.png`、`fairness_by_corruption.png`、`ece_calibration.png`、`drift_trend.png`、`corruption_examples.png`（若启用 `--examples`）、`figures_manifest.json`（输入 CSV 哈希）；
- `notebooks/demo.ipynb`（可选）：课堂展示用，至少包含一张对比图和一段结论。

> 论文中所有数字必须来自你实际运行结果，禁止沿用模板中的示例值。

---

## 8. 常见问题与解决

| 问题 | 解决 |
|---|---|
| MedMNIST 自动下载报 502 | 代理无法访问 Zenodo。手动下载 `retinamnist.npz` 到项目 `data/` 目录（3.29 MB），并校验 MD5 必须为 `bd4c0672f1bba3e3a89f0e4e876791e4`。可用镜像：`https://hf-mirror.com/datasets/albertvillanova/medmnist-v2/resolve/main/data/retinamnist.npz` |
| `Failed to setup the default root directory` | MedMNIST 不会自动创建 `root`。脚本已在 `common.py::load_medmnist_dataset` 中自动 `mkdir`，若自己写脚本需手动建 `data/` |
| `import torch` 报 NumPy 1.x/2.x ABI 警告 | torch 2.1 与 NumPy 2 不兼容，降级 `pip install numpy==1.26.4` |
| MedMNIST-C 整包太大 | 不下载 Zenodo zip，改用 `medmnistc-api` 实时腐蚀 |
| `import medmnistc` 失败 | 多为 ImageMagick/Wand 未装。可安装 ImageMagick，或直接使用默认的 `cv2_fallback` 后端（脚本会自动回退并标注） |
| PyTorch/CUDA 冲突 | CPU 环境用 `cpuonly`；GPU 环境按官网命令重装对应版本 |
| 腐蚀后准确率全部为 0 | 检查图像归一化是否与训练一致；检查 severity 是否过高 |
| 子组指标波动大 | 固定 seed，多次重复取均值，并在论文中说明方差 |
| 图表中文乱码 | matplotlib 设置 `font.sans-serif = ['SimHei']`（Windows）或安装中文字体 |

---

## 9. 可复现性检查清单

- [x] `requirements_locked.txt` 已导出并提交（本次正式实验实际环境）
- [ ] 若使用 conda，`environment_locked.yml` 已导出并提交
- [x] 三个随机种子（42/43/44）已固定，训练与评测结果均已保存
- [x] 数据版本、腐蚀后端来源（`corruption_source`）已记录
- [x] 手动下载的 RetinaMNIST MD5 已与官方值比对一致
- [x] 所有命令可执行且输出路径存在，图表清单已记录输入 CSV 哈希
- [x] 论文中数字来自 `results/metrics.csv`，与图表一致
- [x] 未使用任何真实患者数据

---

## 10. 许可与伦理声明

- MedMNIST 与 MedMNIST-C 均为公开研究/教育数据集，不可用于临床诊断。
- DermaMNIST 使用 CC BY-NC 4.0，其他多为 CC BY 4.0；论文中需按实际使用的数据集标注许可。
- 本系统输出的“公平性”是基于腐蚀子组的代理评估，不代表真实人群公平性结论。

---

## 11. 参考链接

- MedMNIST 官方：https://medmnist.com/v1
- MedMNIST-C 论文：https://openreview.net/forum?id=Xcx26kAorO
- MedMNIST-C API：https://github.com/francescodisalvo05/medmnistc-api
- MedMNIST-C Zenodo（大数据包说明）：https://zenodo.org/records/11471504
