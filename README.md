# 医疗影像 AI 鲁棒性与公平性评测系统

> 基于 MedMNIST-C 的医学工程 / AI 课程结课作业。评测基线模型在图像腐蚀（模拟分布漂移）下的性能退化、校准退化与子组差异，并提供完整可复现流水线。
>
> **本系统仅使用公开、脱敏、明确标注"非临床用途"的数据集，不涉及真实患者隐私。**

## 一句话结论

即使在受控的教育数据集上，图像腐蚀也会让模型性能显著下降并放大子组差距；模型的信心（校准）在漂移下不可靠，单一指标告警容易产生误报——这正是医疗 AI 落地时"算法指标 ≠ 临床获益"的一个可复现缩影。

## 核心结果（3 个随机种子 42/43/44，均值 ± 标准差）

| 指标 | 数值 |
|---|---|
| 干净集 Accuracy / Balanced accuracy | 0.5058 ± 0.0095 / 0.3977 ± 0.0214 |
| QWK / ECE（温度标定后） | 0.5730 ± 0.0371 / 0.0729 ± 0.0103 |
| Balanced accuracy 下降（severity 1 → 5） | 0.0143 → 0.0361 → 0.0512 → 0.0724 → **0.0924** |
| 最敏感腐蚀（severity 5） | `contrast_down` −0.1937、`brightness_down` −0.1802、`gaussian_noise` −0.1436 |
| 最不敏感腐蚀 | `motion_blur` −0.0058、`defocus_blur` −0.0127 |
| 子组最大差距 | 0.0968 |
| 漂移告警 | 25 / 40（severity 1 的 2/8 增至 severity 5 的 8/8） |

> 注：RetinaMNIST 为 28×28 教育数据，上述数值为**原型/教学验证**水平，不构成临床结论。完整分析见论文。

## 目录结构

```
.
├── README.md                          # 本文件（项目入口）
├── README_环境与操作文档.md            # 详细安装 / 操作 / 排错手册
├── 论文_问题与解决过程及安全性分析.md   # 课程论文（含问题-解决过程 + 安全分析）
├── LICENSE                            # MIT（代码）+ 数据/第三方资产声明
├── environment.yml / requirements.txt             # 环境模板
├── requirements_locked.txt             # 实测导出的精确依赖
├── configs/default.yaml                # 统一实验配置
├── scripts/                            # 8 个可运行脚本
│   ├── common.py                       #   配置/种子/模型/指标/温度标定
│   ├── corruptions.py                  #   腐蚀后端（medmnistc + OpenCV 降级）
│   ├── train_baseline.py               #   训练 + 温度标定
│   ├── eval_robustness.py              #   8 腐蚀 × 5 严重度评测
│   ├── eval_fairness.py                #   子组差距（公平性代理）
│   ├── eval_drift.py                   #   PSI/KL 漂移告警
│   ├── aggregate_repeats.py            #   多次重复聚合（均值±标准差）
│   └── make_figures.py                 #   论文图表 + 输入哈希清单
├── data/retinamnist.npz                # 教育数据（CC BY 4.0，MD5 已校验）
└── results/
    ├── metrics.csv                     # 聚合指标（3 次重复）
    ├── metrics_s42/s43/s44.csv         # 各次原始指标
    ├── baseline_s42/s43/s44.pt         # 模型权重 + 对应 summary.json
    ├── fairness_by_corruption.csv
    ├── drift_report.csv
    └── figures/                        # 4 张论文图 + 腐蚀样例 + manifest
```

## 一键复现（约 8 分钟，CPU 可跑）

```bash
# 0) 环境（二选一）
conda env create -f environment.yml && conda activate medai-robustness
#   或：pip install -r requirements_locked.txt

# 1) 三个种子的完整训练（各 30 epochs）
for s in 42 43 44; do
  python scripts/train_baseline.py --config configs/default.yaml --seed $s --ckpt results/baseline_s$s.pt --epochs 30
done

# 2) 完整测试集腐蚀评测
for s in 42 43 44; do
  python scripts/eval_robustness.py --ckpt results/baseline_s$s.pt --corruptions all --severity 1 2 3 4 5 --out results/metrics_s$s.csv
done

# 3) 聚合 + 分析 + 图表
python scripts/aggregate_repeats.py --inputs results/metrics_s42.csv results/metrics_s43.csv results/metrics_s44.csv --out results/metrics.csv
python scripts/eval_fairness.py --metrics results/metrics.csv --out results/fairness_by_corruption.csv
python scripts/eval_drift.py --metrics results/metrics.csv --out results/drift_report.csv
python scripts/make_figures.py --results results/ --out results/figures/
```

> Windows PowerShell 无 `for` 循环语法，可逐条执行三个 seed 的命令，或见详细文档中的 PowerShell 版本。
> 冒烟测试：训练加 `--epochs 1 --limit 200`，评测加 `--limit 50`。

## 图表预览

| ![准确率 vs 严重度](results/figures/accuracy_vs_severity.png) | ![子组差距](results/figures/fairness_by_corruption.png) |
|---|---|
| ![校准](results/figures/ece_calibration.png) | ![漂移趋势](results/figures/drift_trend.png) |

## 复现性说明

- 所有随机种子固定（42/43/44）；配置集中在 `configs/default.yaml`。
- 依赖精确锁定在 `requirements_locked.txt`（实测环境：Python 3.10 / torch 2.1.0+cpu / numpy 1.26.4 / medmnist 3.0.1）。
- `results/figures/figures_manifest.json` 记录三份输入 CSV 的 SHA-256 与图表清单，可核对论文数字来源。
- 数据 `retinamnist.npz` 从镜像下载后 MD5 与官方一致（`bd4c0672f1bba3e3a89f0e4e876791e4`）。
- 腐蚀后端实际为 `cv2_fallback_v1`（本机未装 ImageMagick），已逐行写入 `metrics.csv` 的 `corruption_source` 列——未冒充官方 API 结果。

## 文档索引

- 环境与操作细节、参数说明、常见问题：[README_环境与操作文档.md](README_环境与操作文档.md)
- 论文（引言 / 系统设计 / 问题与解决过程 / 结果 / 安全性分析 / 结论）：[论文_问题与解决过程及安全性分析.md](论文_问题与解决过程及安全性分析.md)

## 许可

代码 MIT；数据 CC BY 4.0。详见 [LICENSE](LICENSE)。
