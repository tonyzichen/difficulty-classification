# 中文试题难度分类

## 项目背景

本项目根据中文纯文本题目预测简单、中等或困难。以 TextCNN 为基线，用公开的 `google-bert/bert-base-chinese` 权重初始化 BERT 并全参数微调，比较门控注意力池化和训练集选项重排的效果。

## 环境准备

建议使用 Python 3.11。在本地终端进入项目根目录，创建虚拟环境并安装依赖。以下命令使用 Bash，适用于 macOS 和 Linux。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch
python -m pip install -r requirements.txt
```

使用 NVIDIA GPU 时，按设备选择对应的 PyTorch 安装命令，替换上面的 `python -m pip install torch`。[PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/)

程序按 CUDA、MPS、CPU 的顺序选择设备，在支持原生 BF16 的 NVIDIA GPU 上启用混合精度。BERT 显存不足时，可在训练命令中添加 `--small-batch`。

后续命令均在项目根目录的虚拟环境中运行。正式数据和划分保存在 `data/`，实验结果写入 `results/`。

## 数据来源和清洗

原始快照放在 `source/` 下，包含以下三个来源。获取方式和字段说明见 [数据获取与清理方案](docs/数据获取与清理方案.md)。

- [CJEval](https://github.com/SmileWHC/CJEval)，初中试题，读取 `source/CJEval/` 下的原始划分，也支持上游的 `data/CJEval_data/` 目录结构。
- [EduQS](https://huggingface.co/datasets/chaosY/EduQS)，按学段和学科组织的试题。本地快照的题目均含题面图片，清洗后不进入纯文本数据集。
- [K12 STEM CoT](https://huggingface.co/datasets/lfaviate/China-K12-STEM-10K-CoT-Reasoning)，七至十二年级数学、物理和化学题，读取 `source/K12/` 下三个 JSONL 划分。

清洗时合并原始划分，统一题型、题面和三级难度标签，清理文本并保留公式、选项和小问。程序剔除依赖图片或题面不完整的记录，处理重复题及标签冲突，再按题组划分训练集、验证集和测试集。输出包含 JSONL 数据、来源与划分清单、逐条审计和质量统计。复核文件和来源版本分别通过 `--review-decisions` 和 `--source-revisions` 指定。

K12 的 `Medium-Hard` 和 `Hard` 固定归为困难（标签 `2`）。仓库已提供清洗后的三份划分文件，可直接用于训练。需要从原始快照复现时，执行以下命令。

```bash
python clean.py --source-revisions configs/source_revisions.json \
  --review-decisions configs/label_review_decisions.csv
python -m src.check_data
```

## 正式训练

完整实验依次训练 E1（TextCNN）、E2（BERT）、E3（BERT 加门控注意力）、E_aug_control（无增强）和 E_aug（选项重排）。E3 从 E2 的初始权重复制共享参数，增强实验两组共用 E2 初始权重并以相同的固定轮数运行。

```bash
python -m src.smoke_test
python -m src.experiments train --runs-dir results/
```

冒烟检查和首次 BERT 训练会读取公开权重的本地缓存或下载权重。训练日志和最佳模型保存在各实验目录中。使用 `--only E2` 等参数可单独运行指定实验，E3 和增强对照需要同一结果目录下已完成的 E2。重跑已有实验时使用新的结果目录。

## 测试、画图和单题预测

训练完成后，运行测试并生成图表。

```bash
python -m src.experiments evaluate --runs-dir results/
python -m src.visualize --runs-dir results/
```

指标和预测明细保存在各结果目录的 `metrics/`，图表保存在 `figures/`。中文字体显示异常时，绘图命令可添加 `--font-file` 指定字体文件。

单题预测直接读取训练保存的 `best/` 目录。以下命令使用 E3 模型。

```bash
python -m src.predict --checkpoint results/E3/best \
  --ques-type 单选题 --text '下列哪个数是质数？ A. 4 B. 6 C. 7 D. 9'
```

也可通过 `--input-json` 输入 JSON 文件，例如 `{"text":"题干","ques_type":"单选题","options":{"A":"4","B":"7","C":"9"}}`。预测时保留完整的 `best/` 目录。
