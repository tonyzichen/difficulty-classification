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

后续命令均在项目根目录的虚拟环境中运行。

## 演示数据与评估

[data/test.jsonl](data/test.jsonl) 包含 2,224 道演示题，来自 CJEval 和 K12 STEM CoT。数据来源见 [数据获取与清理方案](docs/数据获取与清理方案.md)。

E3 的准确率为 **85.03%**，Macro-F1 为 **89.21%**。

逐题预测、整体指标和分来源指标保存在 `results/` 下。查看 [结果报告](results/report.md)、[八组指标汇总](results/comparison.csv) 和 [模型对比图](results/figures/F5_comparison.png)。

## 训练

`results/` 只保存最终指标、逐题预测和图表，不含原始数据快照、训练权重和逐轮训练日志。重新训练时使用新的运行目录（下文以 `runs/` 为例），不要覆盖 `results/`。

训练前可先运行冒烟检查，验证设备、TextCNN 输出形状、BERT 注意力掩码和两步梯度：

```bash
python -m src.smoke_test --output runs/smoke.json
```

按 E1（TextCNN）、E2（BERT）、E3（BERT 加门控注意力）、E_aug_control（无增强）和 E_aug（选项重排增强）训练全部深度模型：

```bash
python -m src.experiments train --runs-dir runs
```

首次 BERT 相关运行会读取 `google-bert/bert-base-chinese` 的本地缓存，没有缓存时需要联网下载。每组结果写入 `runs/<模型名>/`，包含 `best/` 权重、`config.json`、`history.csv` 和 `summary.json`。只训练单个模型时添加 `--only E1`、`--only E2` 等；E3 和两组增强对照需要同一 `runs/` 下已完成的 E2（共享其 `initial.pt`）。显存不足时在训练命令中添加 `--small-batch`（BERT 批大小 4、梯度累积 4），`--seed` 可修改随机种子（默认 42）。

## 评估与分析

训练完成后，计算规则基线 B0/B1/B2 和五组深度模型的测试集整体指标、分来源指标及逐题预测：

```bash
python -m src.experiments evaluate --runs-dir runs
```

结果保存在 `runs/metrics/<模型名>/`，包括 `metrics.json`、`predictions.csv` 和 `by_source.csv`，深度模型另有 `lengths.csv`。只评估单个已训练模型可添加 `--only E3`；也可直接调用评估脚本：

```bash
python -m src.evaluate --baselines --output-dir runs/metrics
python -m src.evaluate --run-dir runs/E3 --output-dir runs/metrics/E3 --batch-size 16
```

`--baselines` 只计算 B0/B1/B2，`--run-dir` 读取对应目录下的 `best/`。生成 F1～F7 图表和指标汇总表：

```bash
python -m src.visualize --runs-dir runs
```

图表输出到 `runs/figures/`，汇总表为 `runs/metrics/comparison.csv`。该脚本需要完整的运行目录（各组测试指标、训练历史和训练摘要）；图表中文显示异常时，可用 `--font-file /path/to/font.ttf` 指定字体文件。仓库 `results/` 中已提供最终结果，可直接查看；其中不含训练日志和权重，不能直接作为 `--runs-dir` 重新绘图。

## 单题推理与 HTTP 服务

训练保存的 `best/` 目录可直接用于单题预测，需保持目录完整（包含权重、模型配置、标签映射和分词器文件）。以下示例使用 E3：

```bash
python -m src.predict --checkpoint runs/E3/best \
  --ques-type 单选题 --text '下列哪个数是质数？ A. 4 B. 6 C. 7 D. 9'
```

也可用 `--input-json` 读取 JSON 文件，例如 `{"text":"题干","ques_type":"单选题","options":{"A":"4","B":"7","C":"9"}}`。

面向智卷有方的 HTTP 服务位于 `web/`，提供 `POST /v1/question-difficulty`，支持 Bearer 鉴权和批量预测。运行服务需要提供完整的 E3 checkpoint。安装、启动、HTTPS 部署与联调配置见 [服务说明](web/README.md)。
