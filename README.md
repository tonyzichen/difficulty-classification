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

E3 的准确率为 **85.03%**，Macro-F1 为 **89.21%**。这些分数仅适用于演示集。

逐题预测、整体指标和分来源指标保存在 `results/` 下。查看 [结果报告](results/report.md)、[八组指标汇总](results/comparison.csv) 和 [模型对比图](results/figures/F5_comparison.png)。

## HTTP 推理服务

面向智卷有方的 Python 服务位于 `web/`，提供 `POST /v1/question-difficulty`，支持 Bearer 鉴权和批量预测。运行服务需要提供完整的 E3 checkpoint。安装、启动、HTTPS 部署与联调配置见 [服务说明](web/README.md)。
