---
title: DNA 与表观基因组
linkTitle: DNA
description: 人类基因组 DNA 序列模态介绍、常见数据集与 GUE 剪接位点分类实测效果。
weight: 50
url: /zh/modalities/dna/
---

## 模态介绍

DNA 序列由 `A`、`C`、`G`、`T` 四种碱基构成，承载基因编码区、内含子/外显子边界与顺式调控元件等关键信息。由于 BPE 分词会打乱单碱基分辨率且上下文基序（如剪接供体/受体位点周围的保守基序）具有强烈方向与位置敏感性，通用语言模型往往难以直接从纯文本 DNA 字符中高精度定位边界。

Sage-SciPerception 借助在多物种基因组上预训练的 **DNABERT-2** 作为上游骨干与任务适配读出模块，将 400 bp 人类 DNA 片段中心边界处的三分类概率特征（`[1, 3]`）注入轻量级投影器，结合语言模型的思维链推理与结构化 JSON 输出完成高精度分类。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **GUE（Genome Understanding Evaluation）`splice/reconstructed`** | 覆盖人类剪接位点（acceptor / donor / neither）及启动子、表观遗传修饰等基因组理解基准 | `gue-splice`（4,562 条测试序列，按正反互补序列组严格去重隔离） |
| **Genomic Benchmarks / Nucleotide Transformer Tasks** | 涵盖增强子、染色质可及性与物种基因组分类的公开基准 | 同属基因组基础模型评测体系 |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **人类 DNA 剪接位点三分类**（`0` acceptor、`1` donor、`2` neither，严格 JSON 标签输出） |
| 核心评测效果 | **GUE splice MCC = 87.87%**（v0.1.0 发布 checkpoint `glm-5.3-flash/dna/splice`） |
| 输入接口特点 | 400 bp 片段中心边界的 `[1, 3]` 任务适配 DNABERT-2 校准概率读出 |

- 技术参数与配置细节：[GUE splice 任务规格卡](/docs/tasks/dna-splice/)
- 公开推理示例：[`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py)
- 公开训练样例：[HF `samples/dna/splice/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/dna/splice)
## v0.4.0 扩展：表观基因组染色质轨迹（`epi-encode`）

`v0.4.0` 在本模态分组中新增**表观基因组染色质调控态预测**（**ENCODE GRCh38 K562**，`encode-k562-chromatin-v1`，chr8/chr9 染色体隔离测试集）。使用冻结 **Enformer** 提取链等变 3,072 维染色质表征（`[65, 3072]`）并结合 5 类校准读出（`side.npy`），取得 **Macro-F1 = 62.63%**、**准确率 = 62.76%**。

- 技术参数与配置细节：[ENCODE K562 染色质任务规格卡](/docs/tasks/epi-encode/)
- 公开训练样例：[HF `samples/epi/epi-encode/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/epi/epi-encode)
