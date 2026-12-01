---
title: 光谱（Spectra）
linkTitle: 光谱
description: 分子红外、拉曼与紫外—可见吸收/散射光谱模态介绍、常见数据集与 QM9S 实测效果。
weight: 10
url: /zh/modalities/spectra/
---

![三谱联合分子结构识别演示](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/spectra-zh.gif)

## 模态介绍

分子光谱（红外光谱 IR、拉曼光谱 Raman、紫外—可见吸收光谱 UV-Vis）记录分子在不同波数或波长处对电磁波的吸收与散射响应，分别反映化学键振动模式、极化率变化与电子跃迁能级。

与直接输入 SMILES 文本不同，光谱是连续且多峰耦合的一维测量曲线，三类谱图各有独立的横轴范围与物理尺度。若把高密度的连续谱强数值直接序列化成纯文本数字，不仅 token 开销极大，还会破坏局部峰形与跨谱图互补关系。Sage-SciPerception 将 IR、Raman 与 UV-Vis 统一切分为 50 维谱图片段（共 347 个片段），并通过离散 `modality` 通道区分三种谱型，使语言模型直接从对齐后的谱段嵌入进行跨谱推理与分子结构还原。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **QM9S（DiffSpectra）** | 基于 QM9 有机小分子构建的模拟多谱基准，包含成对的 IR、Raman 与 UV-Vis 光谱及对应分子结构 | `qm9s-allspectra`（10,000 个测试分子与独立训练切分） |
| **NIST WebBook / MassBank / SDBS** | 实验测定的气相/液相红外、质谱与光化学参考谱库，常用于真实实验室条件下的谱图检索与结构解析 | 可按相同谱段切分与 `log10(x + 1)` 归一化方式接入 |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **三谱联合分子结构识别**（同时输入 IR、Raman、UV-Vis，输出规范 SMILES 分子结构） |
| 核心评测效果 | **QM9S Acc@1 = 49.75%**（v0.1.0 发布 checkpoint `glm-5.3-flash/spectra/qm9s`，见 [v0.1.0](/release/0.1.0/)） |
| 辅助多模态推理 | 同时支持单谱解析与谱峰辅助推理，模型可先分析关键官能团特征峰再给出分子结构 |
| 输入接口特点 | `nodes.npy` `[347, 50]`（`log10(x + 1)` 片段）+ `discrete` 三类谱型索引（IR/Raman/UV）+ `atom_numbering` |

- 技术参数与配置细节：[QM9S 任务规格卡](/docs/tasks/spectra-qm9s/)
- 公开推理示例：[`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py)（支持 `--discrete` 与 `--sample-dir`）
- 公开训练样例：[HF `samples/spectra/qm9s/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/spectra/qm9s)
