---
title: 脑电图（EEG）
linkTitle: 脑电图
description: 头皮脑电时间序列模态介绍、常见公开数据集，以及 SciTS NEU06 睡眠分期全链路实测效果。
weight: 80
url: /zh/modalities/eeg/
---

## 模态介绍

脑电图（EEG）通过头皮电极非侵入式记录大脑皮层神经元群的同步电位振荡，不同睡眠阶段与认知状态对应截然不同的频带节律（如慢波 δ、θ、纺锤波 σ、α 节律等），且具有跨电极空间分布与强受试者个体差异。

Sage-SciPerception 对 30 秒 Fpz-Cz 单通道脑电执行 0.3–40 Hz 四阶 Butterworth 零相带通滤波并重采样至 200 Hz，利用冻结基础模型 **REVE-Base**（结合电极与时间窗位置编码）提取 34 个 512 维时间窗状态，同时在训练阶段联合睡眠分期主任务与 δ/α 频段功率占比辅助任务，让语言模型学会阅读脑电节律并完成五阶段睡眠分期。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **PhysioNet Sleep-EDF Expanded（1.0.0）** | 包含 `sleep-cassette` 153 段整夜多导睡眠图（PSG）与人工睡眠分期标注 | 提供训练与验证切片，按受试者严格排除测试集 8 人 |
| **SciTS NEU06** | 面向五阶段睡眠分期（Wake、N1、N2、N3、REM）的标准冻结评测基准 | `scits-neu06`（1,024 条 30 秒脑电片段） |
| **TUAB / TUEG / CHB-MIT** | 临床异常检测与癫痫发作预测常用头皮 EEG 数据集 | 同属 REVE 多通道/位置感知体系 |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **五阶段睡眠分期**（`Wake`、`N1`、`N2`、`N3`、`REM`） |
| 核心评测效果 | **SciTS NEU06 宏平均 F1 = 72.01% / 准确率 = 76.46%**（v0.1.0）；公开端到端脚本重跑实测 **71.82%** |
| 端到端完整复现 | 提供从原始信号提取特征、vLLM 生成、EvalKit 评分到 TrainKit 预检与训练的全流程开源代码 |

- 技术参数与配置细节：[SciTS NEU06 任务规格卡](/docs/tasks/eeg-neu06/)
- 完整端到端示例：[NEU06 示例指南](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/README.md) · [教程：端到端评测](/book/04-end-to-end-eval/)
- 公开推理与训练入口：[`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py) · [HF `samples/eeg/neu06/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/eeg/neu06)
