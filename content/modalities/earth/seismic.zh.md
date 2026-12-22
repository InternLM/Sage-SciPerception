---
title: 地震波
linkTitle: 地震波
description: 联合纯原始 SciTS 权重支持的三分量地震波形事件检测模态介绍及实测效果。
weight: 20
url: /zh/modalities/seismic/
---

## 模态介绍

地震台站持续记录东西、南北与垂直三个分量的地表震动信号。从复杂背景噪声中准确识别地震事件并定位 P 波/S 波到达时刻，需要模型同时捕捉多通道波形的瞬态振幅与频率演化特征。

Sage-SciPerception 通过联合训练的纯原始 **TimeSeriesEncoder** 与统一投影模块 `glm-5.3-flash/timeseries/scits`，直接读取三分量地震波形并输出事件判断与定位结果。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **STEAD** | 斯坦福全球地震波形数据集，包含三分量地震事件与噪声记录及震相到时标注 | `timeseries/scits` 评测（2,048 条测试样本，中英双语） |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **地震事件检测与到时定位**（`STEAD`） |
| 核心评测效果（`hf-6130`） | **STEAD**：EN 准确率 **99.90%**（F1 99.90%、MRE 0.81、MedRE 0.16）/ ZH 准确率 **99.85%**（F1 99.85%、MedRE 0.17） |
| 共享权重 | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) |

- 评测入口：[`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- 公开原始训练样例：[HF `samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
