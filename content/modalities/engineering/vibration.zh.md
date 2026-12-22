---
title: 工业振动
linkTitle: 工业振动
description: 联合纯原始 SciTS 权重支持的旋转机械轴承振动故障诊断模态介绍及实测效果。
weight: 20
url: /zh/modalities/vibration/
---

## 模态介绍

旋转机械的高频加速度计振动信号能够在设备发生严重失效前捕捉轴承磨损、剥落与结构缺陷。故障损伤直径（0、7、14、21 密耳）与位置（无、内圈、外圈、滚动体）会以周期性冲击脉冲形式体现在 12 kHz 原始振动波形中。

Sage-SciPerception 通过联合训练的纯原始 **TimeSeriesEncoder** 与统一投影模块 `glm-5.3-flash/timeseries/scits`，直接读取原始振动波形并联合输出故障直径与位置诊断。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **CWRU Bearing** | 凯斯西储大学 12 kHz 驱动端轴承故障振动数据集，覆盖故障直径与位置双维标注 | `timeseries/scits` 评测（400 条测试样本，中英双语） |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **轴承故障直径与故障位置联合诊断**（`CWRU`） |
| 核心评测效果（`hf-6130`） | **故障直径**：EN & ZH 准确率 **98.75%**（F1 / UAR **98.96%**） · **故障位置**：EN & ZH 准确率 **100.00%**（F1 / UAR **100.00%**） |
| 共享权重 | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) |

- 评测入口：[`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- 公开原始训练样例：[HF `samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
