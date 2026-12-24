---
title: 工业振动与流体 PDE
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
## v0.4.0 扩展：二维时空流体动力学 PDE 场（`pde-well`）

`v0.4.0` 在本模态分组中新增**二维时空流体辐射冷却 PDE 场分类**（**The Well `turbulent_radiative_layer_2D`**，`the-well-trl2d-tcool-v1`）。使用冻结 **Poseidon-B** 时空场表征（`[65, 768]`）与 9 类校准读出（`side.npy`），取得 **Macro-F1 = 74.11%**、**`log10` MAE = 0.0672**。

- 技术参数与配置细节：[The Well 2D PDE 任务规格卡](/docs/tasks/pde-well/)
- 公开训练样例：[HF `samples/pde/pde-well/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/pde/pde-well)
