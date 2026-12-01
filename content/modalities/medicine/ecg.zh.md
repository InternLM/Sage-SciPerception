---
title: 心电图（ECG）
linkTitle: 心电图
description: 12 导联心电生理时间序列模态介绍、常见公开数据集与 SciTS PHU01 诊断分类实测效果。
weight: 70
url: /zh/modalities/ecg/
---

## 模态介绍

标准 12 导联心电图（ECG）同步记录心脏在不同空间投影方向上的电激动过程（P 波、QRS 波群、ST 段与 T 波）。心律失常、心肌肥厚、传导阻滞与缺血等临床诊断不仅依赖单导联波形形态，更依赖多导联之间的时空协同与节律变化。

Sage-SciPerception 对原始 500 Hz 12 导联记录降采样至 250 Hz（取中央 9 秒并做 0.67–40 Hz 带通与整条标准化），利用冻结 **ST-MEM** 时空掩码编码器按导联提取 360 个 768 维片段状态，再由投影模块映射至语言模型完成多标签心电诊断分类。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **PTB-XL（1.0.3）** | PhysioNet 收录的 21,837 条临床 12 导联 ECG 记录，附带五大超类（CD、HYP、MI、NORM、STTC）诊断标注 | 提供 `scits-phu01` 的原始 12 导联心电波形 |
| **SciTS PHU01** | 面向时间序列大模型的多标签心电诊断统一基准切分 | `scits-phu01`（2,090 条冻结多标签测试记录） |
| **MIMIC-IV-ECG / Chapman-Shaoxing** | 大规模医院临床心电时间序列数据库 | 同属 12 导联 ECG 表征体系 |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **五大超类多标签心电诊断分类**（`CD` 传导障碍、`HYP` 心室肥厚、`MI` 心肌梗死、`NORM` 正常、`STTC` ST-T 改变） |
| 核心评测效果 | **SciTS PHU01 宏平均 F1 = 71.53%**（v0.1.0 发布值 `glm-5.3-flash/ecg/phu01`） |
| 输入接口特点 | 360 个按导联排列的 768 维 ST-MEM 片段状态 `[360, 768]` |

- 技术参数与配置细节：[SciTS PHU01 任务规格卡](/docs/tasks/ecg-phu01/)
- 公开推理示例：[`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py)
- 公开训练样例：[HF `samples/ecg/phu01/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/ecg/phu01)
