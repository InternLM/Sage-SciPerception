---
title: 雷达信号与高能物理喷注
linkTitle: 雷达信号
description: 联合纯原始 SciTS 权重支持的雷达回波分段与调制波形分类模态介绍及实测效果。
weight: 10
url: /zh/modalities/radar/
---

## 模态介绍

雷达接收机采集高频电磁回波与调制波形，广泛应用于遥感探测、目标识别与通感一体化系统。直接从原始时域波形分辨回波分段与雷达调制类型，可省去手工设计的时频特征抽取管线。

Sage-SciPerception 通过联合训练的纯原始 **TimeSeriesEncoder** 与统一投影模块 `glm-5.3-flash/timeseries/scits`，直接读取雷达原始波形并完成分类任务。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **RadSeg** | 雷达回波分段分类基准 | `timeseries/scits` 评测（963 条测试样本，中英双语） |
| **RadarCom** | 雷达信号与调制类型分类基准 | `timeseries/scits` 评测（1,280 条测试样本，中英双语） |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **雷达回波分段分类**（`RadSeg`）与 **雷达调制信号分类**（`RadarCom`） |
| 核心评测效果（`hf-6130`） | **RadSeg**：EN **95.12%**（F1 88.62%、UAR 95.12%）/ ZH **95.12%** · **RadarCom**：EN **59.84%**（F1 62.66%）/ ZH **58.20%** |
| 共享权重 | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) |

- 评测入口：[`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- 公开原始训练样例：[HF `samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
## v0.4.0 扩展：高能物理粒子喷注点云（`hep-jetclass`）

`v0.4.0` 在本模态分组中新增**大型强子对撞机（LHC）粒子喷注分类**（**CERN JetClass-II**，`jetclass2-10class-v1`）。使用冻结 **ParT**（`ParT_full.pt`）提取变长 128 维粒子点云表征（`[<=128, 128]`）并结合 10 类校准读出（`side.npy`），取得 **Macro-F1 = 66.97%**、**准确率 = 66.92%**。

- 技术参数与配置细节：[CERN JetClass-II 任务规格卡](/docs/tasks/hep-jetclass/)
- 公开训练样例：[HF `samples/hep/hep-jetclass/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/hep/hep-jetclass)
