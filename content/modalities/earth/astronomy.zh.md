---
title: 天文信号
linkTitle: 天文信号
description: 联合纯原始 SciTS 权重支持的引力波应变波形与恒星光变曲线模态介绍及实测效果。
weight: 10
url: /zh/modalities/astronomy/
---

## 模态介绍

天文时间序列观测记录宇宙中的瞬变物理事件与恒星周期性光度变化——既包括致密双星并合在干涉仪中留下的亚秒级引力波应变信号，也包括多类变星的长期光变曲线。

Sage-SciPerception 通过端到端联合训练的纯原始 **TimeSeriesEncoder**（`trainkit.ts_encoder`，输出 1,024 维状态）与统一投影模块 `glm-5.3-flash/timeseries/scits`，直接读取原始波形并映射到 GLM-5.3-Flash 语义空间。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **GWOSC GW Event** | LIGO/Virgo 引力波干涉仪应变波形，用于引力波事件检测与到达时间定位 | `timeseries/scits` 评测（1,024 条测试样本，中英双语） |
| **LEAVES** | 覆盖造父变星、盾牌座 δ 型、食双星、长周期变星、非变星、自转变星与天琴座 RR 型等 7 类恒星光变曲线 | `timeseries/scits` 评测（1,024 条测试样本，中英双语） |
| **DESI EDR SV3（`MultimodalUniverse/desi`）** | 7,781 通道河外星系光学通量光谱（3600–9824 Å）及光谱红移 `z` | `astro-desi`（`astroclip-desi-v1`，2,048 冻结测试星系） |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **引力波事件检测**（`GWOSC_GW_Event`）与 **恒星光变曲线 7 分类**（`LEAVES`） |
| 核心评测效果（`hf-6130`） | **GWOSC**：EN 准确率 **95.61%**（F1 95.64%、MedRE 0.25）/ ZH **95.31%** · **LEAVES**：EN 准确率 **93.75%**（F1 91.73%、UAR 90.24%）/ ZH **93.75%** |
| 共享权重 | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits)（含联合训练的纯原始编码器 + Projector） |
| 光学光谱（`astro-desi`，`hf-692`） | 冻结 **SpecFormer** + 校准读出 → GLM-5.3-Flash：**MAD/MAE 19.94**、**MAE 0.01959**、**σ_NMAD 0.000751**、**R² 0.9352**（100% 覆盖，同时超越 `0.66` 文本基线与 `16.77` 独立读出） · [`glm-5.3-flash/astro-spectra/astro-desi`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/astro-spectra/astro-desi) |

- 评测入口：[`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- 公开原始训练样例：[HF `samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
