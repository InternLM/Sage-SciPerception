---
title: 气象与卫星遥感观测
linkTitle: 气象时序
description: 联合纯原始 SciTS 权重支持的温度、降水与气象站时间序列模态介绍及实测效果。
weight: 30
url: /zh/modalities/weather/
---

## 模态介绍

气象观测站持续记录气温、降水、风速与气压等大气物理量的时间演化。直接基于原始气象时间序列完成趋势问答、极端降水识别与异常气象状态检测，是将科学感知接入环境与气候分析工作流的关键入口。

Sage-SciPerception 通过联合训练的纯原始 **TimeSeriesEncoder** 与统一投影模块 `glm-5.3-flash/timeseries/scits`，直接读取气象观测序列并完成双语问答与异常检测。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **MT-bench Temperature** | 气象站温度时间序列理解与问答基准 | `timeseries/scits` 评测（413 条测试样本，中英双语） |
| **TIMECAP Rainfall** | 降水时间序列异常检测基准 | `timeseries/scits` 评测（1,131 条测试样本，中英双语） |
| **TS-MQA Weather** | 多变量气象观测异常检测基准 | `timeseries/scits` 评测（1,256 条测试样本，中英双语） |
| **WeatherBench2 ERA5（`5.625°`）** | 全球三维大气网格（`32 × 64`，34 通道地表与等压面变量），+72 小时欧美大西洋环流分型预报 | `weather-era5`（`weatherbench2-synoptic-v1`，1,448 个 2019–2020 跨年测试网格） |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **温度问答**（`MT_bench Temp`）、**降水异常检测**（`TIMECAP`）与 **气象异常检测**（`TS_MQA Weather`） |
| 核心评测效果（`hf-6130`） | **MT-bench Temp**：EN **78.69%** / ZH **67.80%** · **TIMECAP**：EN **72.33%** / ZH **71.62%** · **TS-MQA Weather**：EN **80.73%**（F1 80.17%）/ ZH **81.13%**（F1 80.72%） |
| 共享权重 | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) |
| 三维大气网格（`weather-era5`，`hf-812`） | 冻结 **ClimaX-5.625°** + 校准读出 → GLM-5.3-Flash：**71.11% Macro-F1 / 73.76% 准确率**（超越 `41.97%` 文本基线、`55.59%` +72h 持续性基线与 `67.75%` 独立 ClimaX 读出，4 类环流全部正增益） · [`glm-5.3-flash/weather/weather-era5`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/weather/weather-era5) |

- 评测入口：[`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- 公开原始训练样例：[HF `samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
## v0.4.0 扩展：多光谱卫星对地观测（`eo-eurosat`）

`v0.4.0` 在本模态分组中新增**13 波段哨兵二号多光谱卫星遥感分类**（**EuroSAT**，`eurosat-ms-spatial-v1`）。使用冻结 **Clay v1.5** 对地观测基座表征（`[65, 1024]`）与 10 类地物校准读出（`side.npy`），取得 **Macro-F1 = 94.69%**、**准确率 = 96.41%**。

- 技术参数与配置细节：[EuroSAT 多光谱遥感任务规格卡](/docs/tasks/eo-eurosat/)
- 公开训练样例：[HF `samples/eo/eo-eurosat/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/eo/eo-eurosat)
