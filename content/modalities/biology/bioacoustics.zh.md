---
title: 生物声学
linkTitle: 生物声学
description: 联合纯原始 SciTS 权重支持的动物鸣声与野生生物声学分类模态介绍及实测效果。
weight: 50
url: /zh/modalities/bioacoustics/
---

## 模态介绍

生物声学录音记录灵长类、鸟类及多种野生动物的发声特征。被动声学监测（PAM）需要从野外原始音频波形中直接分辨物种叫声、音节节律与时频包络，用于生态多样性监测与动物行为研究。

Sage-SciPerception 通过联合训练的纯原始 **TimeSeriesEncoder** 与统一投影模块 `glm-5.3-flash/timeseries/scits`，直接读取原始声学波形并完成多物种分类。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **MarmAudio** | 狨猴（Marmoset）鸣声类型分类数据集 | `timeseries/scits` 评测（900 条测试样本，中英双语） |
| **iNaturalist Bioacoustics** | 多物种野生动物声音分类数据集 | `timeseries/scits` 评测（2,474 条测试样本，中英双语） |
| **Powdermill** | 野外鸟类鸣声物种识别基准 | `timeseries/scits` 评测（1,602 条测试样本，中英双语） |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **灵长类鸣声、野外鸟类与多物种动物声学分类** |
| 核心评测效果（`hf-6130`） | **MarmAudio**：EN **97.44%**（F1 97.45%）/ ZH **97.78%** · **iNaturalist**：EN **88.92%** / ZH **88.64%** · **Powdermill**：EN **66.79%** / ZH **66.04%** |
| 共享权重 | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) |

- 评测入口：[`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- 公开原始训练样例：[HF `samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
