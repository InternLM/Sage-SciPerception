---
title: 串联质谱（MS/MS）
linkTitle: 质谱
description: 串联质谱（MS/MS）、冻结 DreaMS 峰表征与 MassSpecGym 同分异构体检索实测效果。
weight: 40
url: /zh/modalities/ms/
---

## 模态介绍

串联质谱（MS/MS）通过裂解电离分子得到质荷比（`m/z`）碎片峰图，是非靶向代谢组学与天然产物小分子鉴定的核心结构指纹。

对于 `msms/msms-massspecgym`，Sage-SciPerception 使用冻结自监督 **DreaMS SSL** 提取变长峰 token（`[<=65, 1024]`），搭配校准 8 选 1 CSI:FingerID 风格读出头（`encoders/msms/msms-massspecgym/`），经投影模块（`hf-3198`）注入 `GLM-5.3-Flash-BF16`。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **MassSpecGym** | 官方 MCES 结构隔离真实串联质谱基准，候选 SMILES 经 RDKit 2D 规范化消除格式泄漏 | `msms-massspecgym`（`massspecgym-v1`，2,819 冻结 MCES 隔离测试分子） |

## Sage-SciPerception 支持的效果

| 方法 | Acc@1（%）↑ | 宏平均 F1（%）↑ | 权重与示例 |
| --- | ---: | ---: | --- |
| `GLM-5.3-Flash-BF16` 峰列表文本基线 | 12.06 | 15.22 | — |
| 冻结 DreaMS SSL + 读出（Gate 1） | 35.93 | 35.93 | [HF 读出头](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/msms/msms-massspecgym) |
| **DreaMS Projector（`hf-3198`）→ GLM-5.3-Flash** | **36.08** | **36.09** | [HF 权重](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/msms/msms-massspecgym) · [推理示例](https://github.com/InternLM/Sage-SciPerception/tree/main/examples/msms_massspecgym) |
