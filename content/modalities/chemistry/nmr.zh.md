---
title: 核磁共振（NMR）
linkTitle: 核磁共振
description: 1H 与 13C 核磁共振谱图、冻结一维谱图编码器与从头分子结构解析实测效果。
weight: 30
url: /zh/modalities/nmr/
---

## 模态介绍

核磁共振（NMR）波谱通过化学位移与裂分模式探测分子中 `1H` 和 `13C` 原子核的局域化学环境，是有机化学结构解析的金标准实验手段。

对于 `nmr/nmr-elucidation`，Sage-SciPerception 使用冻结 1D ResNet-Transformer NMR 编码器（`encoders/nmr/nmr-elucidation/`，`[64, 256]` 谱图 token + `1H`/`13C` 离散谱型通道 + 64 维校准官能团侧通道），经投影模块（`hf-1914`）接入 `GLM-5.3-Flash-BF16`。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **Alberts Multimodal NMR（`fedeotto/nmiracle-datasets`）** | 配对连续 1H-NMR（0–10 ppm）与 13C-NMR（0–220 ppm）有机分子谱图（源自 Zenodo `14770232`） | `nmr-elucidation`（`alberts-nmr-v1`，2,000 冻结测试分子，SMILES/InChIKey 零重叠） |

## Sage-SciPerception 支持的效果

| 方法 | Acc@1（%）↑ | Morgan Tanimoto ↑ | MCES ↓ | 权重与示例 |
| --- | ---: | ---: | ---: | --- |
| `GLM-5.3-Flash-BF16` 峰表文本基线 | 0.10 | 0.0489 | 10.85 | — |
| **NMR Projector（`hf-1914`）→ GLM-5.3-Flash** | **56.75** | **0.7372** | **2.25** | [HF 权重与编码器](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/nmr/nmr-elucidation) · [推理示例](https://github.com/InternLM/Sage-SciPerception/tree/main/examples/nmr_elucidation) |
