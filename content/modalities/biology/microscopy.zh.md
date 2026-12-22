---
title: 荧光显微成像
linkTitle: 显微成像
description: 多通道荧光细胞显微成像、冻结 OpenPhenom 表征与 BBBC021 作用机制（MoA）分类实测效果。
weight: 85
url: /zh/modalities/microscopy/
---

## 模态介绍

多通道荧光显微成像（Cell Painting）通过染色通道（DNA/DAPI、F-actin、B-tubulin）直接刻画细胞及亚细胞形态，从而依据细胞表型识别化合物的作用机制（Mechanism of Action, MoA）。

对于 `microscopy/micro-bbbc021`，Sage-SciPerception 使用冻结 **OpenPhenom**（`vit_small_patch16_256`）为每个视野提取 52 个多尺度 384 维 token（1 个全局视图 + 4×4 原分辨率分块 × 3 通道），配合 12 类校准 MoA 侧通道，通过投影模块（`hf-776`）注入 `GLM-5.3-Flash-BF16`。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **Broad BBBC021 v1** | MCF-7 细胞 3 通道 16-bit 荧光显微图像，涵盖 12 类化合物作用机制（MoA） | `micro-bbbc021`（`bbbc021-moa-v1`，392 冻结视野，12 未见化合物 × 19 未见孔板双隔离） |

## Sage-SciPerception 支持的效果

| 方法 | 12 类宏平均 F1（%）↑ | 准确率（%）↑ | 权重与示例 |
| --- | ---: | ---: | --- |
| `GLM-5.3-Flash-BF16` 荧光描述符文本基线 | 4.57 | 10.20 | — |
| **OpenPhenom Projector（`hf-776`）→ GLM-5.3-Flash** | **65.33** | **68.62** | [HF 权重](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021) · [推理示例](https://github.com/InternLM/Sage-SciPerception/tree/main/examples/micro_bbbc021) |
