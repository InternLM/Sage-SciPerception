---
title: 3D 分子
linkTitle: 3D 分子
description: 三维分子构象、冻结 Uni-Mol 表征与 QM9 HOMO-LUMO 能隙实测效果。
weight: 20
url: /zh/modalities/molecule/
---

## 模态介绍

三维分子构象精确记录原子空间坐标、键长键角与立体电子环境，是决定 HOMO-LUMO 能隙等量子化学性质的物理基础。

对于 `mol3d/mol3d-qm9`，Sage-SciPerception 使用冻结 **Uni-Mol**（`dptech/Uni-Mol-Models`，`[<=29, 512]` 标准化 float16 全氢原子 token）结合 5 折校准 Residual MLP 读出侧通道（`encoders/mol3d/mol3d-qm9/`，32 维），通过 `atom` 投影模块（`hf-1998`）注入 `GLM-5.3-Flash-BF16`。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **QM9（`qm9_v3`）** | 130,831 个小有机分子（≤9 重原子 / ≤29 总原子）的 DFT B3LYP/6-31G(2df,p) 三维构象与电子性质 | `mol3d-qm9`（`qm9-3d-gap-v1`，10,000 冻结测试分子，InChIKey/SMILES 零重叠） |

## Sage-SciPerception 支持的效果

| 方法 | MAD/MAE ↑ | MAE (eV) ↓ | R² ↑ | 权重与示例 |
| --- | ---: | ---: | ---: | --- |
| `GLM-5.3-Flash-BF16` SMILES 文本基线 | 0.92 | 1.1643 | -0.2402 | — |
| 冻结 Uni-Mol + 5-fold 读出（Gate 1） | 6.27 | 0.1703 | 0.9662 | [HF 5-fold 读出头](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/mol3d/mol3d-qm9) |
| **Uni-Mol Projector（`hf-1998`）→ GLM-5.3-Flash** | **8.58** | **0.1245** | **0.9803** | [HF 权重](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9) · [推理示例](https://github.com/InternLM/Sage-SciPerception/tree/main/examples/mol3d_qm9) |
