---
title: 显微成像、活细胞视频与病理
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
## v0.4.0 扩展：活细胞显微延时视频（`video-livecell`）与全切片病理（`wsi-pathology`）

`v0.4.0` 在本模态分组中新增**活细胞延时显微视频**与**全切片组织病理**：

- **活细胞显微延时视频（`video-livecell`，`livecell-timelapse-v1`）**：冻结 **V-JEPA 2** 双尺度时空 tubelet 表征（`[40, 1024]`）+ 8 细胞系校准读出（`side.npy`），取得 **Macro-F1 = 100.00%**、**准确率 = 100.00%**。见 [LIVECell 延时视频任务规格卡](/docs/tasks/video-livecell/) 与 [HF `samples/video/video-livecell/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/video/video-livecell)。
- **全切片病理癌转移识别（`wsi-pathology`，`pcam-camelyon16-v1`）**：冻结 **Phikon ViT-B/16** 病理切片表征（`[22, 768]`）+ 2 类转移校准读出（`side.npy`），取得 **Macro-F1 = 90.77%**、**准确率 = 90.82%**。见 [PatchCamelyon WSI 任务规格卡](/docs/tasks/wsi-pathology/) 与 [HF `samples/wsi/wsi-pathology/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/wsi/wsi-pathology)。
