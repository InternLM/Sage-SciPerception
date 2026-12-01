---
title: protein-struct/psr（ATOM3D PSR）
linkTitle: protein-struct/psr
description: glm-5.3-flash/protein-struct/psr checkpoint 接口规格与评测参数。
weight: 90
---

本页列出 `glm-5.3-flash/protein-struct/psr` 的技术接口与评测参数；模态背景与常见数据请查看[蛋白质模态](/modalities/biology/protein/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/protein-struct/psr` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 投影结构 | `atom`（`feature_dim=384`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=512`、`task_head_outputs=1`、`output_dim=4096`） |
| 输入通道 | `[≤256, 384]` ProteinMPNN `v48-020` 三层拼接均值分箱状态；`atom_numbering=false` |
| EvalKit 数据集 | [`atom3d-psr`](/docs/guides/evaluation/#datasets)（`atom3d-psr-year-backbone-text-gdt-ts-v2`） |
| 发布得分 | 平均 Spearman **35.36%**（step 200） |
| 权重与配置 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/protein-struct/psr/config.json) |
