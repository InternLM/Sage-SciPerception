---
title: protein-seq/mpbind（MPBind）
linkTitle: protein-seq/mpbind
description: glm-5.3-flash/protein-seq/mpbind checkpoint 接口规格与评测参数。
weight: 20
---

本页列出 `glm-5.3-flash/protein-seq/mpbind` 的技术接口与评测参数；模态背景、常见数据与演示请查看[蛋白质模态](/modalities/biology/protein/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/protein-seq/mpbind` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 投影结构 | `atom`（`feature_dim=1280`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=512`、`side_dim=2`、`side_hidden_dim=128`、`readout_classes=1`、`task_head_outputs=1`、`output_dim=4096`） |
| 输入通道 | 逐残基 1,280 维 ESM-2 状态 + 逐残基 2 维 `side`；`atom_numbering=true`（支持 `payload_labels`） |
| EvalKit 数据集 | [`mpbind-ba1`](/docs/guides/evaluation/#datasets)（`mpbind-ppi-reconstructed-ba1-sequence-sites-v1`） |
| 发布得分 | 逐蛋白平均 F1 **61.12%**（step 100） |
| 权重与配置 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/protein-seq/mpbind/config.json) |
