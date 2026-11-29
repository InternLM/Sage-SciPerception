---
title: 蛋白质界面位点（MPBind）
linkTitle: protein-seq/mpbind
description: MPBind · PPI 界面位点
weight: 20
---

![蛋白质界面位点（MPBind）](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/protein-zh.gif)

任务专用投影模块将本任务的科学表示映射到语言模型的嵌入空间。

| 字段 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/protein-seq/mpbind` |
| 科学编码器 | ESM-2 状态，外加任务适配的 ESMC 读出 |
| 科学输入 | 每个残基一个 1,280 维状态、2 维侧特征，以及残基计数。 |
| 指标 | 逐蛋白 F1（%） |
| 得分 | **61.12** |
| 训练步数 | 100 |
| 权重 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) · [配置](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/protein-seq/mpbind/config.json) |

该成绩使用 assembly-1 重建评测集及逐蛋白平均 F1。本任务的适配科学权重未随本次发布提供。

> [!NOTE]
> 该 checkpoint 的 `config.json` 声明了架构、输出维度、科学输入、提示词、底座版本与训练步数。
