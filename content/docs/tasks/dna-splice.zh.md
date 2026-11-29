---
title: 剪接位点分类（GUE splice）
linkTitle: dna/splice
description: GUE splice · 剪接位点分类
weight: 50
---

任务专用投影模块将本任务的科学表示映射到语言模型的嵌入空间。

| 字段 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/dna/splice` |
| 科学编码器 | 任务适配的 DNABERT-2 |
| 科学输入 | 一个 3 维概率读出。 |
| 指标 | MCC（%） |
| 得分 | **87.87** |
| 训练步数 | 50 |
| 权重 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) · [配置](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/dna/splice/config.json) |

本任务的适配科学权重未随本次发布提供。

> [!NOTE]
> 该 checkpoint 的 `config.json` 声明了架构、输出维度、科学输入、提示词、底座版本与训练步数。
