---
title: RNA 家族分类（BEACON ncRNA）
linkTitle: rna/ncrna
description: BEACON ncRNA · RNA 家族分类
weight: 70
---

![RNA 家族分类（BEACON ncRNA）](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/rna-iterations-zh.gif)

任务专用投影模块将本任务的科学表示映射到语言模型的嵌入空间。

| 字段 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/rna/ncrna` |
| 科学编码器 | RNA-FM，外加任务适配的 RiNALMo 集成读出 |
| 科学输入 | 每个核苷酸一个 640 维 RNA-FM 状态，以及 13 维侧输入。 |
| 指标 | 准确率（%） |
| 得分 | **97.35** |
| 训练步数 | 200 |
| 权重 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) · [配置](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/rna/ncrna/config.json) |

本任务的适配科学权重未随本次发布提供。

> [!NOTE]
> 该 checkpoint 的 `config.json` 声明了架构、输出维度、科学输入、提示词、底座版本与训练步数。
