---
title: 蛋白质结构排序（ATOM3D PSR）
linkTitle: protein-struct/psr
description: ATOM3D PSR · 蛋白质结构排序
weight: 90
---

任务专用投影模块将本任务的科学表示映射到语言模型的嵌入空间。

| 字段 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/protein-struct/psr` |
| 科学编码器 | ProteinMPNN v48-020 |
| 科学输入 | 每个残基或分箱一个 384 维状态：拼接三个编码器层，再取至多 256 个连续均值分箱。 |
| 指标 | Spearman（%） |
| 得分 | **35.36** |
| 训练步数 | 200 |
| 权重 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) · [配置](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/protein-struct/psr/config.json) |

该成绩为平均 Spearman 相关系数。

> [!NOTE]
> 该 checkpoint 的 `config.json` 声明了架构、输出维度、科学输入、提示词、底座版本与训练步数。
