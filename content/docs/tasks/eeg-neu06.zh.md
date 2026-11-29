---
title: 睡眠分期（SciTS NEU06）
linkTitle: eeg/neu06
description: SciTS NEU06 · 睡眠分期
weight: 60
---

任务专用投影模块将本任务的科学表示映射到语言模型的嵌入空间。

| 字段 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/eeg/neu06` |
| 科学编码器 | REVE-base，配置中声明了位置与尾窗处理 |
| 科学输入 | 512 维片段状态，以及配套的电极与时间位置。 |
| 指标 | 宏平均 F1（%） |
| 得分 | **72.01** |
| 训练步数 | 4688 |
| 权重 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) · [配置](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/eeg/neu06/config.json) |

这是首个提供端到端指南的任务：见[评测](/docs/guides/evaluation/)与 [NEU06 示例](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/README.md)，后者还覆盖从原始脑电提取特征；EvalKit 现已注册全部九个已发布任务。它也是首个 [TrainKit](/docs/guides/training/) 配方；TrainKit 现已支持训练全部已发布的投影模块模态。

> [!NOTE]
> 该 checkpoint 的 `config.json` 声明了架构、输出维度、科学输入、提示词、底座版本与训练步数。
