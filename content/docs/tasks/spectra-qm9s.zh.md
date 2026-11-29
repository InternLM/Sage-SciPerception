---
title: 分子结构识别（QM9S）
linkTitle: spectra/qm9s
description: QM9S · 分子结构识别
weight: 30
---

![分子结构识别（QM9S）](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/spectra-zh.gif)

任务专用投影模块将本任务的科学表示映射到语言模型的嵌入空间。

| 字段 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/spectra/qm9s` |
| 科学编码器 | DiffSpectra 风格的 `log10(x + 1)` 变换与片段几何 |
| 科学输入 | 50 维谱图片段、片段位置，以及区分红外、拉曼与紫外—可见的三类谱型索引。 |
| 指标 | Acc@1（%） |
| 得分 | **49.75** |
| 训练步数 | 8037 |
| 权重 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) · [配置](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/spectra/qm9s/config.json) |



> [!NOTE]
> 该 checkpoint 的 `config.json` 声明了架构、输出维度、科学输入、提示词、底座版本与训练步数。
