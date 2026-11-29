---
title: 晶系分类（SimXRD OL）
linkTitle: xrd/simxrd
description: SimXRD OL · 晶系分类
weight: 80
---

任务专用投影模块将本任务的科学表示映射到语言模型的嵌入空间。

| 字段 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/xrd/simxrd` |
| 科学编码器 | 早期 XRD 卷积网络 |
| 科学输入 | 110 个 512 维卷积状态，来自归一化的 3,501 点平方根输入流程。 |
| 指标 | 准确率（%） |
| 得分 | **63.60** |
| 训练步数 | 500 |
| 权重 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) · [配置](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/xrd/simxrd/config.json) |



> [!NOTE]
> 该 checkpoint 的 `config.json` 声明了架构、输出维度、科学输入、提示词、底座版本与训练步数。
