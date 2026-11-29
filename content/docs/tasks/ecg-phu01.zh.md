---
title: 心电分类（SciTS PHU01）
linkTitle: ecg/phu01
description: SciTS PHU01 · 心电分类
weight: 40
---

任务专用投影模块将本任务的科学表示映射到语言模型的嵌入空间。

| 字段 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/ecg/phu01` |
| 科学编码器 | 心电编码器与缓存流程；组件索引未给出编码器版本 |
| 科学输入 | 768 维缓存位置特征。 |
| 指标 | 宏平均 F1（%） |
| 得分 | **71.53** |
| 训练步数 | 1068 |
| 权重 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) · [配置](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/ecg/phu01/config.json) |

本任务的特征提取脚本未随本次发布提供。

> [!NOTE]
> 该 checkpoint 的 `config.json` 声明了架构、输出维度、科学输入、提示词、底座版本与训练步数。
