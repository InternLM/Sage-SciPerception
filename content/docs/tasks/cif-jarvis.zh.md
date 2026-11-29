---
title: 晶体形成能（JARVIS-DFT）
linkTitle: cif/jarvis
description: JARVIS-DFT · 形成能预测
weight: 10
---

![晶体形成能（JARVIS-DFT）](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/crystal-zh.gif)

任务专用投影模块将本任务的科学表示映射到语言模型的嵌入空间。

| 字段 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/cif/jarvis` |
| 科学编码器 | CHGNet 0.3.0 |
| 科学输入 | 每个原子一个 64 维状态，外加逐原子位置索引。仓库示例读取形状为 `[num_atoms, 64]` 的张量，保持原子顺序。 |
| 指标 | MAD/MAE，越高越好 |
| 得分 | **15.03** |
| 训练步数 | 2822 |
| 权重 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) · [配置](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/cif/jarvis/config.json) |

[快速开始](/zh/docs/start/)中的检查以及 [vLLM 晶体示例](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_cif.py)都使用这个任务。其投影模块有 4,314,304 个参数，输出维度为 4096。

> [!NOTE]
> 该 checkpoint 的 `config.json` 声明了架构、输出维度、科学输入、提示词、底座版本与训练步数。
