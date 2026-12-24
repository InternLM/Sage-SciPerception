---
title: 整体框架
description: 任务专用投影模块如何把科学表示接入语言模型。
weight: 40
icon: fa-solid fa-diagram-project
---

![科学输入经科学表征与可训练投影模块，接入语言模型。](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/framework-zh.gif)

书生·元征将科学编码器状态、谱图片段与科学读出映射到语言模型的输入嵌入，使其能够生成自然语言分析和结构化科学答案。

任务专用投影模块把科学表示映射到语言模型的嵌入空间。在语言映射训练中，科学模型与语言模型保持冻结，只训练投影模块。部分任务使用事先适配过的科学模型，或将编码器状态与科学读出结合。

## 一个 checkpoint 包含什么 {#checkpoint}

每个已发布 checkpoint 包含 `projector.safetensors` 和一个 `config.json`。该配置声明架构、输出维度、科学输入、提示词、底座版本与训练步数，其顶层字段包括 `format_version`、`component_type`、`task`、`weights`、`projector`、`output_dim`、`base_model`、`prompt`、`scientific_inputs` 与 `training_step`。

准备数据前首先要读的是 `scientific_inputs`：它给出编码器、预处理、表示形式、科学读出（如有），以及每个对象的侧特征。全部 {{% stat "checkpoints" %}} 组已发布任务（覆盖 {{% stat "modalities" %}} 类模态）见[任务](/docs/tasks/)。

## 各部分在哪里运行 {#pieces}

| 部分 | 运行位置 | 本仓库是否提供 |
|---|---|---|
| 科学特征提取 | 你自己的环境，通常为 CPU | 否，NEU06 示例除外 |
| 投影模块 | 推理客户端 | 是，以已发布 checkpoint 形式 |
| 语言模型 | GPU 上的 vLLM 服务 | 否，从上游快照下载 |
| 评分 | CPU | 是，即 EvalKit |

科学特征提取与任务适配科学模型是独立依赖，部分配套科学权重尚未在此发布。
