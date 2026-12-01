---
title: 九种模态共用一套投影模块训练流程
description: TrainKit 如何衔接特征导出、XTuner 打包和可直接用于推理的检查点。
date: 2026-11-29
authors: [internlm]
images:
  - https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/framework-zh.gif
linkTitle: 九模态统一训练流程
icon: fa-solid fa-layer-group
---


九种已发布投影模块共用 `atom` 架构，各任务具有自己的特征宽度和可选组件。首个公开的 TrainKit 配方用于训练 NEU06 睡眠分期投影模块。通用配方将同一训练接口扩展到九种模态，同时保留严格的 NEU06 配方。

## 通过统一格式传递冻结特征

`sage-training-data-v1` 清单指向各划分的 JSONL 文件和特征缓存。每条训练样本用 `array_index` 指定对象。缓存保存冻结的特征行及其偏移量，并可为有需要的组件提供离散特征列或侧输入。[公开训练样本](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training)展示了这些文件的组织方式。

组件配置决定投影模块与提示词布局，包括多对象载荷和带编号的载荷。TrainKit 构建监督掩码，整理科学输入，使投影后的载荷能够插入打包后的词元序列。XTuner 在冻结的语言模型上运行 FSDP、优化器和损失计算。

## 启动训练前检查实际打包结果

`scip-train preflight` 使用训练配方中的 XTuner 数据集、采样器和批整理器检查数据与载荷对齐情况，并报告打包数、丢弃包数和训练步数。序列并行约束打包长度，数据并行约束全局批大小。`round_up=False` 时，不足一个全局批的尾包会被丢弃。公开 NEU06 样例包含两行，打包块大小设为一时会生成两个包，正好组成一个全局批。

## 导出与推理兼容的组件

`recipes/projector_sft.py` 支持已发布的九种变体。`recipes/neu06_projector.py` 则执行严格的 NEU06 检查。保存训练步骤时会导出 `projector.safetensors` 和 `config.json`，其中配置记录组件接口和训练来源。公开加载器和 vLLM 提示词适配器沿用同一格式，EvalKit 为生成的预测评分。[训练教程](/book/05-training-new-modality/)展示了如何对公开样本运行预检。
