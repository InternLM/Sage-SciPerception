---
title: Sage-SciPerception 项目介绍
description: 九个任务专用投影模块将科学数据接入冻结的语言模型。
date: 2026-11-06
authors: [internlm]
images:
  - https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/branding/sage-sciprojector-hero-zh.png
linkTitle: 项目介绍与定位
icon: fa-solid fa-bullhorn
---


Sage-SciPerception v0.1.0 发布了九个面向 GLM-5.3-Flash 的任务专用投影模块检查点、对应配置，以及公开的权重加载与晶体推理代码。每个模块接收科学编码器或预处理流程产生的特征，将它们映射到语言模型的输入空间。晶体、谱图、生物序列和生理信号的特征可以通过同一推理接口传入模型。

[《Sage S2.1 Flash 技术报告》](https://huggingface.co/papers/2611.21072)介绍了更广泛的科学感知方法，即使用不同模态的投影模块将科学表征接入共享主干的输入空间。本仓库发布的是分别面向不同任务的组件，各自配套的 GLM-5.3-Flash 修订号记录在配置文件中。

## v0.1.0 发布得分 {#published-results}

| 基准 | 指标 | 发布得分 |
| --- | --- | ---: |
| [JARVIS-DFT](/docs/tasks/cif-jarvis/) | MAD/MAE | 15.03 |
| [MPBind](/docs/tasks/protein-seq-mpbind/) | 逐蛋白 F1（%） | 61.12 |
| [QM9S](/docs/tasks/spectra-qm9s/) | Acc@1（%） | 49.75 |
| [SciTS PHU01](/docs/tasks/ecg-phu01/) | 宏平均 F1（%） | 71.53 |
| [GUE splice](/docs/tasks/dna-splice/) | MCC（%） | 87.87 |
| [SciTS NEU06](/docs/tasks/eeg-neu06/) | 宏平均 F1（%） | 72.01 |
| [BEACON ncRNA](/docs/tasks/rna-ncrna/) | 准确率（%） | 97.35 |
| [SimXRD OL](/docs/tasks/xrd-simxrd/) | 准确率（%） | 63.60 |
| [ATOM3D PSR](/docs/tasks/protein-struct-psr/) | Spearman（%） | 35.36 |

各项得分来自对应任务选定检查点生成的答案。JARVIS 的 MAD/MAE 是越高越好的比值。MPBind 报告 assembly-1 重建评测集的逐蛋白平均 F1。PSR 报告平均 Spearman。

## 四个公开演示

### 三谱联合识别分子结构

回放展示了输入红外、拉曼和紫外—可见光谱后的分析过程与分子结构预测。

![三种光谱、流式解析和分子结构预测回放](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/spectra-zh.gif)

### 蛋白质界面位点

演示将蛋白质序列中的位置与逐残基参考标注并列展示。

![蛋白质序列位置与逐残基界面标注](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/protein-zh.gif)

### 晶体结构与形成能

晶体演示同时展示原子几何结构和形成能参考值。

![晶体几何结构与形成能参考值](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/crystal-zh.gif)

### RNA 接入方案迭代

回放展示了如何根据实验反馈修订 RNA 接入方案。

![RNA 接入方案修订与实验反馈](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/rna-iterations-zh.gif)

[发布条目](/release/0.1.0/)记录了源码标签和固定权重快照。[教程](/book/)从检查点结构与 CPU 前向计算讲起。
