---
title: RNA（非编码 RNA 与二级结构）
linkTitle: RNA
description: RNA 碱基序列与碱基配对二级结构模态介绍、常见数据集与 BEACON ncRNA 实测效果。
weight: 60
url: /zh/modalities/rna/
---

![RNA 家族分类与接入迭代演示](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/rna-iterations-zh.gif)

## 模态介绍

非编码 RNA（ncRNA）虽不编码蛋白质，却通过碱基互补配对折叠出茎环（stem-loop）、发卡与伪结等二级和三级结构，在核糖体催化、剪接调控与基因沉默中发挥核心作用。同一家族的 RNA 往往序列相似性不高，但共享高度保守的结构基序。

Sage-SciPerception 使用冻结 **RNA-FM** 为每个核苷酸提取 640 维嵌入（去掉起止与填充标记），并结合 13 维序列级分类侧输入通道（按序列长度广播到每个核苷酸），经 `atom` 投影模块的 `side` 分支融合成与底座语言模型对齐的序列级感知表征。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **BEACON `NoncodingRNAFamily`** | 涵盖 `5S_rRNA`、`tRNA`、`ribozyme`、`miRNA`、`IRES`、`riboswitch` 等 13 类 Rfam 非编码 RNA 家族 | `beacon-ncrna`（2,600 条官方测试序列，训练/验证已按实际窗口严格去重） |
| **Rfam / bpRNA / ArchiveII** | 公开的 RNA 家族多序列比对与二级结构基准数据集 | 同属 RNA 家族与结构感知体系 |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **13 类非编码 RNA Rfam 家族分类** |
| 核心评测效果 | **BEACON ncRNA 准确率 = 97.35%**（v0.1.0 发布 checkpoint `glm-5.3-flash/rna/ncrna`） |
| 输入接口特点 | 逐核苷酸 640 维 RNA-FM 状态 `[len_seq, 640]` + 每对象广播的 13 维 `side` 特征 |

- 技术参数与配置细节：[BEACON ncRNA 任务规格卡](/docs/tasks/rna-ncrna/)
- 公开推理示例：[`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py)（支持 `--side` 与 `--sample-dir`）
- 公开训练样例：[HF `samples/rna/ncrna/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/rna/ncrna)
