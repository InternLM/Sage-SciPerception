---
title: 蛋白质（序列与三维结构）
linkTitle: 蛋白质
description: 蛋白质氨基酸序列与三维骨架结构模态介绍、常见数据集，以及 MPBind / ATOM3D PSR 实测效果。
weight: 40
url: /zh/modalities/protein/
---

![蛋白质界面位点预测演示](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/protein-zh.gif)

## 模态介绍

蛋白质模态包含两个相互关联但表征截然不同的层次：
- **蛋白质序列（1D）**：由 20 种标准氨基酸残基组成，进化保守性与共演化模式决定了折叠倾向与蛋白—蛋白相互作用（PPI）界面。
- **蛋白质三维结构（3D）**：由主链 N/CA/C/O 等原子的空间坐标构成，直接决定结合口袋几何、折叠合理性与构象能量排序。

在 Sage-SciPerception 中，序列任务采用冻结 **ESM-2（650M）** 提取逐残基 1,280 维状态，结合 2 维逐残基侧读出通道与 `atom_numbering` 绝对残基编号（支持长链滑窗核心拼接）；三维结构任务采用冻结 **ProteinMPNN（`v48-020`）** 拼接三层编码器输出（384 维，压缩至最多 256 个连续均值分箱），使模型能够同时处理细粒度残基位点定位与整链三维质量排序。

## 常见公开数据

| 数据集 | 模态层次 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- | --- |
| **MPBind（BA1）** | 序列（1D） | 基于 PDB 生物组装体（Biological Assembly 1）跨链原子接触（< 5 Å）重建的蛋白质界面位点基准 | `mpbind-ba1`（按 PDB 条目与完整序列严格去重隔离） |
| **ATOM3D PSR** | 结构（3D） | CASP 候选蛋白质三维模型及 GDT_TS 结构质量评分（按年份划分测试集） | `atom3d-psr`（85 个 target，评价逐 target 排序相关性） |
| **PDB / UniRef / ProteinNet / TAPE** | 序列 & 结构 | 实验解析三维结构库与大规模蛋白序列功能/结构基准 | 同属 ESM-2 / ProteinMPNN 生态 |

## Sage-SciPerception 支持的效果

| 任务 | 科学编码器与通道 | 核心指标与 v0.1.0 成绩 | 规格卡 |
| --- | --- | --- | --- |
| **MPBind 蛋白质界面位点** | ESM-2（1,280 维）+ 逐残基 2 维 `side` + `atom_numbering` | 逐蛋白平均 F1 = **61.12%** | [MPBind 任务规格卡](/docs/tasks/protein-seq-mpbind/) |
| **ATOM3D PSR 蛋白质结构排序** | ProteinMPNN `v48-020`（384 维，≤ 256 分箱） | 平均 Spearman = **35.36%** | [ATOM3D PSR 任务规格卡](/docs/tasks/protein-struct-psr/) |

- 公开推理示例：[`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py)（支持 MPBind 的 `--side` 与 `--payload-labels` 绝对残基编号）
- 公开训练样例：[HF `samples/protein-seq/mpbind/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/protein-seq/mpbind) · [HF `samples/protein-struct/psr/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/protein-struct/psr)
