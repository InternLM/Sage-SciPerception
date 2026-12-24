---
title: 晶体与催化表面
linkTitle: 晶体
description: 三维周期性晶体结构模态介绍、常见材料数据库与 JARVIS-DFT 形成能预测实测效果。
weight: 20
url: /zh/modalities/cif/
---

![晶体结构与形成能预测演示](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/crystal-zh.gif)

## 模态介绍

晶体材料（通常以 CIF 文件描述）由周期性晶胞参数与三维分数坐标中的原子集合组成，满足平移对称性、空间群约束与近邻成键几何。

仅靠文本形式的 CIF 或化学式无法显式传达原子间的三维距离、局部配位环境与长程周期耦合。Sage-SciPerception 使用冻结图神经网络编码器 **CHGNet 0.3.0**（原子图截断 6 Å、键图截断 3 Å）为每个原子提取 64 维局域几何与电子表征，按原子的自然顺序经过 `atom` 投影模块映射到语言模型输入空间，让模型直接“看见”原子级三维晶体几何。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **JARVIS-DFT（`jdft-3d-20221212`）** | NIST 维护的高通量第一性原理材料数据库，包含三维晶体结构与形成能、带隙等量子力学性质 | `llm4mat-jarvis`（7,597 个测试晶体及独立训练切分） |
| **LLM4Mat-Bench** | 面向大模型材料性质预测的多库统一评测基准，标准化了文本与结构切分协议 | 作为 JARVIS-DFT 形成能评测协议依据 |
| **Materials Project / OQMD / Alexandria** | 大规模无机晶体 DFT 计算数据库，覆盖相稳定性与电子性质 | 同属三维 CIF 晶体图体系 |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **晶体形成能预测**（按 eV/atom 定量预测材料形成能，并输出简明推理） |
| 核心评测效果 | **JARVIS-DFT MAD/MAE = 15.03**（MAE 低、R² 达 0.987+；越高越好） |
| 输入接口特点 | 逐原子 64 维 CHGNet 0.3.0 状态 `[num_atoms, 64]`（变长原子数，单晶最多 140 原子） |

- 技术参数与配置细节：[CIF/JARVIS 任务规格卡](/docs/tasks/cif-jarvis/)
- 公开推理示例：[`examples/vllm_cif.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_cif.py) 与 [`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py)（支持双晶体多对象比较）
- 公开训练样例：[HF `samples/cif/jarvis/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/cif/jarvis)
## v0.4.0 扩展：催化表面三维原子系统（`cat-oc20`）

`v0.4.0` 在本模态分组中新增**催化表面三维原子吸附能预测**（**OC20 IS2RE OOD**，`oc20-is2re-ood-v1`）。使用冻结 **EquiformerV2-31M** 提取变长 512 维原子状态，结合基底/吸附物离散索引（`modality.npy`）与 32 维校准能量读出（`side.npy`），取得 **MAD/MAE = 2.60**（**MAE = 0.6283 eV**）。

- 技术参数与配置细节：[OC20 IS2RE OOD 任务规格卡](/docs/tasks/cat-oc20/)
- 公开训练样例：[HF `samples/catalysis/cat-oc20/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/catalysis/cat-oc20)
