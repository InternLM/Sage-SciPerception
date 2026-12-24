---
title: X 射线衍射与电镜
linkTitle: X 射线衍射
description: 粉末 X 射线衍射一维图谱模态介绍、常见数据集与 SimXRD OL 晶系分类实测效果。
weight: 30
url: /zh/modalities/xrd/
---

## 模态介绍

粉末 X 射线衍射（XRD）通过测量布拉格衍射角 2θ 与衍射峰相对强度，给出晶体对称性、晶胞参数与物相组成的“指纹图谱”，是材料实验室中最核心的表征手段之一。

七大晶系（三斜、单斜、正交、四方、三方、六方、立方）的判别高度依赖峰位分布规律、峰劈裂与消光特征，单纯把数千个 2θ-强度采样点写成文本极易丢失精细峰位关系。Sage-SciPerception 将 10–80° 范围内经平方根压缩的 3,501 点归一化衍射谱通过多层残差卷积网络编码为 110 个 512 维局部特征状态，再投影进入语言模型完成晶系推理与分类。

## 常见公开数据

| 数据集 | 覆盖范围与特点 | 本项目对应使用 |
| --- | --- | --- |
| **SimXRD-4M（OLtrain / OLval / OLtest）** | 覆盖数百万模拟粉末 XRD 图谱与空间群/晶系标注的大规模开集与标准评测集 | `simxrd-ol`（按 ASE ID 与约化化学式严格隔离测试集） |
| **RRUFF / COD（Crystallography Open Database）** | 公开的天然矿物与无机晶体实验衍射图谱与标准结构库 | 可按 Cu Kα（1.5406 Å）统一重采样至 10–80° 网格对接 |

## Sage-SciPerception 支持的效果

| 能力维度 | 支持详情 |
| --- | --- |
| 支持任务 | **七大晶系分类**（triclinic、monoclinic、orthorhombic、tetragonal、trigonal、hexagonal、cubic） |
| 核心评测效果 | **SimXRD OL 准确率 = 63.60%**（v0.1.0 发布值 `glm-5.3-flash/xrd/simxrd`） |
| 输入接口特点 | `[110, 512]` 卷积特征状态（对应 3,501 点 0.02° 步长归一化平方根输入谱） |

- 技术参数与配置细节：[SimXRD OL 任务规格卡](/docs/tasks/xrd-simxrd/)
- 公开推理示例：[`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py)
- 公开训练样例：[HF `samples/xrd/simxrd/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/xrd/simxrd)
## v0.4.0 扩展：材料扫描电镜微观组织（`em-uhcsdb`）

`v0.4.0` 在本模态分组中新增**材料扫描电镜（SEM）微观组织分类**（**UHCSDB**，`uhcsdb-microconstituent-v1`）。使用冻结 **DINOv2-base** 提取多尺度电镜图像表征（`[48, 768]`）并结合 7 类校准读出（`side.npy`），取得 **Macro-F1 = 61.38%**、**准确率 = 81.39%**。

- 技术参数与配置细节：[UHCSDB SEM 任务规格卡](/docs/tasks/em-uhcsdb/)
- 公开训练样例：[HF `samples/em/em-uhcsdb/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/em/em-uhcsdb)
