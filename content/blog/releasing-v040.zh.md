---
title: "Sage-SciPerception v0.4.0：33 类科学模态与统一协同投影器"
description: 扩展至 33 类科学模态、50 项基准与 31 组公开权重，新增多谱分子跨仪器解析与自适应协同多模态投影架构。
date: 2026-12-25
authors: [internlm]
images:
  - https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/branding/sage-sciprojector-hero-titled.png
linkTitle: 发布 v0.4.0
icon: fa-solid fa-rocket
---

书生·元征（Sage-SciPerception）{{% stat "version" %}} 现已扩展至 **{{% stat "modalities" %}} 类科学表征模态**、**{{% stat "benchmarks" %}} 项基准**、**29 个已注册 EvalKit 协议**与 **{{% stat "checkpoints" %}} 组公开 `GLM-5.3-Flash-BF16` 投影器权重**，全部配套零泄漏冻结评测切分与可运行的双样本训练切片。

## 相比 v0.1.0 的核心演进 {#highlights}

- **新增 12 项前沿科学模态**：可穿戴 IMU 传感（`sensor-pamap2`）、三维医学 CT（`med3d-ct`）、材料电镜 SEM（`em-uhcsdb`）、高能物理粒子喷注（`hep-jetclass`）、数字病理全切片（`wsi-pathology`）、生物声学频谱（`audio-beans`）、多光谱卫星遥感（`eo-eurosat`）、三维催化表面（`cat-oc20`）、活细胞显微延时视频（`video-livecell`）、二维流体 PDE 场视频（`pde-well`）、表观基因组染色质状态（`epi-encode`）与静息态功能磁共振（`neuro-fmri`）。
- **多谱分子跨仪器解析与 RLVR Verifier**：发布 `mol-multispectra` 有侧通道与去读出（`mol-multispectra-noside`）两组权重，配套 RDKit 物理一致性验证器用于从头分子结构评分。
- **统一协同投影器 `SynergisticProjector`（`kind: "synergistic"`）**：支持共享/专属自适应门控路由、温度混合采样调度（`trainkit.mixture`）与跨模态迁移/干扰诊断（`evalkit.transfer`），并完成生物学跨模态迁移及 `N=1→20` 多模态扩展消融。
- **统一 `scip` CLI 与社区评测榜单**：通过 `pip install scipkit` 即可使用 `scip download`、`scip eval`、`scip train`、`scip doctor` 与 `scip scorecard`，覆盖全部 29 项冻结 EvalKit 任务。

## 快速上手 {#explore}

- 查看完整 [v0.4.0 发布说明](/release/0.4.0/)，获取逐任务指标、编码器规格与固定快照。
- 浏览全部[科学模态](/modalities/)与[任务规格卡](/docs/tasks/)。
- 从 [CPU 快速上手](/book/02-quickstart-cpu/)或[评测指南](/docs/guides/evaluation/)开始体验。
