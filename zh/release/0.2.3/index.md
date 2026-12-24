# Sage-SciPerception v0.2.3

> 发布纯原始联合科学时序权重（SciTS）、新增 6 类物理信号模态（总计 15 类），并完成全量权重迁回 internlm 组织仓。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

**v0\.2\.3 · 2026-12-22**
- [查看版本](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.2.3)
- [源码 · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.3.tar.gz)
- [源码 · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.3.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.2.3` 正式发布纯原始信号端到端联合训练的科学时序权重 **`timeseries/scits`**（`glm-5.3-flash/timeseries/scits`，第 6,130 步），新增 **天文信号、地震波、气象时序、生物声学、雷达信号、工业振动** 6 类模态，使书生·元征支持范围拓展至 **15 类科学模态 / 31 项基准**。同时，包括 `sc-rna/hpancreas` 与 `timeseries/scits` 在内的全部权重及训练样例均已直接托管至 [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception) 与 [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training)。

## 本次更新内容

- **纯原始联合 SciTS 权重（`hf-6130`）**：在 252 万中英双语原始波形上端到端联合微调 `TimeSeriesEncoder`（126.7M）与 `atom` projector（5.3M），20 项主评测集平均准确率达 **EN 82.77% / ZH 79.70%**（F1 **68.87% / 67.46%**、UAR **69.03% / 66.32%**），CWRU 轴承故障诊断达 **98.75%（直径）/ 100.00%（位置）**。
- **官网新增 6 类物理与工程模态**：将原社区征集的**天文信号**（GWOSC 引力波 + LEAVES 光变曲线）与**气象时序**（MT-bench / TIMECAP / TS-MQA）正式转正，并新增**地震波**（STEAD）、**生物声学**（MarmAudio / iNaturalist / Powdermill）、**雷达信号**（RadSeg / RadarCom）与**工业振动**（CWRU）。
- **纯原始训练与评测基础设施（`trainkit` + `tools/`）**：为 `TimeSeriesEncoderOutput` 注册 PyTorch 2.9 FSDP2 pytree 节点，新增可选 `SCIP_ENCODER_GRAD_CKPT=1` 梯度重计算以支持 8K packing 训练，并提供 GLM-5.3-Flash 与 Qwen3-8B 多卡保序评测脚本。
- **22 行公开训练样例集**：在 `internlm/Sage-SciPerception-Training` 新增 `samples/timeseries/scits/` 两行纯原始 `sage-training-raw-v1` 样例（CWRU `.npy` + LEAVES `.csv`），并将 `overview.jsonl` 扩充至 22 行。
