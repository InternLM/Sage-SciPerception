# Sage-SciPerception v0.2.2

> 新增单细胞 hPancreas 模态（第 10 项任务）、纯 PyTorch scGPT 读出编码器与单节点 EP8 冻结 FP8 训练。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

**v0\.2\.2 · 2026-12-03**
- [查看版本](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.2.2)
- [源码 · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.2.tar.gz)
- [源码 · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.2.2.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.2.2` 新增第 10 项公开任务 **`sc-rna/hpancreas`**，将**单细胞转录组（Single-Cell）**正式发布为第 9 类支持模态（`scipkit 0.2.2`）。本版本随附微调 B0 全人源 scGPT 读出权重、纯 PyTorch 无 `scgpt` 依赖的特征提取与 vLLM 推理示例（`examples/hpancreas/`）、`EvalKit` 冻结评测协议 `scgpt-hpancreas-v1`，以及 `TrainKit` 单节点 EP8 冻结 FP8 专家训练配方。

> [!NOTE] Hugging Face 临时完整镜像说明（`yuhangzang/Sage-SciPerception`）
> 因 `internlm` 组织仓 HF PRO LFS 配额尚在恢复中，包含第 10 模态权重、`encoders/sc-rna/hpancreas/` 与两行训练样例 `samples/sc-rna/hpancreas/` 的全量 10 模态镜像暂托管于 [`yuhangzang/Sage-SciPerception`](https://huggingface.co/yuhangzang/Sage-SciPerception) 及 [`yuhangzang/Sage-SciPerception-Training`](https://huggingface.co/datasets/yuhangzang/Sage-SciPerception-Training)（下载时请加 `--repo-id yuhangzang/Sage-SciPerception`），待组织仓配额恢复后迁回。

## 发布内容

- **hPancreas projector 与 B0 scGPT 读出编码器**：B0 `side-only` projector（`hf-858`）搭配 `encoders/sc-rna/hpancreas/` 在官方 4,218 细胞冻结测试集上取得 **79.73%** 11 类 Macro-F1、**87.70%** 10 见类 Macro-F1 与 **94.93%** 准确率。
- **纯 PyTorch 推理示例与 `scgpt-hpancreas-v1` 评测协议**：新增 [`examples/hpancreas/`](https://github.com/InternLM/Sage-SciPerception/blob/v0.2.2/examples/hpancreas/README.md)（`scgpt_features.py` 与 `generate_hpancreas.py`，零 `scgpt` 依赖）、`evalkit.datasets.hpancreas`（`scip-eval score --task hpancreas`），以及 `scipkit[bio]` / `scipkit[all]` 中的 `h5py>=3.10` 可选依赖。
- **单节点 EP8 冻结 FP8 训练（`TrainKit`）**：在 `trainkit` 新增 `frozen_fp8.py` 与 `recipes/projector_sft.py` 对 `SCIP_FP8_EXPERTS` / `SCIP_EP_SIZE=8` / `SCIP_TRAIN_SIDE_ONLY=1` 的支持，可在单机 8 卡节点以冻结 FP8 路由专家训练 projector。
- **20 行 10 模态概览训练样例**：新增 `samples/sc-rna/hpancreas/` 两行互异类别训练切片，并将 `samples/overview.jsonl` 扩充至覆盖全部 10 项任务的 20 行。
