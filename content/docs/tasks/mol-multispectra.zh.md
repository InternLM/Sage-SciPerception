---
title: mol-multispectra/mol-multispectra（多谱分子跨仪器解析（with-side））
linkTitle: mol-multispectra/mol-multispectra
description: glm-5.3-flash/mol-multispectra/mol-multispectra checkpoint 接口规格与评测参数。
weight: 260
---

本页列出 `glm-5.3-flash/mol-multispectra/mol-multispectra` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/chemistry/spectra/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/mol-multispectra/mol-multispectra` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `MultiSpectraAligner` |
| 投影结构 | `atom`（`feature_dim=256`、`hidden_dim=1024`、`max_atoms=32`、`side_dim=64`、`output_dim=4096`） |
| EvalKit 数据集 | [`mol-multispectra`](/docs/guides/evaluation/#datasets)（`mol-multispectra-v1`，240 unseen Murcko scaffolds across 3D/IR/Raman/UV/NMR/MS-MS，纯标准库 CPU 计分） |
| 发布成绩 | Tanimoto **0.2490**（1→2→3+ 模态单调增益 `0.2083 → 0.2443 → 0.2490`，对比文本基线 `0.1692`，第 600 步） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/mol-multispectra/mol-multispectra)（`samples/mol-multispectra/mol-multispectra`，config `mol-multispectra`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/mol-multispectra/mol-multispectra --local-dir ./checkpoints
scip eval score --task mol-multispectra \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
