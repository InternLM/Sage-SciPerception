---
title: astro-spectra/astro-desi（DESI 天文光学光谱红移估计）
linkTitle: astro-spectra/astro-desi
description: glm-5.3-flash/astro-spectra/astro-desi checkpoint 接口规格与评测参数。
weight: 130
---

本页列出 `glm-5.3-flash/astro-spectra/astro-desi` 的技术接口与评测参数；模态背景与数据说明请查看[天文模态](/modalities/earth/astronomy/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/astro-spectra/astro-desi` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`（`frozen-fp8-single-node-ep8`） |
| 投影结构 | `atom`（`feature_dim=768`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=64`、`side_dim=68`、`side_hidden_dim=256`、`output_dim=4096`） |
| 输入通道 | 64 个标准化 768 维冻结 SpecFormer（`polymathic-ai/specformer`）光学光谱 token（`[64, 768]`，`float16`，覆盖 3600–9824 Å 共 7,781 个波长采样点）+ 校准 68 维红移 `side` 向量（`[68]`，`float32`，`temperature=1.1952`）；`atom_numbering=false` |
| EvalKit 数据集 | [`astro-desi`](/docs/guides/evaluation/#datasets)（`astroclip-desi-v1`，2,048 个冻结 DESI EDR SV3 星系，纯标准库 CPU 计分） |
| 发布成绩 | MAD/MAE **19.94** · MAE **0.01959** · σ_NMAD **0.000751** · R² **0.9352**（第 692 步；超越测光文本基线 `0.66` 与独立读出头 `16.77`） |
| 权重与读出头 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/astro-spectra/astro-desi) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/astro-spectra/astro-desi/config.json) · [红移校准读出头](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/astro-spectra/astro-desi) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/astro-spectra/astro-desi)（`samples/astro-spectra/astro-desi`，config `astro-desi`） |

## CPU 自检与评测

[`examples/astro_desi/infer_astro_desi.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/astro_desi/infer_astro_desi.py) 使用纯 PyTorch 实现 `SpecFormer` 与 `SpectralRedshiftReadout`（无需 PyTorch Lightning 依赖）：

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/astro-spectra/astro-desi --local-dir ./checkpoints
hf download internlm/Sage-SciPerception --include "encoders/astro-spectra/astro-desi/*" --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/astro-spectra/astro-desi/*" --local-dir ./training-samples

python examples/astro_desi/infer_astro_desi.py \
  --sample-features ./training-samples/samples/astro-spectra/astro-desi/features \
  --row 0 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/astro-spectra/astro-desi \
  --device cpu

scip eval score --task astro-desi \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
