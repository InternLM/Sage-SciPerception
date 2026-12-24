---
title: microscopy/micro-bbbc021（BBBC021 荧光显微成像 MoA 分类）
linkTitle: microscopy/micro-bbbc021
description: glm-5.3-flash/microscopy/micro-bbbc021 checkpoint 接口规格与评测参数。
weight: 120
---

本页列出 `glm-5.3-flash/microscopy/micro-bbbc021` 的技术接口与评测参数；模态背景与数据说明请查看[荧光显微成像模态](/modalities/biology/microscopy/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/microscopy/micro-bbbc021` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`（`frozen-fp8-single-node-ep8`） |
| 投影结构 | `atom`（`feature_dim=384`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=52`、`side_dim=12`、`side_hidden_dim=128`、`output_dim=4096`） |
| 输入通道 | 52 个多尺度 384 维冻结 OpenPhenom（`vit_small_patch16_256`）视野 token（`[52, 384]`，`float16`：全局 + 4×4 切片，涵盖 DNA/DAPI、F-actin、B-tubulin 三通道）+ 校准 12 类 MoA `side` 向量（`[12]`，`float32`，`temperature=0.7826`）；`atom_numbering=false` |
| EvalKit 数据集 | [`micro-bbbc021`](/docs/guides/evaluation/#datasets)（`bbbc021-moa-v1`，392 个化合物与孔板双隔离测试视野，纯标准库 CPU 计分） |
| 发布成绩 | 12 类宏平均 F1 **65.33%** · 准确率 **68.62%**（`269 / 392`，第 776 步；对比文本基线 `4.57%`） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/microscopy/micro-bbbc021)（`samples/microscopy/micro-bbbc021`，config `micro-bbbc021`） |

## CPU 自检与评测

[`examples/micro_bbbc021/infer_micro_bbbc021.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/micro_bbbc021/infer_micro_bbbc021.py) 支持在纯 PyTorch 环境下直接用 2-row 公开切片做投影前向校验：

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/microscopy/micro-bbbc021 --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/microscopy/micro-bbbc021/*" --local-dir ./training-samples

python examples/micro_bbbc021/infer_micro_bbbc021.py \
  --projector ./checkpoints/projectors/glm-5.3-flash/microscopy/micro-bbbc021 \
  --sample-features ./training-samples/samples/microscopy/micro-bbbc021/features \
  --row 0 --dry-run

scip eval score --task micro-bbbc021 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
