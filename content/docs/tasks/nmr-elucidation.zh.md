---
title: nmr/nmr-elucidation（Alberts 1H+13C 核磁共振结构解析）
linkTitle: nmr/nmr-elucidation
description: glm-5.3-flash/nmr/nmr-elucidation checkpoint 接口规格与评测参数。
weight: 150
---

本页列出 `glm-5.3-flash/nmr/nmr-elucidation` 的技术接口与评测参数；模态背景与数据说明请查看[核磁共振（NMR）模态](/modalities/chemistry/nmr/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/nmr/nmr-elucidation` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`（`frozen-fp8-single-node-ep8`） |
| 投影结构 | `atom`（`feature_dim=256`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=64`、`discrete_dim=16`、`discrete_sizes=[2]`、`side_dim=64`、`side_hidden_dim=128`、`output_dim=4096`） |
| 输入通道 | 64 个标准化 256 维 1D ResNet-Transformer NMR token（`[64, 256]`，`float16`，由 10,000 点 1H 与 10,000 点 13C 谱编码）+ 二元谱型离散索引（`modality.npy`：`0=1H-NMR`、`1=13C-NMR`）+ 校准 64 维官能团/子结构 `side` 向量（`[64]`，`float32`，`temperature=1.7635`）；`atom_numbering=false` |
| EvalKit 数据集 | [`nmr-elucidation`](/docs/guides/evaluation/#datasets)（`alberts-nmr-v1`，2,000 个零重叠测试分子；分子指标需 `rdkit`、`myopic-mces`、`pulp`） |
| 发布成绩 | Acc@1 **56.75%** · Morgan Tanimoto **0.7372** · MACCS **0.8618** · FGSim **0.9046** · MCES **2.2545**（第 1,914 步；对比文本基线 `0.10%`） |
| 权重与编码器 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/nmr/nmr-elucidation) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/nmr/nmr-elucidation/config.json) · [1D ResNet-Transformer NMR 编码器](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/nmr/nmr-elucidation) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/nmr/nmr-elucidation)（`samples/nmr/nmr-elucidation`，config `nmr-elucidation`） |

## CPU 自检与评测

[`examples/nmr_elucidation/infer_nmr_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/nmr_elucidation/infer_nmr_projector.py) 支持在纯 PyTorch 环境下直接用 2-row 公开切片验证 NMR 投影前向：

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/nmr/nmr-elucidation --local-dir ./checkpoints
hf download internlm/Sage-SciPerception --include "encoders/nmr/nmr-elucidation/*" --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/nmr/nmr-elucidation/*" --local-dir ./training-samples

python examples/nmr_elucidation/infer_nmr_projector.py \
  --sample-features ./training-samples/samples/nmr/nmr-elucidation/features \
  --row 0 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/nmr/nmr-elucidation \
  --device cpu

scip eval score --task nmr-elucidation \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
