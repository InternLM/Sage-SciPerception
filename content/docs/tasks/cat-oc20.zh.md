---
title: catalysis/cat-oc20（催化表面 3D 吸附能（OC20 OOD））
linkTitle: catalysis/cat-oc20
description: glm-5.3-flash/catalysis/cat-oc20 checkpoint 接口规格与评测参数。
weight: 250
---

本页列出 `glm-5.3-flash/catalysis/cat-oc20` 的技术接口与评测参数；模态背景与数据说明请查看[模态总览](/modalities/materials/cif/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/catalysis/cat-oc20` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 冻结编码器 | `EquiformerV2-31M` |
| 投影结构 | `atom`（`feature_dim=512`、`hidden_dim=1024`、`max_atoms=256`、`side_dim=32`、`output_dim=4096`） |
| EvalKit 数据集 | [`cat-oc20`](/docs/guides/evaluation/#datasets)（`oc20-is2re-ood-v1`，2,000 OOD catalyst/both slabs，纯标准库 CPU 计分） |
| 发布成绩 | MAD/MAE **2.60** · MAE **0.6283 eV**（第 972 步；为文本基线 `0.796` 的 3.26×） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/catalysis/cat-oc20) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/catalysis/cat-oc20/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/catalysis/cat-oc20)（`samples/catalysis/cat-oc20`，config `cat-oc20`） |

## 下载与评测

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/catalysis/cat-oc20 --local-dir ./checkpoints
scip eval score --task cat-oc20 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
