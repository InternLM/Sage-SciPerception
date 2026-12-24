---
title: microscopy/micro-bbbc021 (BBBC021 Fluorescence Microscopy MoA)
linkTitle: microscopy/micro-bbbc021
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/microscopy/micro-bbbc021.
weight: 120
---

Technical interface and evaluation parameters for `glm-5.3-flash/microscopy/micro-bbbc021`; see [Fluorescence Microscopy](/modalities/biology/microscopy/) for modality background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/microscopy/micro-bbbc021` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` (`frozen-fp8-single-node-ep8`) |
| Architecture | `atom` (`feature_dim=384`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=52`, `side_dim=12`, `side_hidden_dim=128`, `output_dim=4096`) |
| Input channels | 52 multi-scale 384-dim frozen OpenPhenom (`vit_small_patch16_256`) FOV tokens (`[52, 384]`, `float16`: global + 4×4 tiles across DNA/DAPI, F-actin, B-tubulin) + calibrated 12-class MoA `side` vector (`[12]`, `float32`, `temperature=0.7826`); `atom_numbering=false` |
| EvalKit dataset | [`micro-bbbc021`](/docs/guides/evaluation/#datasets) (`bbbc021-moa-v1`, 392 compound- and plate-disjoint test FOVs, stdlib CPU) |
| Published score | 12-class Macro-F1 **65.33%** · Accuracy **68.62%** (`269 / 392`, step 776; vs `4.57%` text baseline) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/microscopy/micro-bbbc021) (`samples/microscopy/micro-bbbc021`, config `micro-bbbc021`) |

## Quick CPU dry-run & evaluation

[`examples/micro_bbbc021/infer_micro_bbbc021.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/micro_bbbc021/infer_micro_bbbc021.py) verifies the standalone projector on the 2-row public slice in pure PyTorch:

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
