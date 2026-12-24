---
title: catalysis/cat-oc20 (OC20 IS2RE OOD Catalysis)
linkTitle: catalysis/cat-oc20
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/catalysis/cat-oc20.
weight: 250
---

Technical interface and evaluation parameters for `glm-5.3-flash/catalysis/cat-oc20`; see [Modality overview](/modalities/materials/cif/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/catalysis/cat-oc20` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `EquiformerV2-31M` |
| Architecture | `atom` (`feature_dim=512`, `hidden_dim=1024`, `max_atoms=256`, `side_dim=32`, `output_dim=4096`) |
| EvalKit dataset | [`cat-oc20`](/docs/guides/evaluation/#datasets) (`oc20-is2re-ood-v1`, 2,000 OOD catalyst/both slabs, stdlib CPU) |
| Published score | MAD/MAE **2.60** · MAE **0.6283 eV** (step 972; 3.26× text baseline `0.796`) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/catalysis/cat-oc20) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/catalysis/cat-oc20/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/catalysis/cat-oc20) (`samples/catalysis/cat-oc20`, config `cat-oc20`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/catalysis/cat-oc20 --local-dir ./checkpoints
scip eval score --task cat-oc20 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
