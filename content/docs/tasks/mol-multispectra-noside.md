---
title: mol-multispectra/mol-multispectra-noside (Multi-Spectra Molecules (no-side + RLVR))
linkTitle: mol-multispectra/mol-multispectra-noside
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/mol-multispectra/mol-multispectra-noside.
weight: 270
---

Technical interface and evaluation parameters for `glm-5.3-flash/mol-multispectra/mol-multispectra-noside`; see [Modality overview](/modalities/chemistry/spectra/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/mol-multispectra/mol-multispectra-noside` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `MultiSpectraAligner (readout-free)` |
| Architecture | `atom` (`feature_dim=256`, `hidden_dim=1024`, `max_atoms=32`, `side_dim=0`, `output_dim=4096`) |
| EvalKit dataset | [`mol-multispectra`](/docs/guides/evaluation/#datasets) (`mol-multispectra-v1`, 240 unseen Murcko scaffolds + 2-round RDKit physics verifier, stdlib CPU) |
| Published score | Tanimoto **0.2790** · InChIKey14@1 **7.08%** (**23.53%** on 4-mod intersection) · Formula Valid **72.92%** (step 600) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra-noside) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra-noside/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/mol-multispectra/mol-multispectra-noside) (`samples/mol-multispectra/mol-multispectra-noside`, config `mol-multispectra-noside`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/mol-multispectra/mol-multispectra-noside --local-dir ./checkpoints
scip eval score --task mol-multispectra \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
