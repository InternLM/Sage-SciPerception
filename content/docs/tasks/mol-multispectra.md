---
title: mol-multispectra/mol-multispectra (Multi-Spectra Molecules (with-side))
linkTitle: mol-multispectra/mol-multispectra
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/mol-multispectra/mol-multispectra.
weight: 260
---

Technical interface and evaluation parameters for `glm-5.3-flash/mol-multispectra/mol-multispectra`; see [Modality overview](/modalities/chemistry/spectra/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/mol-multispectra/mol-multispectra` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `MultiSpectraAligner` |
| Architecture | `atom` (`feature_dim=256`, `hidden_dim=1024`, `max_atoms=32`, `side_dim=64`, `output_dim=4096`) |
| EvalKit dataset | [`mol-multispectra`](/docs/guides/evaluation/#datasets) (`mol-multispectra-v1`, 240 unseen Murcko scaffolds across 3D/IR/Raman/UV/NMR/MS-MS, stdlib CPU) |
| Published score | Tanimoto **0.2490** (monotonic 1→2→3+ mod `0.2083 → 0.2443 → 0.2490` vs text `0.1692`, step 600) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/mol-multispectra/mol-multispectra) (`samples/mol-multispectra/mol-multispectra`, config `mol-multispectra`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/mol-multispectra/mol-multispectra --local-dir ./checkpoints
scip eval score --task mol-multispectra \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
