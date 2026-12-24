---
title: nmr/nmr-elucidation (Alberts 1H+13C NMR Structure Elucidation)
linkTitle: nmr/nmr-elucidation
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/nmr/nmr-elucidation.
weight: 150
---

Technical interface and evaluation parameters for `glm-5.3-flash/nmr/nmr-elucidation`; see [NMR Spectra](/modalities/chemistry/nmr/) for modality background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/nmr/nmr-elucidation` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` (`frozen-fp8-single-node-ep8`) |
| Architecture | `atom` (`feature_dim=256`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=64`, `discrete_dim=16`, `discrete_sizes=[2]`, `side_dim=64`, `side_hidden_dim=128`, `output_dim=4096`) |
| Input channels | 64 standardized 256-dim 1D ResNet-Transformer NMR tokens (`[64, 256]`, `float16`, from 10,000-pt 1H and 10,000-pt 13C spectra) + 2-way discrete spectrum-type index (`modality.npy`: `0=1H-NMR`, `1=13C-NMR`) + calibrated 64-dim substructure `side` vector (`[64]`, `float32`, `temperature=1.7635`); `atom_numbering=false` |
| EvalKit dataset | [`nmr-elucidation`](/docs/guides/evaluation/#datasets) (`alberts-nmr-v1`, 2,000 zero-overlap test molecules; requires `rdkit`, `myopic-mces`, `pulp` for molecular metrics) |
| Published score | Acc@1 **56.75%** · Morgan Tanimoto **0.7372** · MACCS **0.8618** · FGSim **0.9046** · MCES **2.2545** (step 1,914; vs `0.10%` text baseline) |
| Checkpoint & encoder | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/nmr/nmr-elucidation) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/nmr/nmr-elucidation/config.json) · [1D ResNet-Transformer NMR encoder](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/nmr/nmr-elucidation) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/nmr/nmr-elucidation) (`samples/nmr/nmr-elucidation`, config `nmr-elucidation`) |

## Quick CPU verification & evaluation

[`examples/nmr_elucidation/infer_nmr_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/nmr_elucidation/infer_nmr_projector.py) verifies the standalone NMR projector on the 2-row public slice in pure PyTorch:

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
