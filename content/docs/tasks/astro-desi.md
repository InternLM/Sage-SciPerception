---
title: astro-spectra/astro-desi (DESI Optical Spectrum Redshift)
linkTitle: astro-spectra/astro-desi
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/astro-spectra/astro-desi.
weight: 130
---

Technical interface and evaluation parameters for `glm-5.3-flash/astro-spectra/astro-desi`; see [Astronomy](/modalities/earth/astronomy/) for modality background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/astro-spectra/astro-desi` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` (`frozen-fp8-single-node-ep8`) |
| Architecture | `atom` (`feature_dim=768`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=64`, `side_dim=68`, `side_hidden_dim=256`, `output_dim=4096`) |
| Input channels | 64 standardized 768-dim frozen SpecFormer (`polymathic-ai/specformer`) optical spectrum tokens (`[64, 768]`, `float16`, 7,781 pixels spanning 3600–9824 Å) + calibrated 68-dim redshift `side` vector (`[68]`, `float32`, `temperature=1.1952`); `atom_numbering=false` |
| EvalKit dataset | [`astro-desi`](/docs/guides/evaluation/#datasets) (`astroclip-desi-v1`, 2,048 frozen DESI EDR SV3 galaxies, stdlib CPU) |
| Published score | MAD/MAE **19.94** · MAE **0.01959** · σ_NMAD **0.000751** · R² **0.9352** (step 692; vs `0.66` text baseline and `16.77` standalone readout) |
| Checkpoint & readout | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/astro-spectra/astro-desi) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/astro-spectra/astro-desi/config.json) · [Calibrated redshift readout](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/astro-spectra/astro-desi) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/astro-spectra/astro-desi) (`samples/astro-spectra/astro-desi`, config `astro-desi`) |

## Quick CPU verification & evaluation

[`examples/astro_desi/infer_astro_desi.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/astro_desi/infer_astro_desi.py) implements `SpecFormer` and `SpectralRedshiftReadout` in pure PyTorch (no PyTorch Lightning dependency):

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
