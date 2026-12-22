---
title: NMR Spectroscopy
linkTitle: NMR
description: 1H and 13C NMR spectra, frozen 1D spectral encoding, and de novo molecular structure elucidation.
weight: 30
url: /modalities/nmr/
---

## Overview

Nuclear Magnetic Resonance (NMR) spectroscopy probes local chemical environments of `1H` and `13C` nuclei through chemical shifts and multiplet splittings, serving as a gold standard for organic structure elucidation.

For `nmr/nmr-elucidation`, Sage-SciPerception encodes paired 10,000-point `1H-NMR` and `13C-NMR` spectra with a frozen 1D ResNet-Transformer encoder (`encoders/nmr/nmr-elucidation/`, `[64, 256]` tokens with discrete 1H/13C modality channel and 64-dim calibrated substructure side probabilities), projected into `GLM-5.3-Flash-BF16` (`hf-1914`).

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **Alberts Multimodal NMR (`fedeotto/nmiracle-datasets`)** | Paired continuous 1H-NMR (0–10 ppm) and 13C-NMR (0–220 ppm) spectra for organic molecules (Zenodo `14770232`) | `nmr-elucidation` (`alberts-nmr-v1`, 2,000 frozen test molecules, 0 SMILES/InChIKey overlap) |

## Sage-SciPerception capabilities & results

| Method | Acc@1 (%) ↑ | Morgan Tanimoto ↑ | MCES ↓ | Checkpoint & files |
| --- | ---: | ---: | ---: | --- |
| `GLM-5.3-Flash-BF16` peak-table text baseline | 0.10 | 0.0489 | 10.85 | — |
| **NMR Projector (`hf-1914`) → GLM-5.3-Flash** | **56.75** | **0.7372** | **2.25** | [HF projector & encoder](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/nmr/nmr-elucidation) · [Example](https://github.com/InternLM/Sage-SciPerception/tree/main/examples/nmr_elucidation) |
