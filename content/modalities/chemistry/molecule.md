---
title: 3D Molecules
linkTitle: 3D Molecules
description: 3D molecular conformers, frozen Uni-Mol representations, and QM9 HOMO-LUMO gap results.
weight: 20
url: /modalities/molecule/
---

## Overview

Three-dimensional molecular conformers encode atomic coordinates, bond geometries, and stereoelectronic environments that determine quantum-chemical properties such as HOMO-LUMO energy gaps.

For `mol3d/mol3d-qm9`, Sage-SciPerception encodes full-hydrogen 3D conformers with frozen **Uni-Mol** (`dptech/Uni-Mol-Models`, `[<=29, 512]` standardized float16 atom tokens) plus a 5-fold calibrated Residual MLP readout side channel (`encoders/mol3d/mol3d-qm9/`, 32-dim), projected into `GLM-5.3-Flash-BF16` via an `atom` projector (`hf-1998`).

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **QM9 (`qm9_v3`)** | 130,831 small organic molecules (up to 9 heavy atoms / 29 total atoms) with DFT B3LYP/6-31G(2df,p) 3D geometries and electronic properties | `mol3d-qm9` (`qm9-3d-gap-v1`, 10,000 frozen test molecules, 0 InChIKey/SMILES overlap) |

## Sage-SciPerception capabilities & results

| Method | MAD/MAE ↑ | MAE (eV) ↓ | R² ↑ | Checkpoint & files |
| --- | ---: | ---: | ---: | --- |
| `GLM-5.3-Flash-BF16` SMILES text baseline | 0.92 | 1.1643 | -0.2402 | — |
| Frozen Uni-Mol + 5-fold readout (Gate 1) | 6.27 | 0.1703 | 0.9662 | [HF 5-fold readout](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/mol3d/mol3d-qm9) |
| **Uni-Mol Projector (`hf-1998`) → GLM-5.3-Flash** | **8.58** | **0.1245** | **0.9803** | [HF projector](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9) · [Example](https://github.com/InternLM/Sage-SciPerception/tree/main/examples/mol3d_qm9) |
