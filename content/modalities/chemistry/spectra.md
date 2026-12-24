---
title: Spectra
linkTitle: Spectra
description: Molecular IR, Raman, and UV-Vis spectra overview, common datasets, and QM9S benchmark results.
weight: 10
url: /modalities/spectra/
---

![Joint IR, Raman, and UV-Vis spectra to molecular structure demo](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/spectra-en.gif)

## Overview

Molecular spectra—infrared (IR), Raman, and ultraviolet–visible (UV-Vis)—measure how molecules absorb and scatter radiation across vibrational and electronic transitions, capturing functional groups, symmetry, and conjugated bonding.

Because spectra are dense, continuous curves spanned across distinct physical regimes, serializing raw intensity arrays into text tokens is both token-prohibitive and loses local peak shapes. Sage-SciPerception applies `log10(x + 1)` patch geometry across IR, Raman, and UV-Vis (347 patches of width 50) together with a discrete 3-way spectrum-type channel (`modality.npy`) and numbered payload spans, allowing the language model to reason jointly across all three spectra.

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **QM9S (DiffSpectra)** | Paired simulated IR, Raman, and UV-Vis spectra for small organic molecules derived from QM9 | `qm9s-allspectra` (10,000 test molecules and disjoint training split) |
| **NIST WebBook / SDBS** | Experimental gas/condensed-phase vibrational and optical reference libraries | Compatible via the same `log10(x + 1)` patch layout |

## Sage-SciPerception capabilities & results

| Dimension | Details |
| --- | --- |
| Supported task | **Molecular structure identification from joint IR + Raman + UV-Vis spectra** |
| Benchmark result | **QM9S Acc@1 = 49.75%** (`glm-5.3-flash/spectra/qm9s` v0.1.0 checkpoint) |
| Input channels | `nodes.npy` `[347, 50]` + `discrete` 3-way spectrum index + `atom_numbering` |

- Checkpoint specification: [QM9S task reference](/docs/tasks/spectra-qm9s/)
- Inference example: [`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py) (`--discrete` and `--sample-dir`)
- Public training slice: [`samples/spectra/qm9s/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/spectra/qm9s)
## v0.4.0 Flagship: Cross-Instrument Multi-Spectra Molecular Elucidation (`mol-multispectra`)

In `v0.4.0`, Sage-SciPerception ships **flagship multi-instrument molecular alignment, completion, and de novo structure elucidation** (`mol-multispectra-v1`) across 3D conformers, IR/Raman/UV-Vis, 1H/13C NMR, and MS/MS (27,271 unique molecules, 0 Murcko scaffold overlap). Both with-side (`Tanimoto = 0.2490`) and readout-free `no-side` + 2-round RDKit Forward-Physics Verifier refinement (**Tanimoto = 0.2790**, **InChIKey14@1 = 7.08%**, **23.53%** on 4-modality intersection) checkpoints are released.

- Checkpoint specifications: [Multi-Spectra (with-side)](/docs/tasks/mol-multispectra/) · [Multi-Spectra (no-side + RLVR)](/docs/tasks/mol-multispectra-noside/)
- Public training slices: [`samples/mol-multispectra/mol-multispectra/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/mol-multispectra/mol-multispectra) · [`samples/mol-multispectra/mol-multispectra-noside/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/mol-multispectra/mol-multispectra-noside)
