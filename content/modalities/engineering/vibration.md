---
title: Vibration & Fluid PDEs
linkTitle: Industrial Vibration
description: Rotating machinery bearing fault vibration diagnosis supported by the unified SciTS checkpoint.
weight: 20
url: /modalities/vibration/
---

## Overview

High-frequency accelerometer signals from rotating machinery reveal bearing wear, spalling, and structural defects long before catastrophic failure. Fault diameter and raceway location (inner race, outer race, rolling element) manifest as periodic impact impulses embedded in 12 kHz vibration waveforms.

Sage-SciPerception encodes raw 12 kHz bearing vibration segments directly with the jointly trained **TimeSeriesEncoder** and unified `glm-5.3-flash/timeseries/scits` projector.

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **CWRU Bearing** | Case Western Reserve University 12 kHz drive-end bearing vibration dataset with fault diameter (`0`, `7`, `14`, `21` mils) and location (`none`, `inner race`, `outer race`, `rolling element`) labels | Evaluated in `timeseries/scits` (400 test samples, EN & ZH) |

## Sage-SciPerception capabilities & results

| Dimension | Details |
| --- | --- |
| Supported tasks | **Joint bearing fault diameter & fault location diagnosis** (`CWRU`) |
| Benchmark results (`hf-6130`) | **Fault Diameter**: EN & ZH Acc **98.75%** (F1 / UAR **98.96%**) · **Fault Location**: EN & ZH Acc **100.00%** (F1 / UAR **100.00%**) |
| Shared checkpoint | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) |

- Evaluation script: [`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- Public raw training slice: [`samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
## v0.4.0 Extension: 2D Spatiotemporal Fluid PDEs (`pde-well`)

In `v0.4.0`, this modality group expands to **2D spatiotemporal fluid dynamics PDE fields** via **The Well `turbulent_radiative_layer_2D`** (`the-well-trl2d-tcool-v1`). Frozen **Poseidon-B** spatiotemporal tokens (`[65, 768]`) paired with a 9-class calibrated cooling-time readout (`side.npy`) reach **Macro-F1 = 74.11%** and **`log10` MAE = 0.0672**.

- Checkpoint specification: [The Well 2D PDE task reference](/docs/tasks/pde-well/)
- Public training slice: [`samples/pde/pde-well/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/pde/pde-well)
