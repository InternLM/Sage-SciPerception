---
title: Radar & Particle Physics Jets
linkTitle: Radar Signals
description: Radar echo segment and modulation waveform classification supported by the unified SciTS checkpoint.
weight: 10
url: /modalities/radar/
---

## Overview

Radar receivers capture high-frequency electromagnetic echoes and modulated waveforms used in remote sensing, target tracking, and communications sensing. Distinguishing echo segments and waveform modulation schemes directly from raw time-domain signals avoids hand-crafted spectrogram pipelines.

Sage-SciPerception processes raw radar waveforms through the jointly trained **TimeSeriesEncoder** and unified `glm-5.3-flash/timeseries/scits` projector.

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **RadSeg** | Radar echo segment classification benchmark | Evaluated in `timeseries/scits` (963 test samples, EN & ZH) |
| **RadarCom** | Radar modulation and signal-type classification benchmark | Evaluated in `timeseries/scits` (1,280 test samples, EN & ZH) |

## Sage-SciPerception capabilities & results

| Dimension | Details |
| --- | --- |
| Supported tasks | **Radar echo segment classification** (`RadSeg`) & **radar signal classification** (`RadarCom`) |
| Benchmark results (`hf-6130`) | **RadSeg**: EN Acc **95.12%** (F1 88.62%, UAR 95.12%) / ZH **95.12%** · **RadarCom**: EN Acc **59.84%** (F1 62.66%) / ZH **58.20%** |
| Shared checkpoint | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) |

- Evaluation script: [`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- Public raw training slice: [`samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
## v0.4.0 Extension: High-Energy Physics Particle Jets (`hep-jetclass`)

In `v0.4.0`, this modality group expands to **LHC high-energy particle jet point clouds** via **CERN JetClass-II** (`jetclass2-10class-v1`). Variable-length 128-dim tokens from frozen **ParT** (`ParT_full.pt`, `[<=128, 128]`) paired with a 10-class calibrated jet readout (`side.npy`) reach **Macro-F1 = 66.97%** and **Accuracy = 66.92%**.

- Checkpoint specification: [CERN JetClass-II task reference](/docs/tasks/hep-jetclass/)
- Public training slice: [`samples/hep/hep-jetclass/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/hep/hep-jetclass)
