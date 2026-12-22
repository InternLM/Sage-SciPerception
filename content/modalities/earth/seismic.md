---
title: Seismology
linkTitle: Seismology
description: Three-component earthquake waveform detection supported by the unified SciTS checkpoint.
weight: 20
url: /modalities/seismic/
---

## Overview

Seismic stations record three-component ground motion (East-West, North-South, and Vertical) continuously at high sampling rates. Distinguishing local earthquakes from ambient cultural or tectonic noise—and pinpointing P-wave/S-wave arrivals—requires capturing multi-component waveform morphology across wide dynamic ranges.

Sage-SciPerception processes raw multi-channel seismic waveforms directly through the jointly trained **TimeSeriesEncoder** and unified `glm-5.3-flash/timeseries/scits` projector.

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **STEAD** | Stanford Earthquake Dataset containing 3-component local earthquake and noise waveforms with phase arrival annotations | Evaluated in `timeseries/scits` (2,048 test samples, EN & ZH) |

## Sage-SciPerception capabilities & results

| Dimension | Details |
| --- | --- |
| Supported task | **Earthquake event detection & arrival localization** (`STEAD`) |
| Benchmark result (`hf-6130`) | **STEAD**: EN Acc **99.90%** (F1 99.90%, MRE 0.81, MedRE 0.16) / ZH Acc **99.85%** (F1 99.85%, MedRE 0.17) |
| Shared checkpoint | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) |

- Evaluation script: [`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- Public raw training slice: [`samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
