---
title: Bioacoustics & Audio Spectrograms
linkTitle: Bioacoustics
description: Wildlife vocalization and acoustic ecology classification supported by the unified SciTS checkpoint.
weight: 50
url: /modalities/bioacoustics/
---

## Overview

Bioacoustic recordings capture species-specific vocalizations across primates, birds, amphibians, and marine wildlife. Automated passive acoustic monitoring relies on recognizing fine-grained call syllables and spectral-temporal envelopes directly from raw field audio waveforms.

Sage-SciPerception encodes raw bioacoustic waveforms online via the jointly trained **TimeSeriesEncoder** and projects them into GLM-5.3-Flash through `glm-5.3-flash/timeseries/scits`.

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **MarmAudio** | Marmoset vocalization classification across call types | Evaluated in `timeseries/scits` (900 test samples, EN & ZH) |
| **iNaturalist Bioacoustics** | Multi-species wildlife animal sound classification | Evaluated in `timeseries/scits` (2,474 test samples, EN & ZH) |
| **Powdermill** | Field avian acoustic species classification | Evaluated in `timeseries/scits` (1,602 test samples, EN & ZH) |

## Sage-SciPerception capabilities & results

| Dimension | Details |
| --- | --- |
| Supported tasks | **Primate vocalization, avian sound, and multi-species bioacoustic classification** |
| Benchmark results (`hf-6130`) | **MarmAudio**: EN Acc **97.44%** (F1 97.45%) / ZH **97.78%** · **iNaturalist**: EN Acc **88.92%** / ZH **88.64%** · **Powdermill**: EN Acc **66.79%** / ZH **66.04%** |
| Shared checkpoint | [`glm-5.3-flash/timeseries/scits`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) |

- Evaluation script: [`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py)
- Public raw training slice: [`samples/timeseries/scits/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)
## v0.4.0 Extension: 2D Bioacoustic Spectrograms (`audio-beans`)

In `v0.4.0`, alongside raw acoustic waveforms in `timeseries/scits`, this group adds **2D bioacoustic spectrogram multi-label classification** via **BEANS ENAbirds** (`beans-enabirds-v1`). Frozen **AST** (`MIT/ast-finetuned-audioset-10-10-0.4593`) spectrogram tokens (`[65, 768]`) + 33-dim calibrated multi-label readout (`side.npy`) reach **Macro-F1 = 33.54%** and **Sample-F1 = 66.39%**.

- Checkpoint specification: [BEANS ENAbirds task reference](/docs/tasks/audio-beans/)
- Public training slice: [`samples/audio/audio-beans/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/audio/audio-beans)
