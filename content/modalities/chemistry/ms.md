---
title: Tandem Mass Spectrometry (MS/MS)
linkTitle: Mass Spectrometry
description: Tandem mass spectra (MS/MS), frozen DreaMS peak representations, and MassSpecGym isomer retrieval.
weight: 40
url: /modalities/ms/
---

## Overview

Tandem mass spectrometry (MS/MS) fragments ionized molecules into mass-to-charge (`m/z`) peak patterns that act as structural fingerprints for untargeted metabolomics and small-molecule discovery.

For `msms/msms-massspecgym`, Sage-SciPerception encodes variable-length MS/MS peak lists with frozen self-supervised **DreaMS SSL** (`[<=65, 1024]` peak tokens) plus a calibrated 8-choice CSI:FingerID-style readout (`encoders/msms/msms-massspecgym/`), projected into `GLM-5.3-Flash-BF16` (`hf-3198`).

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **MassSpecGym** | Official MCES-disjoint benchmark of real tandem mass spectra with 2D-canonicalized isomeric retrieval candidates | `msms-massspecgym` (`massspecgym-v1`, 2,819 frozen MCES-holdout test molecules) |

## Sage-SciPerception capabilities & results

| Method | Acc@1 (%) ↑ | Macro-F1 (%) ↑ | Checkpoint & files |
| --- | ---: | ---: | --- |
| `GLM-5.3-Flash-BF16` peak-list text baseline | 12.06 | 15.22 | — |
| Frozen DreaMS SSL + readout (Gate 1) | 35.93 | 35.93 | [HF readout](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/msms/msms-massspecgym) |
| **DreaMS Projector (`hf-3198`) → GLM-5.3-Flash** | **36.08** | **36.09** | [HF projector](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/msms/msms-massspecgym) · [Example](https://github.com/InternLM/Sage-SciPerception/tree/main/examples/msms_massspecgym) |
