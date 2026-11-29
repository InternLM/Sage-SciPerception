---
title: ECG classification (SciTS PHU01)
linkTitle: ecg/phu01
description: SciTS PHU01 · ECG classification
weight: 40
---

A task-specific projector maps this task's scientific representation into the language model's embedding space.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/ecg/phu01` |
| Scientific encoder | An ECG encoder and cache pipeline; the component index names no encoder version |
| Scientific input | 768-dim cached position features. |
| Metric | Macro-F1 (%) |
| Score | **71.53** |
| Training step | 1068 |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) · [Configuration](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/ecg/phu01/config.json) |

The feature extraction runner for this task is not included in the release.

> [!NOTE]
> The checkpoint's `config.json` declares the architecture, output dimension, scientific inputs, prompt, backbone revision, and training step.
