---
title: Sleep staging (SciTS NEU06)
linkTitle: eeg/neu06
description: SciTS NEU06 · Sleep staging
weight: 60
---

A task-specific projector maps this task's scientific representation into the language model's embedding space.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/eeg/neu06` |
| Scientific encoder | REVE-base, with position and tail-window handling declared in the configuration |
| Scientific input | 512-dim patch states with matching electrode and time positions. |
| Metric | Macro-F1 (%) |
| Score | **72.01** |
| Training step | 4688 |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) · [Configuration](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/eeg/neu06/config.json) |

This is the first task with a published end-to-end guide: see [Evaluation](/docs/guides/evaluation/) and the [NEU06 example](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/README.md), which also covers feature extraction from raw EEG; EvalKit now registers all nine published tasks. It is also the first [TrainKit](/docs/guides/training/) recipe; TrainKit now trains every published projector modality.

> [!NOTE]
> The checkpoint's `config.json` declares the architecture, output dimension, scientific inputs, prompt, backbone revision, and training step.
