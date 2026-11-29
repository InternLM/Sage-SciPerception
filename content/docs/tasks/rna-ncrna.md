---
title: RNA family classification (BEACON ncRNA)
linkTitle: rna/ncrna
description: BEACON ncRNA · RNA family classification
weight: 70
---

![RNA family classification (BEACON ncRNA)](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/rna-iterations-en.gif)

A task-specific projector maps this task's scientific representation into the language model's embedding space.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/rna/ncrna` |
| Scientific encoder | RNA-FM plus a task-adapted RiNALMo ensemble readout |
| Scientific input | A 640-dim RNA-FM state per nucleotide and a 13-dim side input. |
| Metric | Accuracy (%) |
| Score | **97.35** |
| Training step | 200 |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) · [Configuration](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/rna/ncrna/config.json) |

The adapted scientific weights for this task are not included in the release.

> [!NOTE]
> The checkpoint's `config.json` declares the architecture, output dimension, scientific inputs, prompt, backbone revision, and training step.
