---
title: Splice-site classification (GUE splice)
linkTitle: dna/splice
description: GUE splice · Splice-site classification
weight: 50
---

A task-specific projector maps this task's scientific representation into the language model's embedding space.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/dna/splice` |
| Scientific encoder | A task-adapted DNABERT-2 |
| Scientific input | One 3-dim probability readout. |
| Metric | MCC (%) |
| Score | **87.87** |
| Training step | 50 |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) · [Configuration](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/dna/splice/config.json) |

The adapted scientific weights for this task are not included in the release.

> [!NOTE]
> The checkpoint's `config.json` declares the architecture, output dimension, scientific inputs, prompt, backbone revision, and training step.
