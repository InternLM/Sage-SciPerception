---
title: Protein interface sites (MPBind)
linkTitle: protein-seq/mpbind
description: MPBind · PPI interface sites
weight: 20
---

![Protein interface sites (MPBind)](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/protein-en.gif)

A task-specific projector maps this task's scientific representation into the language model's embedding space.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/protein-seq/mpbind` |
| Scientific encoder | ESM-2 states plus a task-adapted ESMC readout |
| Scientific input | A 1,280-dim state per residue, 2-dim side features, and residue counts. |
| Metric | Per-protein F1 (%) |
| Score | **61.12** |
| Training step | 100 |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) · [Configuration](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/protein-seq/mpbind/config.json) |

The score uses the assembly-1 reconstructed evaluation set and mean per-protein F1. The adapted scientific weights for this task are not included in the release.

> [!NOTE]
> The checkpoint's `config.json` declares the architecture, output dimension, scientific inputs, prompt, backbone revision, and training step.
