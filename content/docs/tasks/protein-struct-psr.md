---
title: Protein structure ranking (ATOM3D PSR)
linkTitle: protein-struct/psr
description: ATOM3D PSR · Protein structure ranking
weight: 90
---

A task-specific projector maps this task's scientific representation into the language model's embedding space.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/protein-struct/psr` |
| Scientific encoder | ProteinMPNN v48-020 |
| Scientific input | A 384-dim state per residue or bin: three encoder layers concatenated, then at most 256 contiguous mean bins. |
| Metric | Spearman (%) |
| Score | **35.36** |
| Training step | 200 |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) · [Configuration](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/protein-struct/psr/config.json) |

The score is a mean Spearman correlation.

> [!NOTE]
> The checkpoint's `config.json` declares the architecture, output dimension, scientific inputs, prompt, backbone revision, and training step.
