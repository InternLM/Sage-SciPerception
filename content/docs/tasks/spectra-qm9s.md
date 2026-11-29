---
title: Molecular structure identification (QM9S)
linkTitle: spectra/qm9s
description: QM9S · Molecular structure identification
weight: 30
---

![Molecular structure identification (QM9S)](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/spectra-en.gif)

A task-specific projector maps this task's scientific representation into the language model's embedding space.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/spectra/qm9s` |
| Scientific encoder | A DiffSpectra-style `log10(x + 1)` transform with patch geometry |
| Scientific input | 50-dim spectral patches, their positions, and a 3-way spectrum-type index for IR, Raman and UV–Vis. |
| Metric | Acc@1 (%) |
| Score | **49.75** |
| Training step | 8037 |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) · [Configuration](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/spectra/qm9s/config.json) |



> [!NOTE]
> The checkpoint's `config.json` declares the architecture, output dimension, scientific inputs, prompt, backbone revision, and training step.
