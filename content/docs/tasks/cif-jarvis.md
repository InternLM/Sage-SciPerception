---
title: Crystal formation energy (JARVIS-DFT)
linkTitle: cif/jarvis
description: JARVIS-DFT · Formation energy prediction
weight: 10
---

![Crystal formation energy (JARVIS-DFT)](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/crystal-en.gif)

A task-specific projector maps this task's scientific representation into the language model's embedding space.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/cif/jarvis` |
| Scientific encoder | CHGNet 0.3.0 |
| Scientific input | A 64-dim state per atom, plus per-atom position indices. The repository example reads a tensor of shape `[num_atoms, 64]` in atom order. |
| Metric | MAD/MAE, higher is better |
| Score | **15.03** |
| Training step | 2822 |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) · [Configuration](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/cif/jarvis/config.json) |

This is the task used in the [Get started](/docs/start/) check and in the [vLLM crystal example](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_cif.py). Its projector has 4,314,304 parameters and an output dimension of 4096.

> [!NOTE]
> The checkpoint's `config.json` declares the architecture, output dimension, scientific inputs, prompt, backbone revision, and training step.
