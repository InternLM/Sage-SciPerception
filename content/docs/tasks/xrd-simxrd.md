---
title: Crystal-system classification (SimXRD OL)
linkTitle: xrd/simxrd
description: SimXRD OL · Crystal-system classification
weight: 80
---

A task-specific projector maps this task's scientific representation into the language model's embedding space.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/xrd/simxrd` |
| Scientific encoder | A legacy XRD CNN |
| Scientific input | 110 convolutional states of 512 dimensions each, from a normalized 3,501-point square-root input pipeline. |
| Metric | Accuracy (%) |
| Score | **63.60** |
| Training step | 500 |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) · [Configuration](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/xrd/simxrd/config.json) |



> [!NOTE]
> The checkpoint's `config.json` declares the architecture, output dimension, scientific inputs, prompt, backbone revision, and training step.
