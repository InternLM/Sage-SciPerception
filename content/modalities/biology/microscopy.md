---
title: Microscopy, Video & Pathology
linkTitle: Microscopy
description: Multi-channel fluorescence cell imaging, frozen OpenPhenom representations, and BBBC021 MoA classification.
weight: 85
url: /modalities/microscopy/
---

## Overview

Multi-channel fluorescence microscopy (Cell Painting) captures subcellular morphology across stained organelles (DNA/DAPI, F-actin, B-tubulin) to identify compound Mechanisms of Action (MoA) directly from cellular phenotypes.

For `microscopy/micro-bbbc021`, Sage-SciPerception extracts 52 multi-scale 384-dim **OpenPhenom** (`vit_small_patch16_256`) tokens per field of view (1 global view + 4×4 native-resolution tiles across 3 channels) alongside calibrated 12-class MoA side probabilities, projected into `GLM-5.3-Flash-BF16` (`hf-776`).

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **Broad BBBC021 v1** | 3-channel 16-bit fluorescence microscopy of MCF-7 cells across 12 compound Mechanism-of-Action classes | `micro-bbbc021` (`bbbc021-moa-v1`, 392 frozen FOVs across 12 unseen compounds and 19 unseen plates) |

## Sage-SciPerception capabilities & results

| Method | 12-Class Macro-F1 (%) ↑ | Accuracy (%) ↑ | Checkpoint & files |
| --- | ---: | ---: | --- |
| `GLM-5.3-Flash-BF16` descriptor text baseline | 4.57 | 10.20 | — |
| **OpenPhenom Projector (`hf-776`) → GLM-5.3-Flash** | **65.33** | **68.62** | [HF projector](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021) · [Example](https://github.com/InternLM/Sage-SciPerception/tree/main/examples/micro_bbbc021) |
## v0.4.0 Extensions: Live-Cell Microscopy Video (`video-livecell`) & WSI Histopathology (`wsi-pathology`)

In `v0.4.0`, this modality group expands to **live-cell time-lapse microscopy video** and **whole-slide histopathology**:

- **Live-Cell Microscopy Video (`video-livecell`, `livecell-timelapse-v1`)**: Frozen **V-JEPA 2** dual-scale tubelet tokens (`[40, 1024]`) + 8-cell-line calibrated readout (`side.npy`) reach **Macro-F1 = 100.00%** / **Accuracy = 100.00%**. See [LIVECell Video task reference](/docs/tasks/video-livecell/) and [`samples/video/video-livecell/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/video/video-livecell).
- **Whole-Slide Histopathology (`wsi-pathology`, `pcam-camelyon16-v1`)**: Frozen **Phikon ViT-B/16** H&E patch tokens (`[22, 768]`) + 2-class calibrated metastasis readout (`side.npy`) reach **Macro-F1 = 90.77%** / **Accuracy = 90.82%**. See [PatchCamelyon WSI task reference](/docs/tasks/wsi-pathology/) and [`samples/wsi/wsi-pathology/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/wsi/wsi-pathology).
