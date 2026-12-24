---
title: "Sage-SciPerception v0.4.0: 33 Scientific Modalities and Unified Synergistic Projectors"
description: Scaling scientific perception to 33 modalities, 50 benchmarks, 31 public checkpoints, cross-instrument molecular elucidation, and adaptive multi-modal projection.
date: 2026-12-25
authors: [internlm]
images:
  - https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/branding/sage-sciprojector-hero-titled.png
linkTitle: Release v0.4.0
icon: fa-solid fa-rocket
---

Sage-SciPerception {{% stat "version" %}} expands the open scientific perception suite to **{{% stat "modalities" %}} scientific modalities**, **{{% stat "benchmarks" %}} benchmarks**, **29 registered EvalKit protocols**, and **{{% stat "checkpoints" %}} public checkpoints** for `GLM-5.3-Flash-BF16`—all shipped with zero-leakage frozen evaluation splits and runnable two-row training samples.

## What changed since v0.1.0 {#highlights}

- **Twelve new frontier modalities**: wearable IMU sensors (`sensor-pamap2`), 3D volumetric CT (`med3d-ct`), materials SEM (`em-uhcsdb`), high-energy particle jets (`hep-jetclass`), whole-slide histopathology (`wsi-pathology`), bioacoustic spectrograms (`audio-beans`), multispectral satellite Earth observation (`eo-eurosat`), 3D catalyst surfaces (`cat-oc20`), live-cell microscopy video (`video-livecell`), 2D turbulent fluid PDE video (`pde-well`), epigenomics chromatin states (`epi-encode`), and resting-state fMRI (`neuro-fmri`).
- **Multi-spectra molecular elucidation & RLVR verifier**: cross-instrument alignment (`mol-multispectra`) with both with-side and readout-free (`mol-multispectra-noside`) projectors plus an RDKit physics verifier for de novo molecular structure scoring.
- **Unified `SynergisticProjector` (`kind: "synergistic"`)**: shared-plus-specific adaptive gated routing with temperature mixture scheduling (`trainkit.mixture`) and transfer/interference diagnostics (`evalkit.transfer`), validated across biological cross-modal transfer and `N=1→20` multi-modality scaling ablations.
- **Unified `scip` CLI & community scorecards**: `pip install scipkit` provides `scip download`, `scip eval`, `scip train`, `scip doctor`, and `scip scorecard` across all 29 frozen EvalKit tasks.

## Explore the release {#explore}

- Read the full [v0.4.0 release notes](/release/0.4.0/) for per-task scores, encoder specs, and pinned snapshots.
- Browse all [modalities](/modalities/) and [task specifications](/docs/tasks/).
- Start with the [CPU quickstart](/book/02-quickstart-cpu/) or the [end-to-end evaluation guide](/docs/guides/evaluation/).
