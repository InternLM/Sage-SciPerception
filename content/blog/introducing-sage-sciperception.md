---
title: Introducing Sage-SciPerception
description: Nine task-specific projectors connect scientific data to a frozen language model.
date: 2026-11-06
authors: [internlm]
images:
  - https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/branding/sage-sciprojector-hero-titled.png
linkTitle: Introducing v0.1.0
icon: fa-solid fa-bullhorn
---


Sage-SciPerception v0.1.0 releases nine task-specific projector checkpoints for GLM-5.3-Flash, their configuration files, and public loading and crystal inference code. Each projector receives features from a scientific encoder or preprocessing pipeline and maps them into the language model's input space. The same serving interface can carry features from crystals, spectra, biological sequences, and biosignals.

The [Sage S2.1 Flash Technical Report](https://huggingface.co/papers/2611.21072) describes the broader approach, in which modality-specific projectors bring scientific representations into the input space of a shared backbone. The checkpoints here are separate task-specific components paired with the GLM-5.3-Flash revisions in their configuration files.

## Published v0.1.0 results {#published-results}

| Benchmark | Metric | Published score |
| --- | --- | ---: |
| [JARVIS-DFT](/docs/tasks/cif-jarvis/) | MAD/MAE | 15.03 |
| [MPBind](/docs/tasks/protein-seq-mpbind/) | Per-protein F1 (%) | 61.12 |
| [QM9S](/docs/tasks/spectra-qm9s/) | Acc@1 (%) | 49.75 |
| [SciTS PHU01](/docs/tasks/ecg-phu01/) | Macro-F1 (%) | 71.53 |
| [GUE splice](/docs/tasks/dna-splice/) | MCC (%) | 87.87 |
| [SciTS NEU06](/docs/tasks/eeg-neu06/) | Macro-F1 (%) | 72.01 |
| [BEACON ncRNA](/docs/tasks/rna-ncrna/) | Accuracy (%) | 97.35 |
| [SimXRD OL](/docs/tasks/xrd-simxrd/) | Accuracy (%) | 63.60 |
| [ATOM3D PSR](/docs/tasks/protein-struct-psr/) | Spearman (%) | 35.36 |

Scores are from generated answers using the selected checkpoint for each task. JARVIS uses MAD/MAE, where higher is better. MPBind reports mean per-protein F1 on the assembly-1 reconstructed evaluation set. PSR reports mean Spearman.

## Four public showcases

### Three spectra to a molecular structure

IR, Raman, and UV–Vis spectra feed a replay of the analysis and predicted structure.

![Three spectra, streamed analysis, and a recorded structure prediction](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/spectra-en.gif)

### Protein interface sites

The demo shows positions in a protein sequence alongside reference annotations for individual residues.

![Protein sequence positions and residue-level interface annotations](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/protein-en.gif)

### Crystal structure and formation energy

The crystal demo pairs atomic geometry with a reference formation energy.

![Crystal geometry and reference formation energy](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/crystal-en.gif)

### RNA interface refinement

The replay shows revisions to an RNA integration design guided by experimental feedback.

![RNA interface revisions and experimental feedback](https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/rna-iterations-en.gif)

The [release entry](/release/0.1.0/) identifies the code tag and pinned weight snapshot. The [tutorial](/book/) starts with checkpoint anatomy and a CPU forward pass.
