---
title: Tasks
description: Released projectors with their metrics, scores, and checkpoint files.
weight: 20
icon: fa-solid fa-table
---

Scores come from generated answers using selected task-specific checkpoints. Each checkpoint corresponds to its own task and input representation. For modality backgrounds, common public datasets, and visual demos organized by scientific domain, visit [Modalities](/modalities/); this page serves as the per-checkpoint technical parameter index.

| Benchmark / task | Metric ↑ | Score | Checkpoint | EvalKit |
|---|---|---:|---|---|
| [JARVIS-DFT](/docs/tasks/cif-jarvis/)<br>Formation energy | MAD/MAE | **15.03** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) | [`llm4mat-jarvis`](/docs/guides/evaluation/#datasets) |
| [MPBind](/docs/tasks/protein-seq-mpbind/)<br>PPI interface sites | Per-protein F1 (%) | **61.12** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) | [`mpbind-ba1`](/docs/guides/evaluation/#datasets) |
| [QM9S](/docs/tasks/spectra-qm9s/)<br>Molecular structure identification | Acc@1 (%) | **49.75** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) | [`qm9s-allspectra`](/docs/guides/evaluation/#datasets) |
| [SciTS PHU01](/docs/tasks/ecg-phu01/)<br>ECG classification | Macro-F1 (%) | **71.53** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) | [`scits-phu01`](/docs/guides/evaluation/#datasets) |
| [GUE splice](/docs/tasks/dna-splice/)<br>Splice-site classification | MCC (%) | **87.87** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) | [`gue-splice`](/docs/guides/evaluation/#datasets) |
| [SciTS NEU06](/docs/tasks/eeg-neu06/)<br>Sleep staging | Macro-F1 (%) | **72.01** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) | [`scits-neu06`](/docs/guides/evaluation/#datasets) |
| [BEACON ncRNA](/docs/tasks/rna-ncrna/)<br>RNA family classification | Accuracy (%) | **97.35** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) | [`beacon-ncrna`](/docs/guides/evaluation/#datasets) |
| [SimXRD OL](/docs/tasks/xrd-simxrd/)<br>Crystal-system classification | Accuracy (%) | **63.60** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) | [`simxrd-ol`](/docs/guides/evaluation/#datasets) |
| [ATOM3D PSR](/docs/tasks/protein-struct-psr/)<br>Protein structure ranking | Spearman (%) | **35.36** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) | [`atom3d-psr`](/docs/guides/evaluation/#datasets) |
| [hPancreas](/docs/tasks/sc-rna-hpancreas/)<br>Single-cell annotation | Macro-F1 (%) | **79.73** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) | [`hpancreas`](/docs/guides/evaluation/#datasets) |
| [SciTS Unified (20+1 sets)](/docs/tasks/timeseries-scits/)<br>Astronomy · Seismic · Weather · Bioacoustics · Radar · Vibration · ECG/EEG | EN / ZH Avg Acc (%) | **82.77 / 79.70** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) | [`eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py) · CWRU **98.75 / 100.00** |

> [!IMPORTANT] Metrics differ across rows
> **MAD/MAE is a ratio where higher is better.** MPBind uses the assembly-1 reconstructed evaluation set and mean per-protein F1; PSR uses mean Spearman. `SciTS Unified` is a single jointly trained pure-raw encoder + projector checkpoint evaluated across 20 bilingual benchmarks plus CWRU bearing fault diagnosis; the other 10 rows are task-specific checkpoints.

Each task page lists the scientific encoder, the expected scientific input, and the training step. The [HF model card](https://huggingface.co/internlm/Sage-SciPerception#released-projectors) and each checkpoint's configuration identify the released components.
