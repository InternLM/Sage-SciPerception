# Tasks

> Released projectors with their metrics, scores, and checkpoint files.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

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
| [hPancreas](/docs/tasks/sc-rna-hpancreas/)<br>Single-cell annotation | Macro-F1 (%) | **79.73** | [Files](https://huggingface.co/yuhangzang/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) | [`hpancreas`](/docs/guides/evaluation/#datasets) |

> [!IMPORTANT] Metrics differ across rows
> **MAD/MAE is a ratio where higher is better.** MPBind uses the assembly-1 reconstructed evaluation set and mean per-protein F1; PSR uses mean Spearman. While the `internlm` organization HF PRO LFS quota is pending renewal, `sc-rna/hpancreas` and `encoders/sc-rna/hpancreas/` are mirrored at [`yuhangzang/Sage-SciPerception`](https://huggingface.co/yuhangzang/Sage-SciPerception). These scores do not describe a jointly trained model.

Each task page lists the scientific encoder, the expected scientific input, and the training step. The [HF model card](https://huggingface.co/internlm/Sage-SciPerception#released-projectors) and each checkpoint's configuration identify the released components.

---

Section pages:

- [cif/jarvis (JARVIS-DFT)](/Sage-SciPerception/docs/tasks/cif-jarvis/): Checkpoint interface and evaluation parameters for glm-5.3-flash/cif/jarvis.
- [protein-seq/mpbind (MPBind)](/Sage-SciPerception/docs/tasks/protein-seq-mpbind/): Checkpoint interface and evaluation parameters for glm-5.3-flash/protein-seq/mpbind.
- [spectra/qm9s (QM9S)](/Sage-SciPerception/docs/tasks/spectra-qm9s/): Checkpoint interface and evaluation parameters for glm-5.3-flash/spectra/qm9s.
- [ecg/phu01 (SciTS PHU01)](/Sage-SciPerception/docs/tasks/ecg-phu01/): Checkpoint interface and evaluation parameters for glm-5.3-flash/ecg/phu01.
- [dna/splice (GUE splice)](/Sage-SciPerception/docs/tasks/dna-splice/): Checkpoint interface and evaluation parameters for glm-5.3-flash/dna/splice.
- [eeg/neu06 (SciTS NEU06)](/Sage-SciPerception/docs/tasks/eeg-neu06/): Checkpoint interface and evaluation parameters for glm-5.3-flash/eeg/neu06.
- [rna/ncrna (BEACON ncRNA)](/Sage-SciPerception/docs/tasks/rna-ncrna/): Checkpoint interface and evaluation parameters for glm-5.3-flash/rna/ncrna.
- [xrd/simxrd (SimXRD OL)](/Sage-SciPerception/docs/tasks/xrd-simxrd/): Checkpoint interface and evaluation parameters for glm-5.3-flash/xrd/simxrd.
- [protein-struct/psr (ATOM3D PSR)](/Sage-SciPerception/docs/tasks/protein-struct-psr/): Checkpoint interface and evaluation parameters for glm-5.3-flash/protein-struct/psr.
- [sc-rna/hpancreas (hPancreas Cell Annotation)](/Sage-SciPerception/docs/tasks/sc-rna-hpancreas/): Checkpoint interface and evaluation parameters for glm-5.3-flash/sc-rna/hpancreas.
