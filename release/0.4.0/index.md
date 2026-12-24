# Sage-SciPerception v0.4.0

> Unified cross-modal representation, flagship multi-spectra molecular RLVR, biological transfer & 6-axis scaling ablations, plus 12 new frontier scientific modalities (33 modalities / 50 benchmarks / 31 checkpoints).

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

**v0\.4\.0 · 2026-12-24**
- [View release](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.4.0)
- [Source · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.4.0.tar.gz)
- [Source · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.4.0.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.4.0` completes the entire **18-issue `v0.4.0` roadmap** (`scipkit==0.4.0`), expanding Sage-SciPerception to **33 representation modalities across 19 disciplines, 50 benchmarks, and 31 released `GLM-5.3-Flash-BF16` projector checkpoints** alongside unified multi-modal synergistic architecture and mechanism science.

## Unified Cross-Modal Representation & Mechanism

- **Synergistic Multi-Modality Projector (`#20`, `#23`)**: Unified `kind="synergistic"` projector plugin (`trainkit.modalities.synergistic`) with shared trunk + modality retention + convex `AdaptiveGate` + `pair_group_id` fusion, paired with `trainkit.mixture` temperature/gradient diagnostics and `evalkit.transfer` standardized delta reporting.
- **Flagship Multi-Spectra Molecular Alignment & RLVR (`#21`, `mol-multispectra`)**: 27,271 unique molecules across 3D/IR/Raman/UV/NMR/MS-MS (0 Murcko scaffold overlap) showing monotonic multi-instrument Tanimoto gains (**0.2083 → 0.2443 → 0.2490** vs text `0.1692`), readout-free `no-side` (**0.2618** Tanimoto), and 2-round RDKit Forward-Physics Verifier refinement (**7.08%** InChIKey14@1 / **72.92%** Formula Valid / **0.2790** Tanimoto; **23.53%** on 4-modality intersection).
- **Biological Cross-Modal Transfer & Readout-Free Ablation (`#22`)**: Removing `side.npy` improves cellular tasks (`hpancreas` **81.06%** Macro-F1 / joint **97.27%** Acc; `micro-bbbc021` **68.29%** Macro-F1), while dense residue-level `mpbind-ba1` confirms `+17.44 pp` readout dependency; `pair_group_id` fusion improves both cell (`38.28% → 41.41%` joint exact) and protein (`83.59% → 97.66%` valid, `17.15% → 55.66%` PPI F1) cross-view reasoning.
- **6-Axis Mechanism & `N=1→20` Scaling Protocol (`#24`)**: `AdaptiveGate` prevents catastrophic `-57.3 pp` minority collapse (`micro-bbbc021` **58.61% vs 1.29%**, `weather-era5` **69.61% > Gate 1 67.75% vs 36.78%**), separates raw-dominant / hybrid / readout-essential `side.npy` regimes, and verifier-guided iterative refinement beats greedy `K=1` across all 4 domains (up to **2.31×** on joint `msms`).

## 12 New Frontier Scientific Modalities (`#25`–`#36`)

- **Live-Cell Microscopy Video (`video/video-livecell`)**: Frozen `V-JEPA 2` → **100.00% Macro-F1 / 100.00% Acc** on 1,008 unseen-well LIVECell clips (+91.75 pp vs text).
- **2D Spatiotemporal Fluid PDEs (`pde/pde-well`)**: Frozen `Poseidon-B` → **74.11% Macro-F1 / 0.0672 `log10` MAE** on 855 unseen The Well trajectories (beating Gate 1 `73.19%`).
- **2D Bioacoustic Spectrograms (`audio/audio-beans`)**: Frozen `AST` → **33.54% Macro-F1 / 66.39% Sample-F1** on 2,250 recording-disjoint BEANS ENAbirds windows.
- **Wearable IMU Sensors (`sensor/sensor-pamap2`)**: Frozen `MOMENT-1-base` → **88.32% Macro-F1 / 90.93% Acc** on 1,003 unseen-subject PAMAP2 windows (beating Gate 1 `87.98%`).
- **3D Volumetric CT (`med3d/med3d-ct`)**: Frozen `M3D-CLIP` → **90.05% Macro-F1 / 89.34% Acc** on 610 OrganMNIST3D CT volumes.
- **Multispectral Satellite EO (`eo/eo-eurosat`)**: Frozen `Clay v1.5` → **94.69% Macro-F1 / 96.41% Acc** on 5,400 longitude-disjoint 13-band EuroSAT tiles (beating Gate 1 `94.41%`).
- **Materials SEM Microscopy (`em/em-uhcsdb`)**: Frozen `DINOv2-base` → **61.38% Macro-F1 / 81.39% Acc** on 231 specimen-disjoint UHCSDB steel micrographs.
- **Epigenomics Chromatin Tracks (`epi/epi-encode`)**: Frozen `Enformer` → **62.63% Macro-F1 / 62.76% Acc** on 1,936 `chr8/chr9` ENCODE K562 loci.
- **3D Catalyst-Adsorbate Surfaces (`catalysis/cat-oc20`)**: Frozen `EquiformerV2-31M` → **2.60 MAD/MAE / 0.6283 eV MAE** on 2,000 OOD OC20 slabs (3.26× text).
- **HEP Particle Jet Point Clouds (`hep/hep-jetclass`)**: Frozen `ParT` → **66.97% Macro-F1 / 66.92% Acc** on 2,500 shard-disjoint JetClass-II jets.
- **Whole-Slide Histopathology (`wsi/wsi-pathology`)**: Frozen `Phikon` → **90.77% Macro-F1 / 90.82% Acc** on 2,048 WSI-disjoint PatchCamelyon patches.
- **Resting-State fMRI Connectomics (`neuro/neuro-fmri`)**: Frozen `BrainLM-111M` → **55.94% Macro-F1 / 57.98% Acc** on 307 subject-disjoint ABIDE-I CC400 subjects.
- **62-row training sample dataset**: Expanded [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training) to all **31** 2-row slices (`samples/overview.jsonl` = **62 rows**).
