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
| [hPancreas](/docs/tasks/sc-rna-hpancreas/)<br>Single-cell annotation | Macro-F1 (%) | **79.73** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) | [`hpancreas`](/docs/guides/evaluation/#datasets) |
| [SciTS Unified (20+1 sets)](/docs/tasks/timeseries-scits/)<br>Astronomy · Seismic · Weather · Bioacoustics · Radar · Vibration · ECG/EEG | EN / ZH Avg Acc (%) | **82.77 / 79.70** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) | [`eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py) · CWRU **98.75 / 100.00** |
| [BBBC021](/docs/tasks/micro-bbbc021/)<br>Fluorescence microscopy MoA | Macro-F1 (%) | **65.33** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021) | [`micro-bbbc021`](/docs/guides/evaluation/#datasets) |
| [DESI EDR SV3](/docs/tasks/astro-desi/)<br>Optical spectrum redshift | MAD/MAE | **19.94** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/astro-spectra/astro-desi) | [`astro-desi`](/docs/guides/evaluation/#datasets) |
| [QM9 3D](/docs/tasks/mol3d-qm9/)<br>3D molecular HOMO-LUMO gap | MAD/MAE | **8.58** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9) | [`mol3d-qm9`](/docs/guides/evaluation/#datasets) |
| [Alberts 1H/13C NMR](/docs/tasks/nmr-elucidation/)<br>NMR structure elucidation | Acc@1 (%) | **56.75** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/nmr/nmr-elucidation) | [`nmr-elucidation`](/docs/guides/evaluation/#datasets) |
| [WeatherBench2 ERA5](/docs/tasks/weather-era5/)<br>3D synoptic regime forecast | Macro-F1 (%) | **71.11** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/weather/weather-era5) | [`weather-era5`](/docs/guides/evaluation/#datasets) |
| [MassSpecGym MS/MS](/docs/tasks/msms-massspecgym/)<br>Tandem mass spec retrieval | Acc@1 (%) | **36.08** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/msms/msms-massspecgym) | [`msms-massspecgym`](/docs/guides/evaluation/#datasets) |
| [PAMAP2 100 Hz IMU](/docs/tasks/sensor-pamap2/)<br>Wearable sensor HAR (`MOMENT-1-base`) | Macro-F1 (%) | **88.32** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sensor/sensor-pamap2) | [`sensor-pamap2`](/docs/guides/evaluation/#datasets) |
| [OrganMNIST3D 64³ CT](/docs/tasks/med3d-ct/)<br>3D abdominal organ CT (`M3D-CLIP`) | Macro-F1 (%) | **90.05** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/med3d/med3d-ct) | [`med3d-ct`](/docs/guides/evaluation/#datasets) |
| [UHCSDB SEM](/docs/tasks/em-uhcsdb/)<br>Steel microconstituent SEM (`DINOv2-base`) | Macro-F1 (%) | **61.38** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/em/em-uhcsdb) | [`em-uhcsdb`](/docs/guides/evaluation/#datasets) |
| [CERN JetClass-II](/docs/tasks/hep-jetclass/)<br>10-class LHC particle jet tagging (`ParT`) | Macro-F1 (%) | **66.97** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/hep/hep-jetclass) | [`hep-jetclass`](/docs/guides/evaluation/#datasets) |
| [PatchCamelyon WSI](/docs/tasks/wsi-pathology/)<br>Histopathology metastasis (`Phikon`) | Macro-F1 (%) | **90.77** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/wsi/wsi-pathology) | [`wsi-pathology`](/docs/guides/evaluation/#datasets) |
| [BEANS ENAbirds](/docs/tasks/audio-beans/)<br>26-species bioacoustic spectrograms (`AST`) | Macro-F1 / Sample-F1 (%) | **33.54 / 66.39** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/audio/audio-beans) | [`audio-beans`](/docs/guides/evaluation/#datasets) |
| [EuroSAT 13-band](/docs/tasks/eo-eurosat/)<br>Multispectral satellite EO (`Clay v1.5`) | Macro-F1 (%) | **94.69** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eo/eo-eurosat) | [`eo-eurosat`](/docs/guides/evaluation/#datasets) |
| [OC20 IS2RE OOD](/docs/tasks/cat-oc20/)<br>Catalyst-adsorbate 3D adsorption energy (`EquiformerV2-31M`) | MAD/MAE | **2.60** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/catalysis/cat-oc20) | [`cat-oc20`](/docs/guides/evaluation/#datasets) |
| [Multi-Spectra Molecules (with-side)](/docs/tasks/mol-multispectra/)<br>3D+IR/Raman/UV+NMR+MS/MS elucidation | Tanimoto | **0.2490** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra) | [`mol-multispectra`](/docs/guides/evaluation/#datasets) |
| [Multi-Spectra Molecules (no-side + RLVR)](/docs/tasks/mol-multispectra-noside/)<br>Readout-free elucidation + RDKit verifier | Tanimoto / InChIKey14@1 | **0.2790 / 7.08%** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra-noside) | [`mol-multispectra`](/docs/guides/evaluation/#datasets) |
| [LIVECell Time-Lapse Video](/docs/tasks/video-livecell/)<br>8-cell-line microscopy dynamics (`V-JEPA 2`) | Macro-F1 (%) | **100.00** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/video/video-livecell) | [`video-livecell`](/docs/guides/evaluation/#datasets) |
| [The Well 2D Turbulent PDE](/docs/tasks/pde-well/)<br>Radiative cooling-time regime (`Poseidon-B`) | Macro-F1 (%) | **74.11** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/pde/pde-well) | [`pde-well`](/docs/guides/evaluation/#datasets) |
| [ENCODE GRCh38 K562](/docs/tasks/epi-encode/)<br>5-state epigenomic chromatin tracks (`Enformer`) | Macro-F1 (%) | **62.63** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/epi/epi-encode) | [`epi-encode`](/docs/guides/evaluation/#datasets) |
| [ABIDE-I CC400 fMRI](/docs/tasks/neuro-fmri/)<br>Resting-state brain connectome (`BrainLM-111M`) | Macro-F1 (%) | **55.94** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/neuro/neuro-fmri) | [`neuro-fmri`](/docs/guides/evaluation/#datasets) |

> [!IMPORTANT] Metrics differ across rows
> **MAD/MAE is a ratio where higher is better.** MPBind uses the assembly-1 reconstructed evaluation set and mean per-protein F1; PSR uses mean Spearman. `SciTS Unified` is a single jointly trained pure-raw encoder + projector checkpoint evaluated across 20 bilingual benchmarks plus CWRU bearing fault diagnosis; the other 30 rows are task-specific checkpoints across 33 representation modalities (50 benchmarks).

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
- [timeseries/scits (Unified Pure-Raw Scientific Time Series)](/Sage-SciPerception/docs/tasks/timeseries-scits/): Checkpoint interface and 20+1 bilingual benchmark results for glm-5.3-flash/timeseries/scits.
- [microscopy/micro-bbbc021 (BBBC021 Fluorescence Microscopy MoA)](/Sage-SciPerception/docs/tasks/micro-bbbc021/): Checkpoint interface and evaluation parameters for glm-5.3-flash/microscopy/micro-bbbc021.
- [astro-spectra/astro-desi (DESI Optical Spectrum Redshift)](/Sage-SciPerception/docs/tasks/astro-desi/): Checkpoint interface and evaluation parameters for glm-5.3-flash/astro-spectra/astro-desi.
- [mol3d/mol3d-qm9 (QM9 3D Molecular HOMO-LUMO Gap)](/Sage-SciPerception/docs/tasks/mol3d-qm9/): Checkpoint interface and evaluation parameters for glm-5.3-flash/mol3d/mol3d-qm9.
- [nmr/nmr-elucidation (Alberts 1H+13C NMR Structure Elucidation)](/Sage-SciPerception/docs/tasks/nmr-elucidation/): Checkpoint interface and evaluation parameters for glm-5.3-flash/nmr/nmr-elucidation.
- [weather/weather-era5 (WeatherBench2 ERA5 3D Synoptic Forecast)](/Sage-SciPerception/docs/tasks/weather-era5/): Checkpoint interface and evaluation parameters for glm-5.3-flash/weather/weather-era5.
- [msms/msms-massspecgym (MassSpecGym Tandem MS/MS Retrieval)](/Sage-SciPerception/docs/tasks/msms-massspecgym/): Checkpoint interface and evaluation parameters for glm-5.3-flash/msms/msms-massspecgym.
- [sensor/sensor-pamap2 (PAMAP2 100 Hz IMU)](/Sage-SciPerception/docs/tasks/sensor-pamap2/): Checkpoint interface and evaluation parameters for glm-5.3-flash/sensor/sensor-pamap2.
- [med3d/med3d-ct (OrganMNIST3D 64³ CT)](/Sage-SciPerception/docs/tasks/med3d-ct/): Checkpoint interface and evaluation parameters for glm-5.3-flash/med3d/med3d-ct.
- [em/em-uhcsdb (UHCSDB SEM Microscopy)](/Sage-SciPerception/docs/tasks/em-uhcsdb/): Checkpoint interface and evaluation parameters for glm-5.3-flash/em/em-uhcsdb.
- [hep/hep-jetclass (CERN JetClass-II Particle Jets)](/Sage-SciPerception/docs/tasks/hep-jetclass/): Checkpoint interface and evaluation parameters for glm-5.3-flash/hep/hep-jetclass.
- [wsi/wsi-pathology (PatchCamelyon WSI Histopathology)](/Sage-SciPerception/docs/tasks/wsi-pathology/): Checkpoint interface and evaluation parameters for glm-5.3-flash/wsi/wsi-pathology.
- [audio/audio-beans (BEANS ENAbirds Bioacoustics)](/Sage-SciPerception/docs/tasks/audio-beans/): Checkpoint interface and evaluation parameters for glm-5.3-flash/audio/audio-beans.
- [eo/eo-eurosat (EuroSAT 13-Band Satellite EO)](/Sage-SciPerception/docs/tasks/eo-eurosat/): Checkpoint interface and evaluation parameters for glm-5.3-flash/eo/eo-eurosat.
- [catalysis/cat-oc20 (OC20 IS2RE OOD Catalysis)](/Sage-SciPerception/docs/tasks/cat-oc20/): Checkpoint interface and evaluation parameters for glm-5.3-flash/catalysis/cat-oc20.
- [mol-multispectra/mol-multispectra (Multi-Spectra Molecules (with-side))](/Sage-SciPerception/docs/tasks/mol-multispectra/): Checkpoint interface and evaluation parameters for glm-5.3-flash/mol-multispectra/mol-multispectra.
- [mol-multispectra/mol-multispectra-noside (Multi-Spectra Molecules (no-side + RLVR))](/Sage-SciPerception/docs/tasks/mol-multispectra-noside/): Checkpoint interface and evaluation parameters for glm-5.3-flash/mol-multispectra/mol-multispectra-noside.
- [video/video-livecell (LIVECell Time-Lapse Microscopy Video)](/Sage-SciPerception/docs/tasks/video-livecell/): Checkpoint interface and evaluation parameters for glm-5.3-flash/video/video-livecell.
- [pde/pde-well (The Well 2D Turbulent Radiative PDE)](/Sage-SciPerception/docs/tasks/pde-well/): Checkpoint interface and evaluation parameters for glm-5.3-flash/pde/pde-well.
- [epi/epi-encode (ENCODE GRCh38 K562 Chromatin Tracks)](/Sage-SciPerception/docs/tasks/epi-encode/): Checkpoint interface and evaluation parameters for glm-5.3-flash/epi/epi-encode.
- [neuro/neuro-fmri (ABIDE-I CC400 Resting-State fMRI)](/Sage-SciPerception/docs/tasks/neuro-fmri/): Checkpoint interface and evaluation parameters for glm-5.3-flash/neuro/neuro-fmri.
