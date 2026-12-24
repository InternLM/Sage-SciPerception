---
title: Scientific perception and projector architecture
description: How scientific representations become GLM-5.3-Flash prompt embeddings.
book_kind: chapter
book_number: 1
weight: 10
outputs: [HTML, print, markdown]
linkTitle: Projector Architecture
icon: fa-solid fa-diagram-project
---


A Sage-SciPerception checkpoint connects one scientific task to a frozen GLM-5.3-Flash backbone. A frozen scientific encoder or a fixed preprocessing pipeline produces task-specific feature rows. The trained `atom` projector maps those rows and their positions to the backbone's embedding width. The client inserts the projected rows into a chat-templated prompt so that GLM processes them together with text.

{{< fig num="1-1" id="fig-framework" src="https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/framework-en.gif" alt="Scientific representations pass through projectors into the language model" caption="From scientific inputs to language-model embeddings." />}}

## What a checkpoint contains {#checkpoint}

The Hugging Face repository's root `config.json` maps component IDs to directories. In each component directory, a second `config.json` describes the `sage-projector-v1` component and names its `projector.safetensors` weights. Read these fields before preparing inputs:

- `scientific_inputs` specifies the encoder, preprocessing, feature width and any scientific readout or side inputs.
- `projector` specifies the architecture and any optional inputs. `output_dim` sets the target embedding width.
- `base_model` pins the language-model repository and revision. `prompt` describes how to lay out the scientific payload in the chat template.
- `task` identifies the task and `training_step` records the exported training step. TrainKit exports can also include a `training` provenance block.

See the [configuration reference](/docs/reference/config-json/) for field definitions.

## Released checkpoints across {{% stat "modalities" %}} modalities {#modalities}

Each suffix below is used with the prefix `glm-5.3-flash/`. A row can represent an atom, residue, patch, or another unit defined by the task.

{{< tbl num="1-1" id="tbl-modalities" caption="Scientific input for each released checkpoint." >}}
| Component suffix | Scientific representation | Task |
| --- | --- | --- |
| `cif/jarvis` | CHGNet 0.3.0 atom states | [Formation energy](/docs/tasks/cif-jarvis/) |
| `protein-seq/mpbind` | ESM-2 residue states and a task-adapted ESMC readout | [Interface sites](/docs/tasks/protein-seq-mpbind/) |
| `spectra/qm9s` | IR, Raman, and UV–Vis patches with spectrum-type indices | [Molecular structure identification](/docs/tasks/spectra-qm9s/) |
| `ecg/phu01` | Cached ECG position features | [ECG classification](/docs/tasks/ecg-phu01/) |
| `dna/splice` | Task-adapted DNABERT-2 probability readout | [Splice-site classification](/docs/tasks/dna-splice/) |
| `eeg/neu06` | REVE-base patch states and matching positions | [Sleep staging](/docs/tasks/eeg-neu06/) |
| `rna/ncrna` | RNA-FM states and a task-adapted RiNALMo ensemble readout | [RNA family classification](/docs/tasks/rna-ncrna/) |
| `xrd/simxrd` | XRD CNN convolutional states | [Crystal-system classification](/docs/tasks/xrd-simxrd/) |
| `protein-struct/psr` | ProteinMPNN residue states or contiguous mean bins | [Protein structure ranking](/docs/tasks/protein-struct-psr/) |
| `sc-rna/hpancreas` | Fine-tuned scGPT states and calibrated 10-class readout | [Single-cell annotation](/docs/tasks/sc-rna-hpancreas/) |
| `timeseries/scits` | Raw waveforms encoded online via bundled `TimeSeriesEncoder` | [Unified scientific time series (20+1 sets)](/docs/tasks/timeseries-scits/) |
| `microscopy/micro-bbbc021` | OpenPhenom multi-scale FOV tokens and calibrated 12-class MoA readout | [Fluorescence microscopy MoA](/docs/tasks/micro-bbbc021/) |
| `astro-spectra/astro-desi` | SpecFormer optical spectrum tokens and calibrated redshift readout | [DESI optical spectrum redshift](/docs/tasks/astro-desi/) |
| `mol3d/mol3d-qm9` | Uni-Mol 3D atomic states and 5-fold calibrated HOMO-LUMO gap readout | [3D molecular HOMO-LUMO gap](/docs/tasks/mol3d-qm9/) |
| `nmr/nmr-elucidation` | 1D ResNet-Transformer 1H+13C NMR tokens, spectrum-type index, and substructure readout | [NMR structure elucidation](/docs/tasks/nmr-elucidation/) |
| `weather/weather-era5` | ClimaX-5.625° global 3D atmospheric tokens and calibrated 4-regime readout | [WeatherBench2 ERA5 forecast](/docs/tasks/weather-era5/) |
| `msms/msms-massspecgym` | DreaMS SSL peak tokens and calibrated 8-choice isomer retrieval readout | [Tandem MS/MS retrieval](/docs/tasks/msms-massspecgym/) |
| `sensor/sensor-pamap2` | MOMENT-1-base 100 Hz IMU tokens, modality index, and calibrated 12-class HAR readout | [Wearable sensor HAR](/docs/tasks/sensor-pamap2/) |
| `med3d/med3d-ct` | M3D-CLIP 64³ volumetric CT tokens and calibrated 11-class organ readout | [3D abdominal organ CT](/docs/tasks/med3d-ct/) |
| `em/em-uhcsdb` | DINOv2-base multi-scale SEM tokens and calibrated 7-class microconstituent readout | [Materials SEM microscopy](/docs/tasks/em-uhcsdb/) |
| `hep/hep-jetclass` | ParT variable-length particle-cloud tokens and calibrated 10-class jet readout | [HEP particle jet tagging](/docs/tasks/hep-jetclass/) |
| `wsi/wsi-pathology` | Phikon ViT-B/16 histopathology tokens and calibrated metastasis readout | [WSI histopathology](/docs/tasks/wsi-pathology/) |
| `audio/audio-beans` | AST 2D spectrogram tokens and calibrated 26-species multi-label readout | [Bioacoustic spectrograms](/docs/tasks/audio-beans/) |
| `eo/eo-eurosat` | Clay v1.5 13-band Sentinel-2 tokens and calibrated 10-class land-use readout | [Multispectral satellite EO](/docs/tasks/eo-eurosat/) |
| `catalysis/cat-oc20` | EquiformerV2-31M 3D atomic tokens, slab/adsorbate index, and calibrated energy readout | [Catalyst 3D adsorption energy](/docs/tasks/cat-oc20/) |
| `mol-multispectra/mol-multispectra` | MultiSpectraAligner 3D/IR/Raman/UV/NMR/MS-MS tokens, instrument index, and substructure readout | [Multi-spectra molecular elucidation (with-side)](/docs/tasks/mol-multispectra/) |
| `mol-multispectra/mol-multispectra-noside` | MultiSpectraAligner multi-instrument tokens and instrument index (readout-free + RDKit verifier) | [Multi-spectra molecular elucidation (no-side + RLVR)](/docs/tasks/mol-multispectra-noside/) |
| `video/video-livecell` | V-JEPA 2 dual-scale tubelet tokens and calibrated 8-cell-line readout | [Live-cell microscopy video](/docs/tasks/video-livecell/) |
| `pde/pde-well` | Poseidon-B spatiotemporal PDE tokens and calibrated cooling-time readout | [2D turbulent fluid PDEs](/docs/tasks/pde-well/) |
| `epi/epi-encode` | Enformer strand-equivariant chromatin tokens and calibrated 5-state readout | [Epigenomics chromatin tracks](/docs/tasks/epi-encode/) |
| `neuro/neuro-fmri` | BrainLM-111M + CC400 connectome tokens and calibrated diagnostic readout | [Resting-state fMRI connectomics](/docs/tasks/neuro-fmri/) |
{{< /tbl >}}

Check the [task pages](/docs/tasks/) for the exact representation before generating predictions. Several checkpoints depend on separately obtained scientific encoders or task-adapted weights.
