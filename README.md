<h1 align="center">Sage-SciPerception</h1>
<p align="center"><strong>Scientific perception for language models · 书生·元征</strong></p>
<p align="center">Standardize how crystals, spectra, biological sequences, and biosignals connect to language models through modular projectors, unified data contracts, and reproducible evaluation.</p>

<p align="center">
  <a href="https://pypi.org/project/scipkit/"><img src="https://img.shields.io/pypi/v/scipkit?style=flat&amp;labelColor=4B5563&amp;color=00866F" alt="PyPI scipkit"></a>
<!-- BEGIN:CATALOG:public-modalities-badge-en -->
  <a href="https://internlm.github.io/Sage-SciPerception/modalities/"><img src="https://img.shields.io/badge/Modalities-33%20(50%20benchmarks)-00866F?style=flat&amp;labelColor=4B5563" alt="33 Modalities"></a>
<!-- END:CATALOG:public-modalities-badge-en -->
  <a href="https://internlm.github.io/Sage-SciPerception/"><img src="https://img.shields.io/badge/Docs-Website-00866F?style=flat&amp;labelColor=4B5563" alt="Documentation"></a>
  <a href="https://huggingface.co/internlm/Sage-SciPerception"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Weights-00866F?style=flat&amp;labelColor=4B5563" alt="Hugging Face Weights"></a>
  <a href="https://huggingface.co/datasets/internlm/Sage-SciPerception-Training"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Training_Samples-00866F?style=flat&amp;labelColor=4B5563" alt="Training Samples"></a>
  <a href="https://github.com/InternLM/Sage-SciPerception/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/InternLM/Sage-SciPerception/ci.yml?branch=main&amp;style=flat&amp;labelColor=4B5563&amp;label=CI" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-6B7280?style=flat&amp;labelColor=4B5563" alt="Apache 2.0 License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%2B-6B7280?style=flat&amp;logo=python&amp;logoColor=FFD43B&amp;labelColor=4B5563" alt="Python 3.12+"></a>
</p>

<p align="center">
  <a href="https://internlm.github.io/Sage-SciPerception/modalities/">Modalities</a> ·
  <a href="https://internlm.github.io/Sage-SciPerception/">Docs</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="https://github.com/InternLM/Sage-SciPerception/issues">Roadmap &amp; Issues</a> ·
  <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <img src="assets/branding/sage-sciprojector-hero-titled.png" alt="A young scholar explores molecular, genomic, crystal and spectral representations in a scientific garden." width="640">
</p>

Sage-SciPerception standardizes the four orthogonal seams between scientific representations and language models:

| Seam | Interface | What it standardizes |
| --- | --- | --- |
| **1. Encoder** | `sage-training-data-v1` / `FeatureCache` | Variable-length states (`nodes`, `offsets`), discrete atom/spectrum columns (`modality.npy`), and scientific readouts (`side.npy`) |
| **2. Projector** | `sage-projector-v1` (`modeling_projector.py`) | Standalone `.safetensors` + `config.json` checkpoints portable across training and serving |
| **3. Backbone** | `ProjectorSession` / `prompt_embeds` | Non-invasive scientific embedding injection for vLLM `/v1/completions` and XTuner SFT |
| **4. Task / Verifier** | `EvalKit` (`EvalDataset`, `scip eval`) | Versioned holdout protocols, resumable `run_id` logs, and deterministic CPU scoring / RL rewards |

## News

- **2026-12 (`v0.4.0`)**: Completed the full `v0.4.0` roadmap (**18 / 18 issues**, **33 representation modalities**, **50 benchmarks**, **31 released checkpoints**): shipped **Biological Cross-Modal Transfer & Readout-Free Ablation** (`hPancreas` `no-side` **81.06%** Macro-F1 / joint **97.27%** Acc; `BBBC021` `no-side` **68.29%** Macro-F1; `pair_group_id` fusion boosts both cell and protein cross-view reasoning) and the **6-Axis Mechanism & `N=1→20` Scaling Protocol** (`AdaptiveGate` prevents `-57.3 pp` minority collapse, separates raw-dominant / hybrid / readout-essential `side.npy` regimes, and verifier-guided refinement outperforms greedy `K=1` across all 4 domains).
- **2026-12 (`v0.4.0-batch4`)**: Completed all 12 new `v0.4.0` scientific modalities by shipping **Live-Cell Microscopy Video** (`video-livecell`, **100.00%** Macro-F1 / Acc), **2D Spatiotemporal Fluid PDEs** (`pde-well`, **74.11%** Macro-F1 / **0.0672** `log10` MAE, beating Gate 1), **Epigenomics & Chromatin Tracks** (`epi-encode`, **62.63%** Macro-F1 / **62.76%** Acc), and **Resting-State fMRI Connectomics** (`neuro-fmri`, **55.94%** Macro-F1 / **57.98%** Acc), bringing total coverage to **33 representation modalities, 50 benchmarks, and 31 released checkpoints**.
- **2026-12 (`v0.4.0-flagship`)**: Shipped **Flagship Multi-Spectra Molecular Alignment, Completion & De Novo Structure Elucidation** (`mol-multispectra`, 27,271 unique molecules across 3D/IR/Raman/UV/NMR/MS-MS, 0 Murcko scaffold overlap: monotonic multi-instrument Tanimoto **0.2083 → 0.2443 → 0.2490**, readout-free `no-side` **0.2618** Tanimoto, and 2-round RDKit Forward-Physics Verifier refinement **7.08%** InChIKey14@1 / **72.92%** Formula Valid / **0.8468** reward; **23.53%** InChIKey14@1 on 4-modality intersection), bringing released checkpoints to **27** (**46 benchmarks**).
- **2026-12 (`v0.4.0-batch2`)**: Completed all 8 Wave 1 frontier modalities by shipping **Bioacoustic Spectrograms** (`audio-beans`, **33.54%** Macro-F1 / **66.39%** Sample-F1), **Multispectral Satellite EO** (`eo-eurosat`, **94.69%** Macro-F1 / **96.41%** Acc), and **3D Catalyst-Adsorbate Surfaces** (`cat-oc20`, **2.5974** MAD/MAE / **0.6283 eV** MAE), bringing total coverage to **29 representation modalities, 45 benchmarks, and 25 released checkpoints**.
- **2026-12 (`v0.4.0-batch1`)**: Shipped **5 new scientific modalities** end-to-end—**Wearable IMU Sensors** (`sensor-pamap2`, **88.32%** Macro-F1 / **90.93%** Acc), **3D Volumetric CT** (`med3d-ct`, **90.05%** Macro-F1 / **89.34%** Acc), **Materials SEM Microscopy** (`em-uhcsdb`, **61.38%** Macro-F1 / **81.39%** Acc), **High-Energy Physics Particle Jets** (`hep-jetclass`, **66.97%** Macro-F1 / **66.92%** Acc), and **Whole-Slide Histopathology** (`wsi-pathology`, **90.77%** Macro-F1 / **90.82%** Acc)—plus the unified **`SynergisticProjector`** (`kind: "synergistic"`), multi-modal temperature mixture (`trainkit.mixture`), and transfer/interference diagnostics (`evalkit.transfer`), bringing total coverage to **26 representation modalities, 42 benchmarks, and 22 released checkpoints**.
- **2026-12 (`v0.3.0`)**: Shipped **6 new frontier scientific modalities** end-to-end—**3D Molecules** (`mol3d-qm9`, **8.58** MAD/MAE / **0.1245 eV** MAE), **1H+13C NMR** (`nmr-elucidation`, **56.75%** Acc@1 / **0.7372** Tanimoto), **Tandem MS/MS** (`msms-massspecgym`, **36.08%** Acc@1), **Fluorescence Microscopy** (`micro-bbbc021`, **65.33%** Macro-F1 / **68.62%** Acc), **Astronomy Optical Spectra** (`astro-desi`, **19.94** MAD/MAE / **0.0196** MAE), and **WeatherBench2 ERA5 3D Grids** (`weather-era5`, **71.11%** Macro-F1 / **73.76%** Acc)—bringing total coverage to **21 representation modalities (19 disciplines), 37 benchmarks, and 17 checkpoints**, alongside community benchmark scorecards (`scip scorecard`).
- **2026-12 (`v0.2.3`)**: Released the unified pure-raw scientific time-series checkpoint **`timeseries/scits`** (jointly trained encoder + projector on 2.52M bilingual raw signals: **82.77%** EN / **79.70%** ZH 20-dataset average accuracy, **98.75% / 100.00%** CWRU bearing fault accuracy), unlocking 6 new scientific modalities (**Astronomy**, **Seismology**, **Meteorology**, **Bioacoustics**, **Radar**, and **Industrial Vibration**, bringing total coverage to **15 modalities / 31 benchmarks**) alongside optional encoder gradient checkpointing (`SCIP_ENCODER_GRAD_CKPT=1`). All checkpoints including `sc-rna/hpancreas` and `timeseries/scits` are now hosted directly under [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception).
- **2026-12 (`v0.2.2`)**: Added the 10th task / 9th modality **`sc-rna/hpancreas`** (B0 scGPT readout + side-only projector: **79.73%** 11-class Macro-F1, **94.93%** accuracy), pure-PyTorch [`examples/hpancreas/`](examples/hpancreas/README.md), and single-node EP8 frozen-FP8 training (`trainkit`).
- **2026-12 (`v0.2.1`)**: Published **`scipkit`** (`pip install scipkit`, unified `scip` CLI), generalized **`ProjectorSession`** for non-GLM backbones, unified 9-modality client [`examples/vllm_projector.py`](examples/vllm_projector.py), and the [Modalities showcase](https://internlm.github.io/Sage-SciPerception/modalities/).
- **2026-11**: Published all 9 `EvalKit` benchmark datasets, `TrainKit` recipes, and 2-row training slices on [Hugging Face Datasets](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training).

## Examples

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="assets/spectra-en.gif" alt="Joint spectra, streamed analysis, and a predicted molecule." width="100%"><br>
      <b>Three spectra → molecular structure</b><br>
      <sub>IR, Raman and UV–Vis with streamed analysis and a recorded prediction.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/protein-en.gif" alt="Protein sequence positions and reference interface annotations." width="100%"><br>
      <b>Protein interface sites</b><br>
      <sub>Sequence positions and reference residue-level annotations.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/crystal-en.gif" alt="Crystal geometry and its reference formation energy." width="100%"><br>
      <b>Crystal structure and formation energy</b><br>
      <sub>Atomic geometry and a reference material property.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/rna-iterations-en.gif" alt="Recorded RNA interface experiments and evaluation feedback." width="100%"><br>
      <b>RNA interface refinement</b><br>
      <sub>Design revisions guided by experimental feedback.</sub>
    </td>
  </tr>
</table>

## Quick start

Install `scipkit` (`pip install scipkit` or `pip install -e ".[infer]"` from source), check your environment, and verify a released projector on CPU:

```bash
pip install "scipkit[infer]"   # or CPU-only scoring/inspection: pip install scipkit

scip doctor
scip list
scip download glm-5.3-flash/cif/jarvis --local-dir ./checkpoints
```

```python
from load_projector import load_projector

projector, config = load_projector(
    "checkpoints/projectors/glm-5.3-flash/cif/jarvis", device="cpu"
)
print(config["task"], sum(p.numel() for p in projector.parameters()), config["output_dim"])
# cif/jarvis 4314304 4096
```

## Documentation & guides

| Topic | Documentation | Repository entry points |
|---|---|---|
| Modalities | [Supported modalities](https://internlm.github.io/Sage-SciPerception/modalities/) | Overview, common datasets, and demos across 33 modalities (50 benchmarks) |
| Quick start | [Get started](https://internlm.github.io/Sage-SciPerception/docs/start/) | [`load_projector.py`](load_projector.py), [`modeling_projector.py`](modeling_projector.py) |
| Inference with vLLM | [Inference guide](https://internlm.github.io/Sage-SciPerception/docs/guides/inference/) | [`examples/README.md`](examples/README.md), [`examples/vllm_projector.py`](examples/vllm_projector.py), [`examples/vllm_cif.py`](examples/vllm_cif.py) |
| Training a projector | [Training guide](https://internlm.github.io/Sage-SciPerception/docs/guides/training/) | [`trainkit/README.md`](trainkit/README.md) · [Training samples](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training) |
| Evaluation | [Evaluation guide](https://internlm.github.io/Sage-SciPerception/docs/guides/evaluation/) | [`evalkit/`](evalkit/), [`examples/neu06/README.md`](examples/neu06/README.md) |
| Tutorial book | [Tutorial](https://internlm.github.io/Sage-SciPerception/book/) | End-to-end chapters including [all inference examples](https://internlm.github.io/Sage-SciPerception/book/06-inference-examples/) |

## Results

Scores from generated answers using selected task-specific checkpoints. Each task page documents its encoder, expected `scientific_inputs`, and training step.

<!-- BEGIN:CATALOG:public-results-en -->
| Benchmark / task | Metric ↑ | Score | Checkpoint | Evaluation |
|---|---|---:|---|---|
| [JARVIS-DFT](https://internlm.github.io/Sage-SciPerception/docs/tasks/cif-jarvis/)<br>Formation energy | MAD/MAE | **15.03** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) | [`llm4mat-jarvis`](evalkit/README.md#registered-datasets) |
| [MPBind](https://internlm.github.io/Sage-SciPerception/docs/tasks/protein-seq-mpbind/)<br>PPI interface sites | Per-protein F1 (%) | **61.12** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) | [`mpbind-ba1`](evalkit/README.md#registered-datasets) |
| [QM9S](https://internlm.github.io/Sage-SciPerception/docs/tasks/spectra-qm9s/)<br>Molecular structure identification | Acc@1 (%) | **49.75** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) | [`qm9s-allspectra`](evalkit/README.md#registered-datasets) |
| [SciTS PHU01](https://internlm.github.io/Sage-SciPerception/docs/tasks/ecg-phu01/)<br>ECG classification | Macro-F1 (%) | **71.53** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) | [`scits-phu01`](evalkit/README.md#registered-datasets) |
| [GUE splice](https://internlm.github.io/Sage-SciPerception/docs/tasks/dna-splice/)<br>Splice-site classification | MCC (%) | **87.87** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) | [`gue-splice`](evalkit/README.md#registered-datasets) |
| [SciTS NEU06](https://internlm.github.io/Sage-SciPerception/docs/tasks/eeg-neu06/)<br>Sleep staging | Macro-F1 (%) | **72.01** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) | [`scits-neu06`](evalkit/README.md#registered-datasets) · [NEU06 guide](examples/neu06/README.md) |
| [BEACON ncRNA](https://internlm.github.io/Sage-SciPerception/docs/tasks/rna-ncrna/)<br>RNA family classification | Accuracy (%) | **97.35** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) | [`beacon-ncrna`](evalkit/README.md#registered-datasets) |
| [SimXRD OL](https://internlm.github.io/Sage-SciPerception/docs/tasks/xrd-simxrd/)<br>Crystal-system classification | Accuracy (%) | **63.60** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) | [`simxrd-ol`](evalkit/README.md#registered-datasets) |
| [ATOM3D PSR](https://internlm.github.io/Sage-SciPerception/docs/tasks/protein-struct-psr/)<br>Protein structure ranking | Spearman (%) | **35.36** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) | [`atom3d-psr`](evalkit/README.md#registered-datasets) |
| [hPancreas](https://internlm.github.io/Sage-SciPerception/docs/tasks/sc-rna-hpancreas/)<br>Single-cell annotation | Macro-F1 (%) | **79.73** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) | [`hpancreas`](evalkit/README.md#registered-datasets) · [hPancreas guide](examples/hpancreas/README.md) |
| [SciTS Unified (20+1 sets)](https://internlm.github.io/Sage-SciPerception/docs/tasks/timeseries-scits/)<br>Astronomy · Seismic · Weather · Bioacoustics · Radar · Vibration · ECG/EEG | EN / ZH Avg Acc (%) | **82.77 / 79.70** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) | [`tools/eval_scits_glm53_checkpoint.py`](tools/eval_scits_glm53_checkpoint.py) · CWRU **98.75 / 100.00** |
| [BBBC021](https://internlm.github.io/Sage-SciPerception/docs/tasks/micro-bbbc021/)<br>Fluorescence microscopy MoA | Macro-F1 (%) | **65.33** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021) | [`micro-bbbc021`](evalkit/README.md#registered-datasets) · [BBBC021 guide](examples/micro_bbbc021/README.md) |
| [DESI EDR SV3](https://internlm.github.io/Sage-SciPerception/docs/tasks/astro-desi/)<br>Optical spectrum redshift | MAD/MAE | **19.94** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/astro-spectra/astro-desi) | [`astro-desi`](evalkit/README.md#registered-datasets) · [DESI guide](examples/astro_desi/README.md) |
| [QM9 3D](https://internlm.github.io/Sage-SciPerception/docs/tasks/mol3d-qm9/)<br>3D molecular HOMO-LUMO gap | MAD/MAE | **8.58** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9) | [`mol3d-qm9`](evalkit/README.md#registered-datasets) · [QM9 3D guide](examples/mol3d_qm9/README.md) |
| [Alberts 1H/13C NMR](https://internlm.github.io/Sage-SciPerception/docs/tasks/nmr-elucidation/)<br>NMR structure elucidation | Acc@1 (%) | **56.75** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/nmr/nmr-elucidation) | [`nmr-elucidation`](evalkit/README.md#registered-datasets) · [NMR guide](examples/nmr_elucidation/README.md) |
| [WeatherBench2 ERA5](https://internlm.github.io/Sage-SciPerception/docs/tasks/weather-era5/)<br>3D synoptic regime forecast | Macro-F1 (%) | **71.11** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/weather/weather-era5) | [`weather-era5`](evalkit/README.md#registered-datasets) · [ERA5 guide](examples/weather_era5/README.md) |
| [MassSpecGym MS/MS](https://internlm.github.io/Sage-SciPerception/docs/tasks/msms-massspecgym/)<br>Tandem mass spec retrieval | Acc@1 (%) | **36.08** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/msms/msms-massspecgym) | [`msms-massspecgym`](evalkit/README.md#registered-datasets) · [MS/MS guide](examples/msms_massspecgym/README.md) |
| [PAMAP2 100 Hz IMU](https://internlm.github.io/Sage-SciPerception/docs/tasks/sensor-pamap2/)<br>Wearable sensor HAR (`MOMENT-1-base`) | Macro-F1 (%) | **88.32** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sensor/sensor-pamap2) | [`sensor-pamap2`](evalkit/README.md#registered-datasets) · Acc **90.93** |
| [OrganMNIST3D 64³ CT](https://internlm.github.io/Sage-SciPerception/docs/tasks/med3d-ct/)<br>3D abdominal organ classification (`M3D-CLIP`) | Macro-F1 (%) | **90.05** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/med3d/med3d-ct) | [`med3d-ct`](evalkit/README.md#registered-datasets) · Acc **89.34** |
| [UHCSDB SEM](https://internlm.github.io/Sage-SciPerception/docs/tasks/em-uhcsdb/)<br>Steel microconstituent microscopy (`DINOv2-base`) | Macro-F1 (%) | **61.38** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/em/em-uhcsdb) | [`em-uhcsdb`](evalkit/README.md#registered-datasets) · Acc **81.39** |
| [CERN JetClass-II](https://internlm.github.io/Sage-SciPerception/docs/tasks/hep-jetclass/)<br>10-class LHC particle jet tagging (`ParT`) | Macro-F1 (%) | **66.97** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/hep/hep-jetclass) | [`hep-jetclass`](evalkit/README.md#registered-datasets) · Acc **66.92** |
| [PatchCamelyon (Camelyon16)](https://internlm.github.io/Sage-SciPerception/docs/tasks/wsi-pathology/)<br>WSI histopathology metastasis (`Phikon`) | Macro-F1 (%) | **90.77** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/wsi/wsi-pathology) | [`wsi-pathology`](evalkit/README.md#registered-datasets) · Acc **90.82** |
| [BEANS ENAbirds](https://internlm.github.io/Sage-SciPerception/docs/tasks/audio-beans/)<br>26-species bioacoustic spectrograms (`AST`) | Macro-F1 (%) | **33.54** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/audio/audio-beans) | [`audio-beans`](evalkit/README.md#registered-datasets) · Sample-F1 **66.39** |
| [EuroSAT 13-band](https://internlm.github.io/Sage-SciPerception/docs/tasks/eo-eurosat/)<br>Multispectral satellite EO (`Clay v1.5`) | Macro-F1 (%) | **94.69** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eo/eo-eurosat) | [`eo-eurosat`](evalkit/README.md#registered-datasets) · Acc **96.41** |
| [OC20 IS2RE OOD](https://internlm.github.io/Sage-SciPerception/docs/tasks/cat-oc20/)<br>Catalyst-adsorbate 3D adsorption energy (`EquiformerV2-31M`) | MAD/MAE | **2.60** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/catalysis/cat-oc20) | [`cat-oc20`](evalkit/README.md#registered-datasets) · MAE **0.6283 eV** |
| [Multi-Spectra Molecules (Flagship)](https://internlm.github.io/Sage-SciPerception/docs/tasks/mol-multispectra-noside/)<br>3D+IR/Raman/UV+NMR+MS/MS de novo elucidation + RLVR | Tanimoto / InChIKey14@1 | **0.2790 / 7.08%** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra-noside) | [`mol-multispectra`](evalkit/README.md#registered-datasets) · 4-mod **23.53%** |
| [LIVECell Time-Lapse Video](https://internlm.github.io/Sage-SciPerception/docs/tasks/video-livecell/)<br>8-cell-line microscopy dynamics (`V-JEPA 2`) | Macro-F1 (%) | **100.00** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/video/video-livecell) | [`video-livecell`](evalkit/README.md#registered-datasets) · Acc **100.00** |
| [The Well 2D Turbulent PDE](https://internlm.github.io/Sage-SciPerception/docs/tasks/pde-well/)<br>Radiative cooling-time regime (`Poseidon-B`) | Macro-F1 (%) | **74.11** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/pde/pde-well) | [`pde-well`](evalkit/README.md#registered-datasets) · `log10` MAE **0.0672** |
| [ENCODE GRCh38 K562 Chromatin](https://internlm.github.io/Sage-SciPerception/docs/tasks/epi-encode/)<br>5-state epigenomic regulatory tracks (`Enformer`) | Macro-F1 (%) | **62.63** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/epi/epi-encode) | [`epi-encode`](evalkit/README.md#registered-datasets) · Acc **62.76** |
| [ABIDE-I CC400 fMRI](https://internlm.github.io/Sage-SciPerception/docs/tasks/neuro-fmri/)<br>Resting-state brain connectome (`BrainLM-111M`) | Macro-F1 (%) | **55.94** | [Files](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/neuro/neuro-fmri) | [`neuro-fmri`](evalkit/README.md#registered-datasets) · Acc **57.98** |
<!-- END:CATALOG:public-results-en -->

Metrics differ across rows: **MAD/MAE is a ratio where higher is better.** MPBind uses the assembly-1 reconstructed evaluation set and mean per-protein F1; PSR uses mean Spearman. `SciTS Unified` is a single jointly trained pure-raw time-series encoder + projector checkpoint evaluated across 20 bilingual benchmarks (plus CWRU bearing fault diameter/position); the other 29 rows are task-specific checkpoints (with `mol-multispectra` releasing both with-side and readout-free variants, 31 checkpoints in total).

## Contributing & Roadmap

We are actively building out support for additional language backbones (Qwen, InternLM, Llama), open-source end-to-end scientific encoders, multi-modal unified synergistic projectors, and physics-grounded RLVR verifiers.

- Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`tests/test_contributor_fixtures.py`](tests/test_contributor_fixtures.py) to add a dataset, encoder, or backbone in a few lines.
- Submit reproducible EvalKit benchmark results via PR using [`scorecards/README.md`](scorecards/README.md) (`scip eval score --format markdown` + `scip scorecard`).
- Pick up a [`good first issue`](https://github.com/InternLM/Sage-SciPerception/issues?q=is%3Aopen+label%3A%22good+first+issue%22) or comment on our [open issues](https://github.com/InternLM/Sage-SciPerception/issues) to claim a task.

## Contributors

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/yuhangzang"><img src="https://github.com/yuhangzang.png?size=128" width="64" height="64" alt="yuhangzang"><br><sub><b>yuhangzang</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/zxzx818"><img src="https://github.com/zxzx818.png?size=128" width="64" height="64" alt="zxzx818"><br><sub><b>zxzx818</b></sub></a>
    </td>
    <td align="center">
      <a href="https://github.com/sushu0"><img src="https://github.com/sushu0.png?size=128" width="64" height="64" alt="sushu0"><br><sub><b>sushu0</b></sub></a>
    </td>
  </tr>
</table>

## License

This repository is released under the [Apache License 2.0](LICENSE). Upstream datasets, base language models, and scientific encoders remain governed by their respective licenses.

## Citation

If you use Sage-SciPerception (`scipkit`) in your work, please cite:

<!-- BEGIN:CATALOG:public-citation -->
```bibtex
@misc{sage_sciperception,
  author       = {{InternLM}},
  title        = {{Sage-SciPerception}},
  version      = {0.4.0},
  note         = {GitHub repository},
  year         = {2026},
  url          = {https://github.com/InternLM/Sage-SciPerception}
}
```
<!-- END:CATALOG:public-citation -->
