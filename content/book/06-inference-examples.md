---
title: Inference examples and channel guide
description: Unified multi-modality inference with vllm_projector.py and full walkthroughs across released checkpoints.
book_kind: chapter
book_number: 6
weight: 60
outputs: [HTML, print, markdown]
linkTitle: Inference Demos
icon: fa-solid fa-layer-group
---

The [`examples/`](https://github.com/InternLM/Sage-SciPerception/tree/main/examples) directory provides runnable client workflows covering standalone single-task serving, unified {{% stat "cached_checkpoints" %}}-task cached-feature serving, and pure-PyTorch end-to-end pipelines across all {{% stat "modalities" %}} modalities:

| Example | Scope | Key features |
| --- | --- | --- |
| [`examples/vllm_cif.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_cif.py) | Standalone crystal (`cif/jarvis`) client | Self-contained (`load_projector.py` + `modeling_projector.py`), no `evalkit`/`trainkit` install required |
| [`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py) | Unified {{% stat "cached_checkpoints" %}}-task client | Uses `GlmProjectorSession`; supports `discrete`, `side`, `counts`, `atom_numbering`, `payload_labels`, multi-object payloads, and `--sample-dir` |
| [`examples/neu06/`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/README.md) | Full SciTS NEU06 benchmark loop | Raw EEG extraction (`reve_features.py`), resumable batched generation (`generate_neu06.py`), and CPU scoring |
| [`examples/hpancreas/`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/hpancreas/README.md) | Full hPancreas single-cell loop | Pure-PyTorch B0 scGPT readout extraction (`scgpt_features.py`), `generate_hpancreas.py`, and CPU scoring |
| [`examples/micro_bbbc021/`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/micro_bbbc021/README.md) | BBBC021 fluorescence microscopy | Pure-PyTorch OpenPhenom projector client (`infer_micro_bbbc021.py`), CPU `--dry-run`, and EvalKit scoring |
| [`examples/astro_desi/`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/astro_desi/README.md) | DESI optical spectrum redshift | Pure-PyTorch `SpecFormer` + `SpectralRedshiftReadout` + projector (`infer_astro_desi.py`) |
| [`examples/mol3d_qm9/`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/mol3d_qm9/README.md) | QM9 3D molecular conformers | Pure-PyTorch `UniMolEncoder` + 5-fold `ReadoutMLP` + projector (`infer_mol3d_qm9.py`) |
| [`examples/nmr_elucidation/`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/nmr_elucidation/README.md) | 1H + 13C NMR structure elucidation | Pure-PyTorch NMR encoder + projector (`infer_nmr_projector.py`) |
| [`examples/weather_era5/`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/weather_era5/README.md) | WeatherBench2 ERA5 3D grids | Pure-PyTorch ClimaX projector client (`infer_weather_era5.py`) |
| [`examples/msms_massspecgym/`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/msms_massspecgym/README.md) | MassSpecGym MS/MS retrieval | Pure-PyTorch DreaMS + readout + projector (`infer_msms_massspecgym.py`) |

## Install client dependencies {#setup}

From the repository root, install the client requirements alongside `evalkit` and `trainkit`, download any task projector, and start a matching vLLM server with `--enable-prompt-embeds` as shown in the [vLLM serving chapter](/book/03-vllm-serving/):

```bash
pip install "scipkit[infer]"   # or from a local checkout: pip install -e ".[infer]"

scip download glm-5.3-flash/spectra/qm9s --local-dir ./checkpoints
```

## Run directly from public training samples (`--sample-dir`) {#sample-dir}

Two-row training slices for all {{% stat "checkpoints" %}} verified releases ({{% stat "modalities" %}} modalities, {{% stat "training_overview_rows" %}} overview rows) are hosted at [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training). After downloading a `sage-training-data-v1` slice, `vllm_projector.py` automatically loads `nodes.npy`, `offsets.npy`, optional `modality.npy` (`discrete`) or `side.npy` (`side`), `payload_labels`, and `question`. For pure-raw `timeseries/scits` (`sage-training-raw-v1`), use `tools/eval_scits_glm53_checkpoint.py`.

Run `--dry-run` first to verify projector loading, channel shapes, and prompt assembly on CPU without starting vLLM:

```bash
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/spectra/qm9s/*" --local-dir ./training-samples

python examples/vllm_projector.py \
  --component ./checkpoints/projectors/glm-5.3-flash/spectra/qm9s \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --sample-dir ./training-samples/samples/spectra/qm9s \
  --row 0 \
  --dry-run
```

Drop `--dry-run` to send the assembled `prompt_embeds` to a running vLLM endpoint:

```bash
python examples/vllm_projector.py \
  --component ./checkpoints/projectors/glm-5.3-flash/spectra/qm9s \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --sample-dir ./training-samples/samples/spectra/qm9s \
  --row 0 \
  --api-base http://127.0.0.1:8000/v1 \
  --model sage-sciperception
```

## Input shapes and extra channels across all {{% stat "checkpoints" %}} checkpoints {#channels}

When supplying your own prepared arrays with `--features`, match the input channels declared in the checkpoint's `config.json`:

| Task | Projector ID | `--features` shape | Extra CLI flags |
| --- | --- | --- | --- |
| Crystal formation energy | `glm-5.3-flash/cif/jarvis` | `[num_atoms, 64]` | — |
| ECG classification | `glm-5.3-flash/ecg/phu01` | `[360, 768]` | — |
| EEG sleep staging | `glm-5.3-flash/eeg/neu06` | `[34, 512]` | See [Full NEU06 walkthrough](#neu06) below |
| DNA splice classification | `glm-5.3-flash/dna/splice` | `[1, 3]` | — |
| Protein structure ranking | `glm-5.3-flash/protein-struct/psr` | `[<=256, 384]` | — |
| XRD crystal system | `glm-5.3-flash/xrd/simxrd` | `[110, 512]` | — |
| Molecular spectra | `glm-5.3-flash/spectra/qm9s` | `[347, 50]` | `--discrete modality.npy` (`[347, 1]`, values `0`/`1`/`2`) |
| RNA family classification | `glm-5.3-flash/rna/ncrna` | `[len_seq, 640]` | `--side side.npy` (`[len_seq, 13]` broadcast per nucleotide) |
| Protein interface sites | `glm-5.3-flash/protein-seq/mpbind` | `[len_win, 1280]` | `--side side.npy` (`[len_win, 2]`) and optional `--payload-labels` |
| Single-cell annotation | `glm-5.3-flash/sc-rna/hpancreas` | `[<=33, 512]` | `--side side.npy` (`[<=33, 10]` broadcast per cell); see [hPancreas walkthrough](#hpancreas) |
| Unified scientific time series | `glm-5.3-flash/timeseries/scits` | Raw `[T, C]` waveforms | Bundled `encoder/` via [`tools/eval_scits_glm53_checkpoint.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/tools/eval_scits_glm53_checkpoint.py) |
| Fluorescence microscopy (BBBC021) | `glm-5.3-flash/microscopy/micro-bbbc021` | `[52, 384]` | `--side side.npy` (`[52, 12]`); see [task page](/docs/tasks/micro-bbbc021/) |
| DESI optical spectra | `glm-5.3-flash/astro-spectra/astro-desi` | `[64, 768]` | `--side side.npy` (`[64, 68]`); see [task page](/docs/tasks/astro-desi/) |
| 3D molecules (QM9) | `glm-5.3-flash/mol3d/mol3d-qm9` | `[<=29, 512]` | `--side side.npy` (`[<=29, 32]`); see [task page](/docs/tasks/mol3d-qm9/) |
| 1H + 13C NMR spectra | `glm-5.3-flash/nmr/nmr-elucidation` | `[64, 256]` | `--discrete modality.npy` (`0`/`1`) + `--side side.npy` (`[64, 64]`); see [task page](/docs/tasks/nmr-elucidation/) |
| Weather 3D grids (ERA5) | `glm-5.3-flash/weather/weather-era5` | `[65, 1024]` | `--side side.npy` (`[65, 4]`); see [task page](/docs/tasks/weather-era5/) |
| Tandem mass spec (MS/MS) | `glm-5.3-flash/msms/msms-massspecgym` | `[<=65, 1024]` | `--side side.npy` (`[<=65, 8]`); see [task page](/docs/tasks/msms-massspecgym/) |
| Wearable IMU sensors (PAMAP2) | `glm-5.3-flash/sensor/sensor-pamap2` | `[40, 776]` | `--discrete modality.npy` + `--side side.npy` (`[40, 12]`); see [task page](/docs/tasks/sensor-pamap2/) |
| 3D volumetric CT (OrganMNIST3D) | `glm-5.3-flash/med3d/med3d-ct` | `[66, 768]` | `--side side.npy` (`[66, 11]`); see [task page](/docs/tasks/med3d-ct/) |
| Materials SEM microscopy (UHCSDB) | `glm-5.3-flash/em/em-uhcsdb` | `[48, 768]` | `--side side.npy` (`[48, 7]`); see [task page](/docs/tasks/em-uhcsdb/) |
| HEP particle jets (JetClass-II) | `glm-5.3-flash/hep/hep-jetclass` | `[<=128, 128]` | `--side side.npy` (`[<=128, 10]`); see [task page](/docs/tasks/hep-jetclass/) |
| Whole-slide histopathology (PCam) | `glm-5.3-flash/wsi/wsi-pathology` | `[22, 768]` | `--side side.npy` (`[22, 2]`); see [task page](/docs/tasks/wsi-pathology/) |
| Bioacoustic spectrograms (BEANS) | `glm-5.3-flash/audio/audio-beans` | `[65, 768]` | `--side side.npy` (`[65, 33]`); see [task page](/docs/tasks/audio-beans/) |
| Multispectral satellite EO (EuroSAT) | `glm-5.3-flash/eo/eo-eurosat` | `[65, 1024]` | `--side side.npy` (`[65, 10]`); see [task page](/docs/tasks/eo-eurosat/) |
| 3D catalyst surfaces (OC20) | `glm-5.3-flash/catalysis/cat-oc20` | `[num_atoms, 512]` | `--discrete modality.npy` + `--side side.npy` (`[num_atoms, 32]`); see [task page](/docs/tasks/cat-oc20/) |
| Multi-spectra molecules (with-side) | `glm-5.3-flash/mol-multispectra/mol-multispectra` | `[32, 256]` | `--discrete modality.npy` + `--side side.npy` (`[32, 64]`); see [task page](/docs/tasks/mol-multispectra/) |
| Multi-spectra molecules (no-side) | `glm-5.3-flash/mol-multispectra/mol-multispectra-noside` | `[32, 256]` | `--discrete modality.npy` (readout-free, `side_dim=0`); see [task page](/docs/tasks/mol-multispectra-noside/) |
| Live-cell microscopy video (LIVECell) | `glm-5.3-flash/video/video-livecell` | `[40, 1024]` | `--side side.npy` (`[40, 8]`); see [task page](/docs/tasks/video-livecell/) |
| 2D turbulent PDE video (The Well) | `glm-5.3-flash/pde/pde-well` | `[65, 768]` | `--side side.npy` (`[65, 9]`); see [task page](/docs/tasks/pde-well/) |
| Epigenomics chromatin (ENCODE K562) | `glm-5.3-flash/epi/epi-encode` | `[65, 3072]` | `--side side.npy` (`[65, 5]`); see [task page](/docs/tasks/epi-encode/) |
| Resting-state fMRI (ABIDE-I CC400) | `glm-5.3-flash/neuro/neuro-fmri` | `[66, 768]` | `--side side.npy` (`[66, 2]`); see [task page](/docs/tasks/neuro-fmri/) |

The examples below cover `discrete`, `side`, `payload_labels`, and multi-object inputs:

{{< eg num="6-1" id="eg-vllm-projector-variants" caption="Run spectra discrete channels, RNA/protein side channels, and multi-object prompts with vllm_projector.py." >}}
```bash
# Spectra (QM9S): continuous patches + discrete spectrum-type column + automatic atom_numbering
python examples/vllm_projector.py \
  --component ./checkpoints/projectors/glm-5.3-flash/spectra/qm9s \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --features /path/to/nodes.npy \
  --discrete /path/to/modality.npy \
  --question "Identify the molecule from its IR, Raman, and UV-Vis spectra."

# RNA (BEACON ncRNA): per-nucleotide states + broadcast 13-class side probabilities
python examples/vllm_projector.py \
  --component ./checkpoints/projectors/glm-5.3-flash/rna/ncrna \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --features /path/to/nodes.npy \
  --side /path/to/side.npy \
  --question "Classify this non-coding RNA sequence into its Rfam family."

# Protein sequence (MPBind): per-residue states + per-residue side features + 1-based residue labels
python examples/vllm_projector.py \
  --component ./checkpoints/projectors/glm-5.3-flash/protein-seq/mpbind \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --features /path/to/nodes.npy \
  --side /path/to/side.npy \
  --payload-labels '[[1, 2, 3, 4, 5]]' \
  --question "Predict protein-protein interaction interface residues in positions 1 through 5."

# Multi-object comparison: concatenate features in object order and pass --payload-tokens
python examples/vllm_projector.py \
  --component ./checkpoints/projectors/glm-5.3-flash/cif/jarvis \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --features /path/to/two_crystals.pt \
  --payload-tokens 12,18 \
  --question "Compare the formation energies of the two crystals."
```
{{< /eg >}}

## Full SciTS NEU06 walkthrough (raw EEG to EvalKit) {#neu06}

[`examples/neu06/`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/README.md) evaluates the released `glm-5.3-flash/eeg/neu06` projector on [SciTS](https://huggingface.co/datasets/OpenTSLab/SciTS) NEU06: 1,024 single-channel Fpz-Cz EEG segments of 30 seconds labelled Wake, N1, N2, N3, or REM. The released v0.1.0 scores are **72.01%** Macro-F1 / **76.46%** Accuracy; an independent rerun with these scripts reaches **71.82%** Macro-F1 / **76.46%** Accuracy across all 1,024 items (per-item predictions of the released run are not available).

### Pinned inputs

| Input | Source | Revision | License |
| --- | --- | --- | --- |
| SciTS | [`OpenTSLab/SciTS`](https://huggingface.co/datasets/OpenTSLab/SciTS) | `6ce690e904898cc8fd9014ea2e5bebdfa749c1d2` | CC BY-NC-SA 4.0 |
| REVE-base | [`brain-bzh/reve-base`](https://huggingface.co/brain-bzh/reve-base) | `33841986f6cc1438d9dcdbca5a2137d60f6007d9` | REVE Responsible Use License v1.0 |
| `positions.json` | [`brain-bzh/reve-positions`](https://huggingface.co/brain-bzh/reve-positions) | `befa5b57a455b77cf302daf610c2e9ed8140bace` | Not stated upstream |
| GLM-5.3-Flash-BF16 | [`zai-org/GLM-5.3-Flash-BF16`](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16) | `f9fed3bbc82291073373d67452e9f25317ef7577` | See upstream |
| NEU06 projector | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) | `7c228fc03394027fed19bda1ff26388394b0031a` | Apache-2.0 |

### Score existing predictions on CPU

Scoring an existing `responses.jsonl` (`eval_id` and `content` per line) requires only Python 3.12+ and `uv`:

```bash
SCITS=/path/to/SciTS
RUN=/path/to/neu06-run

uvx --from huggingface-hub hf download OpenTSLab/SciTS meta_data.jsonl --repo-type dataset \
  --revision 6ce690e904898cc8fd9014ea2e5bebdfa749c1d2 --local-dir "$SCITS"
uv run --project evalkit scip-eval score --task scits-neu06 \
  --references "$SCITS/meta_data.jsonl" --responses "$RUN/responses.jsonl" --out-dir "$RUN/score"
```

### Extract REVE features, serve, generate, and score

Prepare the client environment on CPU, download the pinned inputs, and extract features with [`reve_features.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/reve_features.py):

```bash
WORK=/path/to/neu06-work
SCITS=$WORK/SciTS
REVE=$WORK/reve-base
GLM=$WORK/GLM-5.3-Flash-BF16
PROJECTOR=./checkpoints/projectors/glm-5.3-flash/eeg/neu06
RUN=$WORK/run

python3.12 -m venv "$WORK/venv"
. "$WORK/venv/bin/activate"
python -m pip install torch==2.15.0 transformers==5.24.1 scipy==1.18.1 safetensors numpy einops huggingface_hub
python -m pip install ./evalkit

hf download OpenTSLab/SciTS --repo-type dataset --revision 6ce690e904898cc8fd9014ea2e5bebdfa749c1d2 \
  --include meta_data.jsonl --include "Neuroscience-Sleep-Sleep_staging-Classification/*" --local-dir "$SCITS"
hf download brain-bzh/reve-base --revision 33841986f6cc1438d9dcdbca5a2137d60f6007d9 --local-dir "$REVE"
hf download brain-bzh/reve-positions positions.json --revision befa5b57a455b77cf302daf610c2e9ed8140bace \
  --local-dir "$WORK/reve-positions"
hf download zai-org/GLM-5.3-Flash-BF16 --revision f9fed3bbc82291073373d67452e9f25317ef7577 --local-dir "$GLM"
python load_projector.py glm-5.3-flash/eeg/neu06 --revision 7c228fc03394027fed19bda1ff26388394b0031a \
  --local-dir ./checkpoints

python examples/neu06/reve_features.py --scits "$SCITS" --reve "$REVE" \
  --positions "$WORK/reve-positions/positions.json" --out "$RUN/features"
```

Start the language model with vLLM 0.32.0 on eight GPUs (the exact arguments of the rerun):

```bash
vllm serve "$GLM" \
  --served-model-name sage-sciperception \
  --tensor-parallel-size 8 \
  --dtype bfloat16 \
  --max-model-len 98304 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.88 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  --enable-prompt-embeds \
  --generation-config vllm \
  --seed 20261018 \
  --trust-remote-code \
  --logprobs-mode raw_logprobs \
  --no-enable-flashinfer-autotune \
  --reasoning-parser glm47 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --host 127.0.0.1 --port 8000
```

Run [`generate_neu06.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/generate_neu06.py) and score with EvalKit (greedy decoding, up to 8,192 output tokens; add `--limit 16` with `--only-responded` to try a small batch first):

```bash
python examples/neu06/generate_neu06.py --features "$RUN/features" --projector "$PROJECTOR" \
  --projector-code modeling_projector.py --base-model "$GLM" \
  --api-base http://127.0.0.1:8000/v1 --model sage-sciperception --out "$RUN/responses.jsonl"
uv run --project evalkit scip-eval score --task scits-neu06 \
  --references "$SCITS/meta_data.jsonl" --responses "$RUN/responses.jsonl" --out-dir "$RUN/score"
```

## hPancreas Single-Cell Full Example (Raw `.h5ad` → Evaluation) {#hpancreas}

[`examples/hpancreas/`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/hpancreas/README.md) runs the `glm-5.3-flash/sc-rna/hpancreas` side-only projector and B0 scGPT readout encoder (`encoders/sc-rna/hpancreas/`) on the 4,218-cell `demo_test.h5ad` query split (**79.73%** 11-class Macro-F1, **87.70%** 10-seen Macro-F1, **94.93%** accuracy) in pure PyTorch with zero `scgpt` package dependency:

```bash
pip install "scipkit[infer,bio]"
scip download glm-5.3-flash/sc-rna/hpancreas --local-dir ./checkpoints
hf download internlm/Sage-SciPerception --include "encoders/sc-rna/hpancreas/*" --local-dir ./checkpoints

python examples/hpancreas/scgpt_features.py \
  --h5ad /path/to/demo_test.h5ad \
  --encoder-dir ./checkpoints/encoders/sc-rna/hpancreas \
  --out ./run/features \
  --device cpu

python examples/hpancreas/generate_hpancreas.py \
  --features ./run/features \
  --projector ./checkpoints/projectors/glm-5.3-flash/sc-rna/hpancreas \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --query /path/to/demo_test.h5ad \
  --api-base http://127.0.0.1:8000/v1 \
  --model sage-sciperception \
  --out ./run/responses.jsonl

scip-eval score --task hpancreas --references /path/to/demo_test.h5ad --responses ./run/responses.jsonl --out-dir ./run/score
```
