# Inference and Evaluation Examples

This directory contains runnable client examples for serving and evaluating `Sage-SciPerception` projectors.

| Example | Scope | Key features |
| --- | --- | --- |
| [`vllm_cif.py`](vllm_cif.py) | Standalone crystal (`cif/jarvis`) client | Self-contained (`load_projector` + `modeling_projector`), no `evalkit`/`trainkit` install required |
| [`vllm_projector.py`](vllm_projector.py) | Unified 10-task client | Uses `GlmProjectorSession`; supports `discrete`, `side`, `counts`, `atom_numbering`, `payload_labels`, multi-object payloads, and `--sample-dir` |
| [`neu06/`](neu06/README.md) | Full SciTS NEU06 benchmark loop | Raw EEG extraction (`reve_features.py`), resumable batched generation (`generate_neu06.py`), and CPU scoring (`scip-eval`) |
| [`hpancreas/`](hpancreas/README.md) | Full hPancreas single-cell loop | Pure-PyTorch B0 scGPT readout extraction (`scgpt_features.py`), `generate_hpancreas.py`, and CPU scoring (`scip-eval --task hpancreas`) |
| [`micro_bbbc021/`](micro_bbbc021/README.md) | BBBC021 fluorescence microscopy | Pure-PyTorch OpenPhenom projector client (`infer_micro_bbbc021.py`), CPU `--dry-run`, and EvalKit scoring (`micro-bbbc021`) |
| [`astro_desi/`](astro_desi/README.md) | DESI optical spectrum redshift | Pure-PyTorch `SpecFormer` + `SpectralRedshiftReadout` + projector (`infer_astro_desi.py`), CPU check, and EvalKit scoring (`astro-desi`) |
| [`mol3d_qm9/`](mol3d_qm9/README.md) | QM9 3D molecular conformers | Pure-PyTorch `UniMolEncoder` + 5-fold `ReadoutMLP` + projector (`infer_mol3d_qm9.py`), CPU check, and EvalKit scoring (`mol3d-qm9`) |
| [`nmr_elucidation/`](nmr_elucidation/README.md) | 1H + 13C NMR structure elucidation | Pure-PyTorch NMR encoder + projector (`infer_nmr_projector.py`), CPU check, and EvalKit scoring (`nmr-elucidation`) |
| [`weather_era5/`](weather_era5/README.md) | WeatherBench2 ERA5 3D grids | Pure-PyTorch ClimaX projector client (`infer_weather_era5.py`), CPU `--dry-run`, and EvalKit scoring (`weather-era5`) |
| [`msms_massspecgym/`](msms_massspecgym/README.md) | MassSpecGym MS/MS retrieval | Pure-PyTorch DreaMS + readout + projector (`infer_msms_massspecgym.py`), CPU `--dry-run`, and EvalKit scoring (`msms-massspecgym`) |

## Prerequisites

Install `scipkit` with runtime dependencies (`pip install "scipkit[infer]"` or `pip install -e ".[infer]"` from the repository root):

```bash
pip install "scipkit[infer]"   # or from a local checkout: pip install -e ".[infer]"
```

Download any projector checkpoint (for example `spectra/qm9s`) and a matching `GLM-5.3-Flash-BF16` snapshot:

```bash
scip download glm-5.3-flash/spectra/qm9s --local-dir ./checkpoints
```

Start a matching vLLM server with `--enable-prompt-embeds`:

```bash
vllm serve /path/to/GLM-5.3-Flash-BF16 \
  --served-model-name sage-sciperception \
  --enable-prompt-embeds \
  --no-enable-prefix-caching \
  --tensor-parallel-size 8 \
  --generation-config vllm \
  --host 127.0.0.1 --port 8000
```

## Run with public training samples (`--sample-dir`)

Two-row training slices for all eleven verified releases are hosted at [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training). After downloading a `sage-training-data-v1` slice, `vllm_projector.py` automatically reads `nodes.npy`, `offsets.npy`, optional `modality.npy` (`discrete`) / `side.npy` (`side`), `payload_labels`, and `question`. For pure-raw `timeseries/scits` (`sage-training-raw-v1`), use `tools/eval_scits_glm53_checkpoint.py`.

Use `--dry-run` first to verify projector loading, channel shapes, and prompt assembly on CPU without starting vLLM:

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

Drop `--dry-run` to send the assembled `prompt_embeds` to vLLM:

```bash
python examples/vllm_projector.py \
  --component ./checkpoints/projectors/glm-5.3-flash/spectra/qm9s \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --sample-dir ./training-samples/samples/spectra/qm9s \
  --row 0 \
  --api-base http://127.0.0.1:8000/v1 \
  --model sage-sciperception
```

## Task-specific feature channels across all 11 checkpoints

When passing your own prepared arrays with `--features` instead of `--sample-dir`, match the input channels declared by the checkpoint's `config.json`:

| Task | Projector ID | `--features` shape | Extra CLI flags |
| --- | --- | --- | --- |
| Crystal formation energy | `glm-5.3-flash/cif/jarvis` | `[num_atoms, 64]` | — |
| ECG classification | `glm-5.3-flash/ecg/phu01` | `[360, 768]` | — |
| EEG sleep staging | `glm-5.3-flash/eeg/neu06` | `[34, 512]` | See [`neu06/`](neu06/README.md) for raw extraction |
| DNA splice classification | `glm-5.3-flash/dna/splice` | `[1, 3]` | — |
| Protein structure ranking | `glm-5.3-flash/protein-struct/psr` | `[<=256, 384]` | — |
| XRD crystal system | `glm-5.3-flash/xrd/simxrd` | `[110, 512]` | — |
| Molecular spectra | `glm-5.3-flash/spectra/qm9s` | `[347, 50]` | `--discrete modality.npy` (`[347, 1]`, values `0`/`1`/`2`) |
| RNA family classification | `glm-5.3-flash/rna/ncrna` | `[len_seq, 640]` | `--side side.npy` (`[len_seq, 13]` broadcast per nucleotide) |
| Protein interface sites | `glm-5.3-flash/protein-seq/mpbind` | `[len_win, 1280]` | `--side side.npy` (`[len_win, 2]`) and optional `--payload-labels` |
| Single-cell annotation | `glm-5.3-flash/sc-rna/hpancreas` | `[<=33, 512]` | `--side side.npy` (`[<=33, 10]` broadcast per cell); see [`hpancreas/`](hpancreas/README.md) |
| Unified scientific time series | `glm-5.3-flash/timeseries/scits` | Raw `[T, C]` waveforms | Online `TimeSeriesEncoder` bundled under `encoder/`; see [`tools/eval_scits_glm53_checkpoint.py`](../tools/eval_scits_glm53_checkpoint.py) |
| Fluorescence microscopy (BBBC021) | `glm-5.3-flash/microscopy/micro-bbbc021` | `[52, 384]` | `--side side.npy` (`[52, 12]` broadcast per FOV); see [`micro_bbbc021/`](micro_bbbc021/README.md) |
| DESI optical spectra | `glm-5.3-flash/astro-spectra/astro-desi` | `[64, 768]` | `--side side.npy` (`[64, 68]` broadcast per spectrum); see [`astro_desi/`](astro_desi/README.md) |
| 3D molecules (QM9) | `glm-5.3-flash/mol3d/mol3d-qm9` | `[<=29, 512]` | `--side side.npy` (`[<=29, 32]` broadcast per molecule); see [`mol3d_qm9/`](mol3d_qm9/README.md) |
| NMR spectra (1H + 13C) | `glm-5.3-flash/nmr/nmr-elucidation` | `[64, 256]` | `--discrete modality.npy` (`0`/`1`) + `--side side.npy` (`[64, 64]`); see [`nmr_elucidation/`](nmr_elucidation/README.md) |
| Weather 3D grids (ERA5) | `glm-5.3-flash/weather/weather-era5` | `[65, 1024]` | `--side side.npy` (`[65, 4]` broadcast per grid); see [`weather_era5/`](weather_era5/README.md) |
| Tandem mass spec (MS/MS) | `glm-5.3-flash/msms/msms-massspecgym` | `[<=65, 1024]` | `--side side.npy` (`[<=65, 8]` broadcast per spectrum); see [`msms_massspecgym/`](msms_massspecgym/README.md) |

### Examples with `discrete`, `side`, `payload_labels`, and multi-object inputs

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
