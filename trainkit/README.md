# TrainKit

TrainKit trains a scientific projector with [XTuner](https://github.com/InternLM/xtuner) while the scientific encoder and the language model stay frozen. XTuner owns the trainer, FSDP, packing, the scheduler, the losses and the optimizer; this package adds the projector, the prompt and supervision mask, payload injection into the packed sequence, and an export that [`modeling_projector.py`](../modeling_projector.py), the [vLLM example](../examples/vllm_cif.py) and [EvalKit](../evalkit/) read unchanged. The first recipe is SciTS NEU06 sleep staging.

Training reads a prepared `sage-training-data-v1` export — a manifest, the rows of a split, and the frozen encoder states a row's `array_index` names — through [`dataset.py`](src/trainkit/dataset.py). Data preparation, signal processing and feature encoding are not part of this repository.

For all published `atom` and unified `synergistic` (`trainkit.modalities.synergistic`) projector modalities and tasks, use `scip-train preflight` (`neu06-preflight` remains available as an alias) and [`recipes/projector_sft.py`](recipes/projector_sft.py), which support optional `discrete`, `side`, `readout`, `task_head`, `output_scale`, `depth`, multi-object / `atom_numbering` prompts, multi-modal temperature mixture scheduling (`trainkit.mixture`), multi-spectra molecular alignment (`trainkit.modalities.mol_multispectra`), and pure-raw joint `TimeSeriesEncoder` + projector training (`sage-training-raw-v1`, with optional `SCIP_ENCODER_GRAD_CKPT=1` activation checkpointing for 8K packing). Both multi-node BF16 training and single-node 8-GPU EP8 frozen-FP8 training are supported.

## Training data

Training splits are curated from each task's public scientific dataset and kept strictly disjoint from EvalKit's held-out evaluation splits by subject, protein target, crystal geometry or composition, or year. Rather than feeding raw signals or biological sequences into training, each export stores frozen scientific encoder outputs or spectral representations paired with multi-turn instruction rows; language supervision loss is applied only to assistant response tokens while projected scientific payload positions are masked out.

<!-- BEGIN:CATALOG:trainkit-samples-intro -->
Runnable two-row exports for all **31** verified releases (**33** modalities) are published at [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training) (`sage-training-data-v1` cached states for the 30 task-specific checkpoints, and `sage-training-raw-v1` pure-raw waveforms for `timeseries/scits`):
<!-- END:CATALOG:trainkit-samples-intro -->

```text
<export>/
  dataset.json          # split index and manifest metadata
  train.jsonl           # conversations plus array_index pointers (no raw signals/sequences)
  features/
    features.json       # feature width, dtype, and frozen encoder metadata
    index.jsonl         # per-object metadata
    offsets.npy         # slice boundaries per object
    nodes.npy           # frozen encoder states or spectral patch arrays
    modality.npy        # optional discrete channel (spectra/qm9s, nmr-elucidation, sensor-pamap2, cat-oc20, mol-multispectra)
    side.npy            # optional scientific readout channel (rna/ncrna, mpbind, hpancreas, and v0.3.0/v0.4.0 modalities)
```

<!-- BEGIN:CATALOG:trainkit-samples-table -->
| Modality / task | Sample path & HF config | Upstream dataset | Representation (`nodes.npy` / extra) |
| --- | --- | --- | --- |
| Crystal (`cif/jarvis`) | `samples/cif/jarvis` (`jarvis`) | JARVIS-DFT (`jdft-3d-20221212`) | `[22, 64]` CHGNet 0.3.0 atom states |
| Protein Seq (`protein-seq/mpbind`) | `samples/protein-seq/mpbind` (`mpbind`) | MPBind BA1 | `[136, 1280]` ESM-2 states + `side.npy` (`[136, 2]`) |
| Spectra (`spectra/qm9s`) | `samples/spectra/qm9s` (`qm9s`) | QM9S (`DiffSpectra`) | `[694, 50]` IR/Raman/UV patches + `modality.npy` |
| ECG (`ecg/phu01`) | `samples/ecg/phu01` (`phu01`) | PTB-XL (`1.0.3`) | `[720, 768]` ST-MEM patch states |
| DNA (`dna/splice`) | `samples/dna/splice` (`splice`) | MAGICS-LAB DNABERT-2 GUE (`splice/reconstructed`) | `[2, 3]` DNABERT-2 splice readout |
| EEG (`eeg/neu06`) | `samples/eeg/neu06` (`neu06`) | PhysioNet Sleep-EDF (`sleep-cassette`) | `[68, 512]` REVE-Base patch states |
| RNA (`rna/ncrna`) | `samples/rna/ncrna` (`ncrna`) | BEACON (`NoncodingRNAFamily`) | `[238, 640]` RNA-FM states + `side.npy` (`[2, 13]`) |
| XRD (`xrd/simxrd`) | `samples/xrd/simxrd` (`simxrd`) | SimXRD-4M (`OLtrain`/`OLval`) | `[220, 512]` SimXRD residual CNN states |
| Protein Struct (`protein-struct/psr`) | `samples/protein-struct/psr` (`psr`) | ATOM3D PSR (`PSR-split-by-year`) | `[451, 384]` ProteinMPNN `v48-020` states |
| Single-cell RNA (`sc-rna/hpancreas`) | `samples/sc-rna/hpancreas` (`hpancreas`) | hPancreas + curated human pancreas cohorts | `[66, 512]` scGPT states + `side.npy` (`[2, 10]`) |
| Scientific Time Series (`timeseries/scits`) | `samples/timeseries/scits` (`scits`) | SciTS bilingual raw corpus (CWRU + LEAVES sample) | Pure-raw `sage-training-raw-v1` (`raw_signals/` + online `TimeSeriesEncoder`) |
| Fluorescence Microscopy (`microscopy/micro-bbbc021`) | `samples/microscopy/micro-bbbc021` (`micro-bbbc021`) | Broad Institute BBBC021 v1 | `[104, 384]` OpenPhenom tokens + `side.npy` (`[2, 12]`) |
| Astronomy Optical Spectra (`astro-spectra/astro-desi`) | `samples/astro-spectra/astro-desi` (`astro-desi`) | DESI EDR SV3 (`MultimodalUniverse/desi`) | `[128, 768]` SpecFormer tokens + `side.npy` (`[2, 68]`) |
| 3D Molecules (`mol3d/mol3d-qm9`) | `samples/mol3d/mol3d-qm9` (`mol3d-qm9`) | QM9 3D conformers (`qm9_v3`) | `[32, 512]` Uni-Mol atom states + `side.npy` (`[2, 32]`) |
| NMR Spectra (`nmr/nmr-elucidation`) | `samples/nmr/nmr-elucidation` (`nmr-elucidation`) | Alberts 1H+13C NMR (`nmiracle-datasets`) | `[128, 256]` 1D ResNet-Transformer + `modality.npy` + `side.npy` (`[2, 64]`) |
| Weather 3D Grids (`weather/weather-era5`) | `samples/weather/weather-era5` (`weather-era5`) | WeatherBench2 ERA5 5.625° | `[130, 1024]` ClimaX tokens + `side.npy` (`[2, 4]`) |
| Tandem Mass Spec (`msms/msms-massspecgym`) | `samples/msms/msms-massspecgym` (`msms-massspecgym`) | MassSpecGym (MCES-disjoint) | `[100, 1024]` DreaMS SSL tokens + `side.npy` (`[2, 8]`) |
| Wearable IMU Sensors (`sensor/sensor-pamap2`) | `samples/sensor/sensor-pamap2` (`sensor-pamap2`) | PAMAP2 100 Hz IMU | `[80, 776]` MOMENT-1-base tokens + `modality.npy` + `side.npy` (`[2, 12]`) |
| 3D Volumetric CT (`med3d/med3d-ct`) | `samples/med3d/med3d-ct` (`med3d-ct`) | MedMNIST3D OrganMNIST3D | `[132, 768]` M3D-CLIP tokens + `side.npy` (`[2, 11]`) |
| Materials SEM (`em/em-uhcsdb`) | `samples/em/em-uhcsdb` (`em-uhcsdb`) | UHCSDB steel micrographs | `[96, 768]` DINOv2-base tokens + `side.npy` (`[2, 7]`) |
| HEP Particle Jets (`hep/hep-jetclass`) | `samples/hep/hep-jetclass` (`hep-jetclass`) | CERN JetClass-II | `[92, 128]` ParT particle-cloud tokens + `side.npy` (`[2, 10]`) |
| Whole-Slide Histopathology (`wsi/wsi-pathology`) | `samples/wsi/wsi-pathology` (`wsi-pathology`) | PatchCamelyon (Camelyon16) | `[44, 768]` Phikon ViT-B/16 tokens + `side.npy` (`[2, 2]`) |
| 2D Audio Spectrograms (`audio/audio-beans`) | `samples/audio/audio-beans` (`audio-beans`) | BEANS ENAbirds | `[130, 768]` AST spectrogram tokens + `side.npy` (`[2, 33]`) |
| Multispectral Satellite EO (`eo/eo-eurosat`) | `samples/eo/eo-eurosat` (`eo-eurosat`) | EuroSAT 13-band Sentinel-2 | `[130, 1024]` Clay v1.5 tokens + `side.npy` (`[2, 10]`) |
| 3D Catalyst Surfaces (`catalysis/cat-oc20`) | `samples/catalysis/cat-oc20` (`cat-oc20`) | OC20 IS2RE OOD | `[139, 512]` EquiformerV2-31M tokens + `modality.npy` + `side.npy` (`[2, 32]`) |
| Multi-Spectra Molecules (`mol-multispectra/mol-multispectra`) | `samples/mol-multispectra/mol-multispectra` (`mol-multispectra`) | QM9 / Multi-Spectra / MassSpecGym | `[64, 256]` MultiSpectraAligner tokens + `modality.npy` + `side.npy` (`[2, 64]`) |
| Multi-Spectra Molecules (`mol-multispectra/mol-multispectra-noside`) | `samples/mol-multispectra/mol-multispectra-noside` (`mol-multispectra-noside`) | QM9 / Multi-Spectra / MassSpecGym | `[64, 256]` MultiSpectraAligner tokens + `modality.npy` (readout-free) |
| Live-Cell Video (`video/video-livecell`) | `samples/video/video-livecell` (`video-livecell`) | LIVECell 8-cell-line clips | `[80, 1024]` V-JEPA 2 tubelet tokens + `side.npy` (`[2, 8]`) |
| 2D Fluid PDE Video (`pde/pde-well`) | `samples/pde/pde-well` (`pde-well`) | The Well `turbulent_radiative_layer_2D` | `[130, 768]` Poseidon-B tokens + `side.npy` (`[2, 9]`) |
| Epigenomics Chromatin (`epi/epi-encode`) | `samples/epi/epi-encode` (`epi-encode`) | ENCODE GRCh38 K562 | `[130, 3072]` Enformer chromatin tokens + `side.npy` (`[2, 5]`) |
| Resting-State fMRI (`neuro/neuro-fmri`) | `samples/neuro/neuro-fmri` (`neuro-fmri`) | ABIDE-I PCP CC400 | `[132, 768]` BrainLM-111M tokens + `side.npy` (`[2, 2]`) |
<!-- END:CATALOG:trainkit-samples-table -->

Each two-row slice preserves real `array_index` and remapped offsets so you can run `scip-train preflight` end to end before preparing or requesting a full split (see [Full training data](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training#full-training-data) or [open an issue](https://github.com/InternLM/Sage-SciPerception/issues/new)).

## Install

Python 3.12. XTuner is pinned to a commit and loaded from a source checkout, so the recipe does not depend on which XTuner is installed:

```bash
WORK=/path/to/work
XTUNER=$WORK/xtuner
git clone https://github.com/InternLM/xtuner.git "$XTUNER"
git -C "$XTUNER" checkout 79b9615c53e1b23e11d4dc37fd7eb66bbcefb3df
```

Install XTuner's own training dependencies into the environment you run from, following [its installation guide](https://github.com/InternLM/xtuner/blob/79b9615c53e1b23e11d4dc37fd7eb66bbcefb3df/docs/en/get_started/installation.md) at the same commit. The recipe trains a frozen MoE base with tilewise FP8, so that guide's *Install GroupedGEMM* and *Install AdaptiveGEMM* steps both apply, as does its flash-attn recommendation. Then install `scipkit`:

```bash
python -m pip install .   # from the repository root, for the recipes in this checkout
```

Use `python -m pip install scipkit` for the latest published release. When testing changes to packaging or preflight, install from the checkout so the CLI and recipes use the same code.

CPU-only tests need neither XTuner nor GPUs:

```bash
uv run --no-project --with pytest --with ./evalkit --with ./trainkit --python 3.12 pytest trainkit/tests -q
```

Full XTuner integration tests (FSDP/DCP/MoE/MTP/Qwen3/GLM-5.3 raw training) live under `trainkit/tests_xtuner/` and run with XTuner on `PYTHONPATH`:

```bash
PYTHONPATH="$XTUNER" pytest trainkit/tests_xtuner -v
```

## Inputs

The default run reads **no projector weights**: only the component's `config.json`, for the architecture, the output width and the prompt layout.

```bash
WORK=/path/to/work
GLM=$WORK/GLM-5.3-Flash-BF16
PROJECTOR=$WORK/component/projectors/glm-5.3-flash/eeg/neu06
DATA=$WORK/training-samples/samples/eeg/neu06

hf download zai-org/GLM-5.3-Flash-BF16 \
  --revision f9fed3bbc82291073373d67452e9f25317ef7577 --local-dir "$GLM"
scip download glm-5.3-flash/eeg/neu06 --local-dir "$WORK/component"
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/eeg/neu06/*" --local-dir "$WORK/training-samples"
```

Replace `$DATA` with any of the 31 published sample directories above (matching `--include` and `$PROJECTOR`), or point it at your own export to train on your own data.

## Preflight

Preflight runs on CPU with the recipe's XTuner dataset, sampler and collator. It detects cached features or raw signals from the manifest and builds each distinct pack length once. It reuses the selected length for sizing and collation.

When running from this checkout, set the same `SCIP_SEED` and `SCIP_WARMUP_RATIO` before preflight and on every training node. The seed controls packing, sampling and the trainer. The warmup ratio sets the fraction of training steps used for learning-rate warmup. The example uses the defaults. `SCIP_PROJECTOR_SEED` separately controls random projector initialization.

```bash
RUN=${RUN:-$WORK/runs/trial}
SCIP_PACK_MAX_LENGTH=${SCIP_PACK_MAX_LENGTH:-2048}
SCIP_GLOBAL_BATCH_SIZE=${SCIP_GLOBAL_BATCH_SIZE:-2}
SCIP_PACK_CHUNK_SIZE=${SCIP_PACK_CHUNK_SIZE:-1}
SCIP_TOTAL_EPOCH=${SCIP_TOTAL_EPOCH:-1}
export SCIP_SEED=${SCIP_SEED:-42}
export SCIP_WARMUP_RATIO=${SCIP_WARMUP_RATIO:-0.1}
PYTHONPATH="$XTUNER" scip-train preflight \
  --manifest "$DATA/dataset.json" --model "$GLM" \
  --projector-config "$PROJECTOR/config.json" --work-dir "$RUN/preflight" \
  --pack-max-length "$SCIP_PACK_MAX_LENGTH" --global-batch-size "$SCIP_GLOBAL_BATCH_SIZE" \
  --total-epoch "$SCIP_TOTAL_EPOCH" --sp-size 8 --pack-chunk-size "$SCIP_PACK_CHUNK_SIZE"
```

Check `sizing.seed` and `sizing.warmup_steps` in `$RUN/preflight/preflight.json` before training. The report also lists pack counts, steps per epoch, total steps and dropped tail packs. Rerun preflight if you change either setting.

**Sizing constraints.** `global_batch_size` must be divisible by the data-parallel size, which is `world_size / sp_size`. Sixteen GPUs at SP8 give DP2, so the smallest global batch is 2. `pack_max_length` must be divisible by `sp_size`. With `round_up=False`, each epoch runs `packs // global_batch_size` steps and drops any incomplete final batch. A split with fewer packs than the global batch size yields zero steps.

Packing works on chunks of rows independently. The sample sets `--pack-chunk-size 1` so its two rows form two packs and fill one global batch. The full recipe uses a chunk size of 100000.

## Train

The full recipe was run on two eight-GPU nodes. The public sample was checked with XTuner's CPU preflight. Run the command once per node, with the same input paths and the preflight report available at `$RUN` on both nodes.

```bash
REPO=/path/to/Sage-SciPerception
RUN=${RUN:-$WORK/runs/trial}
export PYTHONPATH="$XTUNER"

export SCIP_MODEL_PATH="$GLM"
export SCIP_MANIFEST="$DATA/dataset.json"
export SCIP_PROJECTOR="$PROJECTOR"
export SCIP_PROJECTOR_SEED=20261129
read -r SCIP_PACK_MAX_LENGTH SCIP_GLOBAL_BATCH_SIZE SCIP_PACK_CHUNK_SIZE \
  SCIP_TOTAL_EPOCH SCIP_SP_SIZE SCIP_HF_INTERVAL < <(
  python -c 'import json,sys; s=json.load(open(sys.argv[1]))["sizing"]; print(*(s[k] for k in sys.argv[2:]))' \
    "$RUN/preflight/preflight.json" pack_max_length global_batch_size pack_chunk_size total_epoch sp_size steps_per_epoch
)
export SCIP_PACK_MAX_LENGTH SCIP_GLOBAL_BATCH_SIZE SCIP_PACK_CHUNK_SIZE SCIP_TOTAL_EPOCH SCIP_SP_SIZE SCIP_HF_INTERVAL
export SCIP_EXPERIMENT=${SCIP_EXPERIMENT:-neu06-projector-trial}
export XTUNER_WORK_DIR="$RUN/work_dir"

python -m torch.distributed.run \
  --nnodes 2 --nproc_per_node 8 \
  --node_rank "${NODE_RANK:?set by your launcher}" \
  --master_addr "${MASTER_ADDR:?set to the rank-0 host}" \
  --master_port "${MASTER_PORT:?pick one free port, the same on both replicas}" \
  "$XTUNER/xtuner/v1/train/cli/sft.py" \
  --config "$REPO/trainkit/recipes/projector_sft.py"
```

`SCIP_PROJECTOR_SEED` is recorded in the export. For the full data, set these values in your training shell, then rerun the Preflight and Train commands above.

```bash
DATA=/path/to/training-export
RUN=$WORK/runs/full
SCIP_PACK_MAX_LENGTH=16384
SCIP_GLOBAL_BATCH_SIZE=2
SCIP_PACK_CHUNK_SIZE=100000
SCIP_EXPERIMENT=neu06-projector-muon-8e-6
```

The recipe is scaled from a GLM multimodal SFT setup: SP8/EP8 with the deepep dispatcher, tilewise FP8 GEMM, `torch.compile`, the NoPE-MLA backends, chunked main CE (1024, token reduction), seven shared MTP depths at 0.1, Muon (lr 8e-6, `weight_decay` 0.1, `swap_optimizer`), constant LR after a 10% warmup, one epoch. The pack length and global batch come from the preflight. `SCIP_LR` is the only intended sweep knob and is written into every export.

## Export and evaluate

Each saved step writes `projector.safetensors` and a `config.json` whose `training` block records the learning rate, the sizing, the initialization and its seed, the manifest revision, the `dataset.json` and `features.json` the run read, and the encoder versions those files carry. Score an export with the [NEU06 evaluation guide](../examples/neu06/README.md).

## Warm start

To continue from a published projector instead of a fresh initialization, download its weights next to the `config.json` above and name the mode:

```bash
scip download glm-5.3-flash/eeg/neu06 --local-dir "$WORK/component"

export SCIP_PROJECTOR_INIT=warm-start
export SCIP_PROJECTOR_SHA256=3abbf3868cc6977b4a062bdd8938c045b65182a1b094e9cb3a2029394cf00f7e
unset SCIP_PROJECTOR_SEED
```

`SCIP_PROJECTOR_SHA256` is optional and is checked against the file about to be loaded; the value above is the one the component lists on Hugging Face.

## Single-node EP8 frozen FP8 training

[`recipes/projector_sft.py`](recipes/projector_sft.py) also runs on a single 8-GPU node by loading frozen MoE routed experts in FP8 (with blockwise scales and BF16 activations/attention) across `SP=8, EP=8`:

```bash
export SCIP_MODEL_PATH=/path/to/GLM-5.3-Flash-BF16
export SCIP_FP8_EXPERTS=/path/to/GLM-5.3-Flash-FP8
export SCIP_MANIFEST="$DATA/dataset.json"
export SCIP_PROJECTOR="$PROJECTOR"
export SCIP_EP_SIZE=8 SCIP_SP_SIZE=8 SCIP_GLOBAL_BATCH_SIZE=1
# Optional for side-channel-only projectors (such as sc-rna/hpancreas):
export SCIP_TRAIN_SIDE_ONLY=1

python -m torch.distributed.run --standalone --nproc-per-node 8 \
  "$XTUNER/xtuner/v1/train/cli/sft.py" \
  --config "$REPO/trainkit/recipes/projector_sft.py"
```

When `SCIP_TRAIN_SIDE_ONLY=1` is set, all core state/position projection tensors remain frozen (`0.0` gradient norm) and only the side-channel branch and head are updated.

## Pure-raw time-series joint training (SciTS)

In addition to frozen `sage-training-data-v1` feature caches, TrainKit supports pure-raw time-series joint SFT (`sage-training-raw-v1`), where the FP32 time-series encoder (`trainkit.ts_encoder`) runs online and trains jointly with the FP32 scientific projector while the LLM backbone stays frozen. Both **GLM-5.3-Flash** ([`recipes/projector_sft.py`](recipes/projector_sft.py)) and **Qwen3-8B** ([`recipes/qwen3_projector_sft.py`](recipes/qwen3_projector_sft.py)) support pure-raw mode (`SCIP_INPUT_MODE=raw`, `SCIP_TRAIN_ENCODER=1`, with independent encoder learning rate via `SCIP_ENCODER_LR`, cosine/constant LR schedules via `SCIP_LR_TYPE`/`SCIP_LR_MIN`/`SCIP_WARMUP_RATIO`, and checkpoint retention via `SCIP_CHECKPOINT_MAXKEEP`).

1. **Build a pure-raw manifest** (`dataset.json` with `schema: "sage-training-raw-v1"`):
   ```bash
   python tools/build_scits_raw.py \
     --input /path/to/train_en.jsonl --input /path/to/train_zh.jsonl \
     --output /path/to/raw-export \
     --time-series-root /path/to/signals \
     --encoder-package /path/to/ts_encoder
   ```
2. **Run CPU preflight** with the same [packing and warmup settings](#preflight) as training. For `sage-training-raw-v1`, preflight checks FP32 signals and encoder state counts without opening a feature cache. It checks up to two packs by default. Set `SCIP_PREFLIGHT_COLLATE_PACKS` to a positive integer to adjust that limit.
   ```bash
   PYTHONPATH="$XTUNER" scip-train preflight \
     --manifest /path/to/raw-export/dataset.json \
     --model /path/to/GLM-5.3-Flash-BF16 \
     --projector-config trainkit/configs/scits_glm53/config.json \
     --work-dir /path/to/preflight \
     --pack-max-length 8192 --global-batch-size 2 --sp-size 8
   ```
3. **Train jointly in pure-raw mode**:
   - **GLM-5.3-Flash** (`trainkit/recipes/projector_sft.py`, 2×8 BF16 or 1×8 with `SCIP_FP8_EXPERTS`):
     ```bash
     export SCIP_MODEL_PATH=/path/to/GLM-5.3-Flash-BF16
     export SCIP_MANIFEST=/path/to/raw-export/dataset.json
     export SCIP_PROJECTOR=trainkit/configs/scits_glm53
     export SCIP_INPUT_MODE=raw SCIP_TRAIN_ENCODER=1
     export SCIP_PROJECTOR_INIT=random SCIP_PROJECTOR_SEED=20261202
     export SCIP_PACK_MAX_LENGTH=8192 SCIP_GLOBAL_BATCH_SIZE=2 SCIP_SP_SIZE=8 SCIP_EP_SIZE=8
     export SCIP_LR_TYPE=cosine SCIP_LR=5e-5 SCIP_ENCODER_LR=2e-5 SCIP_LR_MIN=5e-6
     export XTUNER_WORK_DIR=/path/to/work_dir
     ```
   - **Qwen3-8B** (`trainkit/recipes/qwen3_projector_sft.py`, single-node 4–8 GPUs):
     set `SCIP_MODEL_PATH=/path/to/Qwen3-8B`, `SCIP_PROJECTOR=trainkit/configs/scits_qwen3_8b`, `SCIP_SP_SIZE=1`, `SCIP_EP_SIZE=1`, and launch `sft.py --config trainkit/recipes/qwen3_projector_sft.py`.
4. **Export & evaluate**: each `hf-N` export writes both `projector.safetensors` and `encoder/model.safetensors` in FP32 with full provenance. Evaluate exported raw checkpoints via `tools/eval_scits_glm53_checkpoint.py` (`--backend hf` or `--backend vllm` using `GlmRawTimeSeriesSession`) or `tools/eval_scits_qwen3_checkpoint.py`, and compute SciTS metrics with `tools/compute_scits_benchmark_metrics.py`. For low-GPU pipeline QA of GLM-5.3-Flash, `tools/build_mini_glm53_qa_checkpoint.py` builds a reduced-depth/reduced-expert checkpoint that retains every architectural component and kernel width.

   For vLLM requests, `GlmRawTimeSeriesSession` uses the repository's `modeling_projector.py` when present and falls back to TrainKit's installed projector module. Pass `--projector-code` to the GLM evaluation script or `projector_code=` to the session to select a specific implementation.
