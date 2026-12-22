# hPancreas single-cell annotation

This example runs the released `glm-5.3-flash/sc-rna/hpancreas` projector together with the B0 whole-human scGPT readout encoder (`encoders/sc-rna/hpancreas/`) on the official 4,218-cell hPancreas query split (`demo_test.h5ad`, 11 cell types including the unseen `"MHC class II"` class). [`scgpt_features.py`](scgpt_features.py) extracts the 33 contextualized scGPT states and calibrated 10-class probabilities in pure PyTorch (without requiring the `scgpt` package), [`generate_hpancreas.py`](generate_hpancreas.py) sends the projected prompt embeddings to vLLM, and [EvalKit](../../evalkit/) scores the answers on CPU.

| Run | 11-class Macro-F1 (%) | 10-seen Macro-F1 (%) | Accuracy (%) | Valid predictions |
| --- | ---: | ---: | ---: | ---: |
| Side-only B0 projector (`hf-858`) | 79.73 | 87.70 | 94.93 | 4,210 / 4,218 |

## Inputs

| Input | Source | Revision | License |
| --- | --- | --- | --- |
| hPancreas query split (`demo_test.h5ad`) | Official scGPT pancreas bundle | SHA-256 `1977b282…3f465` | See upstream |
| B0 scGPT readout weights | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/sc-rna/hpancreas) (`encoders/sc-rna/hpancreas/`) | `readout.pt` SHA-256 `f278deb5…531e` | MIT (scGPT code) / Apache-2.0 (tuned readout) |
| GLM-5.3-Flash-BF16 | [`zai-org/GLM-5.3-Flash-BF16`](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16) | `f9fed3bbc82291073373d67452e9f25317ef7577` | See upstream |
| hPancreas projector | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) | `v0.2.2` | Apache-2.0 |
| 2-row training sample (`sage-training-data-v1`) | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/sc-rna/hpancreas) (`samples/sc-rna/hpancreas/`) | `scip-hpancreas-cellxgene-b0-readout-v1` | See dataset card |

## Score existing predictions (CPU)

```bash
scip-eval score --task hpancreas \
  --references /path/to/demo_test.h5ad \
  --responses /path/to/responses.jsonl \
  --out-dir /path/to/score
```

`scip-eval score --task hpancreas` verifies that `demo_test.h5ad` matches the frozen 4,218-cell digest (`d637cc52…6d2b`) and requires `h5py` (`pip install "scipkit[bio]"` or `uv run --with h5py`).

## Extract scGPT features (pure PyTorch, CPU or GPU)

Download the projector and matching B0 readout encoder, then extract standardized `[N, 33, 512]` float16 states and calibrated `[N, 10]` side probabilities directly from `demo_test.h5ad`:

```bash
pip install "scipkit[infer,bio]"

scip download glm-5.3-flash/sc-rna/hpancreas --local-dir ./checkpoints
hf download internlm/Sage-SciPerception --include "encoders/sc-rna/hpancreas/*" --local-dir ./checkpoints

python examples/hpancreas/scgpt_features.py \
  --h5ad /path/to/demo_test.h5ad \
  --encoder-dir ./checkpoints/encoders/sc-rna/hpancreas \
  --out ./run/features \
  --device cpu
```

For full 4,218-cell throughput, pass `--device cuda` when a GPU is available.

## Verify prompt assembly and generate answers

First check prompt assembly on CPU without starting vLLM (`--dry-run`):

```bash
python examples/hpancreas/generate_hpancreas.py \
  --features ./run/features \
  --projector ./checkpoints/projectors/glm-5.3-flash/sc-rna/hpancreas \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --query /path/to/demo_test.h5ad \
  --dry-run
```

Start a matching vLLM server with `--enable-prompt-embeds` (see the [examples overview](../README.md)), then generate and score answers:

```bash
python examples/hpancreas/generate_hpancreas.py \
  --features ./run/features \
  --projector ./checkpoints/projectors/glm-5.3-flash/sc-rna/hpancreas \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --query /path/to/demo_test.h5ad \
  --api-base http://127.0.0.1:8000/v1 \
  --model sage-sciperception \
  --out ./run/responses.jsonl

scip eval score --task hpancreas \
  --references /path/to/demo_test.h5ad \
  --responses ./run/responses.jsonl \
  --out-dir ./run/score
```

## Training data format (`sage-training-data-v1`)

Frozen scGPT cell features are exported in the standard `sage-training-data-v1` layout (see [`trainkit/README.md`](../../trainkit/README.md#training-data) and the 2-row slice under `samples/sc-rna/hpancreas` in [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training)):

```text
<export>/
  dataset.json              # schema: "sage-training-data-v1", side_features_per_object: true
  train.jsonl               # instruction rows with array_index pointers
  features/
    features.json           # modality: "sc-rna", feature_dim: 512, maximum_tokens: 33, side_dim: 10
    index.jsonl             # per-cell metadata
    offsets.npy             # int64 slice boundaries [N + 1]
    nodes.npy               # float16 standardized scGPT states [sum(T_i), 512], T_i <= 33
    side.npy                # float32 calibrated 10-class probabilities [N, 10] (broadcast per cell)
```

Verify packing and collate sizing on CPU with `scip train preflight` (with XTuner on `PYTHONPATH`; see [`trainkit/README.md`](../../trainkit/README.md#preflight)):

```bash
PYTHONPATH="$XTUNER" scip train preflight \
  --manifest ./training-samples/samples/sc-rna/hpancreas/dataset.json \
  --model /path/to/GLM-5.3-Flash-BF16 \
  --projector-config ./checkpoints/projectors/glm-5.3-flash/sc-rna/hpancreas/config.json \
  --work-dir ./run/preflight \
  --pack-max-length 2048 --global-batch-size 2 --pack-chunk-size 1 --total-epoch 1 --sp-size 8
```
