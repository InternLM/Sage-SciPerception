# BBBC021 Multi-Channel Fluorescence Microscopy (`micro-bbbc021`)

This example runs the released `glm-5.3-flash/microscopy/micro-bbbc021` projector on 3-channel MCF-7 fluorescence microscopy fields of view from the Broad Bioimage Benchmark Collection (**BBBC021 v1**: DNA/DAPI, F-actin, B-tubulin) for 12-class Mechanism-of-Action (MoA) classification. [`infer_micro_bbbc021.py`](infer_micro_bbbc021.py) loads the standalone `sage-projector-v1` checkpoint in pure PyTorch, projects 52 multi-scale OpenPhenom (`vit_small_patch16_256`) FOV tokens (`[52, 384]`) plus the calibrated 12-class readout side channel (`[12]`) into `[52, 4096]` `GLM-5.3-Flash-BF16` embeddings, and supports both CPU `--dry-run` verification and full pure-PyTorch generation.

## Benchmark results (frozen compound- and plate-disjoint test set, N = 392 FOVs)

Evaluated under EvalKit protocol `bbbc021-moa-v1` (12 unseen compounds, 19 unseen plates, `REFERENCES_SHA256 = 82d07353…69a13`):

| Method | 12-Class Macro-F1 (%) | Accuracy (%) | Correct / N | Invalid / Truncated |
| --- | ---: | ---: | ---: | ---: |
| `GLM-5.3-Flash-BF16` fluorescence-descriptor text baseline | 4.57 | 10.20 | 40 / 392 | 0 / 0 |
| Frozen OpenPhenom + calibrated readout (Gate 1) | 69.37 | 72.96 | 286 / 392 | 0 / 0 |
| **OpenPhenom Projector (`hf-776`) → `GLM-5.3-Flash-BF16`** | **65.33** | **68.62** | **269 / 392** | **0 / 0** |

## Inputs

| Input | Source | Revision / Digest | License |
| --- | --- | --- | --- |
| BBBC021 v1 fluorescence microscopy | [Broad Institute BBBC021](https://bbbc.broadinstitute.org/BBBC021) | Frozen test `REFERENCES_SHA256 = 82d07353…69a13` | Public domain / CC0 |
| Frozen cellular encoder | [`recursionpharma/OpenPhenom`](https://huggingface.co/recursionpharma/OpenPhenom) (`vit_small_patch16_256`) | SHA-256 `d3461fea…ec9` | See upstream |
| GLM-5.3-Flash-BF16 | [`zai-org/GLM-5.3-Flash-BF16`](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16) | `f9fed3bbc82291073373d67452e9f25317ef7577` | See upstream |
| Microscopy projector (`hf-776`) | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021) | `projector.safetensors` SHA-256 `76c39cad…a605` | Apache-2.0 |
| 2-row training sample (`sage-training-data-v1`) | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/microscopy/micro-bbbc021) | `scip-micro-bbbc021-openphenom-v1` | See dataset card |

## Quickstart

### 1. Dry-run projector verification on CPU (no LLM download required)

```bash
pip install "scipkit[infer]"

scip download glm-5.3-flash/microscopy/micro-bbbc021 --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/microscopy/micro-bbbc021/*" --local-dir ./training-samples

python examples/micro_bbbc021/infer_micro_bbbc021.py \
  --projector ./checkpoints/projectors/glm-5.3-flash/microscopy/micro-bbbc021 \
  --sample-features ./training-samples/samples/microscopy/micro-bbbc021/features \
  --row 0 \
  --dry-run
```

### 2. Pure-PyTorch generation with `GLM-5.3-Flash-BF16`

```bash
python examples/micro_bbbc021/infer_micro_bbbc021.py \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --projector ./checkpoints/projectors/glm-5.3-flash/microscopy/micro-bbbc021 \
  --sample-features ./training-samples/samples/microscopy/micro-bbbc021/features \
  --row 0
```

### 3. Score predictions on CPU with EvalKit

```bash
scip eval score --task micro-bbbc021 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl \
  --out-dir /path/to/score
```
