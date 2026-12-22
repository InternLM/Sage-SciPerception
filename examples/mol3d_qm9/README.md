# QM9 3D Molecular Conformer HOMO-LUMO Gap (`mol3d-qm9`)

This example runs the released `glm-5.3-flash/mol3d/mol3d-qm9` projector together with the 5-fold calibrated Uni-Mol readout ensemble (`encoders/mol3d/mol3d-qm9/`) on 3D organic molecular conformers from **QM9** (B3LYP/6-31G(2df,p) HOMO-LUMO gap in eV). [`infer_mol3d_qm9.py`](infer_mol3d_qm9.py) implements the full 15-layer `UniMolEncoder` and `ReadoutMLP` in pure PyTorch (zero `unicore` or `unimol_tools` dependency), supports zero-download CPU projection checks from the 2-row `sage-training-data-v1` slice (`--sample-features`), and can optionally query a vLLM `--enable-prompt-embeds` server (`--api-base`).

## Benchmark results (frozen 10,000-molecule QM9 test set)

Evaluated under EvalKit protocol `qm9-3d-gap-v1` (0 InChIKey/SMILES overlap with train/val, `REFERENCES_SHA256 = feda698d…6f6e`):

| Method | MAD/MAE ↑ | MAE (eV) ↓ | RMSE (eV) ↓ | R² ↑ | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| `GLM-5.3-Flash-BF16` SMILES text baseline | 0.9171 | 1.1643 | 1.4232 | -0.2402 | 10,000 / 10,000 |
| Frozen Uni-Mol + 5-fold calibrated readout (Gate 1) | 6.2704 | 0.1703 | 0.2351 | 0.9662 | 10,000 / 10,000 |
| **Uni-Mol Projector (`hf-1998`) → `GLM-5.3-Flash-BF16`** | **8.5756** | **0.1245** | **0.1792** | **0.9803** | **10,000 / 10,000** |

## Inputs

| Input | Source | Revision / Digest | License |
| --- | --- | --- | --- |
| QM9 3D conformers | Ramakrishnan et al. 2014 / PyG `qm9_v3` | Frozen test `REFERENCES_SHA256 = feda698d…6f6e` | CC BY 4.0 |
| Frozen 3D molecular encoder | [`dptech/Uni-Mol-Models`](https://huggingface.co/dptech/Uni-Mol-Models) (`mol_pre_all_h_220816.pt`) | SHA-256 `7f5f14bb…46a7` | MIT |
| 5-fold calibrated readout | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/mol3d/mol3d-qm9) | `readout_fold0..4.pt` + `readout_report.json` | Apache-2.0 |
| GLM-5.3-Flash-BF16 | [`zai-org/GLM-5.3-Flash-BF16`](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16) | `f9fed3bbc82291073373d67452e9f25317ef7577` | See upstream |
| 3D molecule projector (`hf-1998`) | [`internlm/Sage-SciPerception`](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9) | `projector.safetensors` SHA-256 `26c90049…3836` | Apache-2.0 |
| 2-row training sample (`sage-training-data-v1`) | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/mol3d/mol3d-qm9) | `scip-mol3d-qm9-unimol-v1` | CC BY 4.0 |

## Quickstart

### 1. Dry-run projector verification from the 2-row sample slice (CPU)

```bash
pip install "scipkit[infer]"

scip download glm-5.3-flash/mol3d/mol3d-qm9 --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/mol3d/mol3d-qm9/*" --local-dir ./training-samples

python examples/mol3d_qm9/infer_mol3d_qm9.py \
  --sample-features ./training-samples/samples/mol3d/mol3d-qm9/features \
  --row 0 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/mol3d/mol3d-qm9 \
  --dry-run-embeds
```

### 2. End-to-end 3D `.xyz` conformer inference (Uni-Mol → 5-fold Readout → Projector → vLLM)

```bash
hf download internlm/Sage-SciPerception --include "encoders/mol3d/mol3d-qm9/*" --local-dir ./checkpoints

python examples/mol3d_qm9/infer_mol3d_qm9.py \
  --unimol-ckpt /path/to/mol_pre_all_h_220816.pt \
  --readout-dir ./checkpoints/encoders/mol3d/mol3d-qm9 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/mol3d/mol3d-qm9 \
  --api-base http://127.0.0.1:8000/v1 \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --model sage-sciperception
```

### 3. Score predictions on CPU with EvalKit

```bash
scip eval score --task mol3d-qm9 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl \
  --out-dir /path/to/score
```
