# mol3d/mol3d-qm9 (QM9 3D Molecular HOMO-LUMO Gap)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/mol3d/mol3d-qm9.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/mol3d/mol3d-qm9`; see [3D Molecules](/modalities/chemistry/molecule/) for modality background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/mol3d/mol3d-qm9` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` (`frozen-fp8-single-node-ep8`) |
| Architecture | `atom` (`feature_dim=512`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=29`, `side_dim=32`, `side_hidden_dim=128`, `output_dim=4096`) |
| Input channels | Up to 29 per-atom 512-dim frozen Uni-Mol (`dptech/Uni-Mol-Models`, `mol_pre_all_h_220816.pt`) states (`[<=29, 512]`, `float16`) + 5-fold calibrated 32-dim HOMO-LUMO gap `side` vector (`[32]`, `float32`, 30 RBF bins in `[1.0, 14.0]` eV + mean/sigma); `atom_numbering=false` |
| EvalKit dataset | [`mol3d-qm9`](/docs/guides/evaluation/#datasets) (`qm9-3d-gap-v1`, 10,000 frozen zero-overlap QM9 test conformers, stdlib CPU) |
| Published score | MAD/MAE **8.58** · MAE **0.1245 eV** · RMSE **0.1792 eV** · R² **0.9803** (step 1,998; 9.35× over `0.92` SMILES text baseline and +36.8% over `6.27` standalone readout) |
| Checkpoint & readout | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9/config.json) · [5-fold Uni-Mol readout](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/mol3d/mol3d-qm9) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/mol3d/mol3d-qm9) (`samples/mol3d/mol3d-qm9`, config `mol3d-qm9`) |

## Quick CPU verification & evaluation

[`examples/mol3d_qm9/infer_mol3d_qm9.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/mol3d_qm9/infer_mol3d_qm9.py) implements the full 15-layer `UniMolEncoder` and 5-fold `ReadoutMLP` in pure PyTorch (zero `unicore` or `unimol_tools` dependency):

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/mol3d/mol3d-qm9 --local-dir ./checkpoints
hf download internlm/Sage-SciPerception --include "encoders/mol3d/mol3d-qm9/*" --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/mol3d/mol3d-qm9/*" --local-dir ./training-samples

python examples/mol3d_qm9/infer_mol3d_qm9.py \
  --sample-features ./training-samples/samples/mol3d/mol3d-qm9/features \
  --row 0 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/mol3d/mol3d-qm9 \
  --dry-run-embeds

scip eval score --task mol3d-qm9 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
