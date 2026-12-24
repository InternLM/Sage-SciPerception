# pde/pde-well (The Well 2D Turbulent Radiative PDE)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/pde/pde-well.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/pde/pde-well`; see [Modality overview](/modalities/engineering/vibration/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/pde/pde-well` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `Poseidon-B` |
| Architecture | `atom` (`feature_dim=768`, `hidden_dim=1024`, `max_atoms=65`, `side_dim=9`, `output_dim=4096`) |
| EvalKit dataset | [`pde-well`](/docs/guides/evaluation/#datasets) (`the-well-trl2d-tcool-v1`, 855 trajectory-disjoint 4-frame clips, stdlib CPU) |
| Published score | Macro-F1 **74.11%** · Accuracy **74.50%** · `log10` MAE **0.0672** (step 614; beats Gate 1 `73.19%` and 13.1× lower MAE vs text) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/pde/pde-well) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/pde/pde-well/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/pde/pde-well) (`samples/pde/pde-well`, config `pde-well`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/pde/pde-well --local-dir ./checkpoints
scip eval score --task pde-well \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
