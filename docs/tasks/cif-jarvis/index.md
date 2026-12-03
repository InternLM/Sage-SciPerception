# cif/jarvis (JARVIS-DFT)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/cif/jarvis.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/cif/jarvis`; see [Crystals](/modalities/materials/cif/) for modality overview, datasets, and demos.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/cif/jarvis` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` (`feature_dim=64`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=512`, `output_dim=4096`, 4,314,304 params) |
| Input channels | `[num_atoms, 64]` (CHGNet 0.3.0 atom states); `atom_numbering=false` |
| EvalKit dataset | [`llm4mat-jarvis`](/docs/guides/evaluation/#datasets) (`llm4mat-jarvis-formation-energy-cif-v1`) |
| Published score | MAD/MAE **15.03** (step 2822) |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/cif/jarvis/config.json) |

Used as the default checkpoint in [Get started](/docs/start/) and [`examples/vllm_cif.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_cif.py).
