# protein-seq/mpbind (MPBind)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/protein-seq/mpbind.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/protein-seq/mpbind`; see [Proteins](/modalities/biology/protein/) for modality overview, datasets, and demos.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/protein-seq/mpbind` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` (`feature_dim=1280`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=512`, `side_dim=2`, `side_hidden_dim=128`, `readout_classes=1`, `task_head_outputs=1`, `output_dim=4096`) |
| Input channels | Per-residue 1,280-dim ESM-2 states + per-residue 2-dim `side`; `atom_numbering=true` (`payload_labels` supported) |
| EvalKit dataset | [`mpbind-ba1`](/docs/guides/evaluation/#datasets) (`mpbind-ppi-reconstructed-ba1-sequence-sites-v1`) |
| Published score | Per-protein F1 **61.12%** (step 100) |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/protein-seq/mpbind/config.json) |
