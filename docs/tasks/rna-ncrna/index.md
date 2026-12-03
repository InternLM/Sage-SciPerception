# rna/ncrna (BEACON ncRNA)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/rna/ncrna.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/rna/ncrna`; see [RNA](/modalities/biology/rna/) for modality overview, datasets, and demos.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/rna/ncrna` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` (`feature_dim=640`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=1024`, `side_dim=13`, `side_hidden_dim=128`, `output_dim=4096`) |
| Input channels | Per-nucleotide 640-dim RNA-FM states + per-object broadcast 13-dim `side`; `atom_numbering=false` |
| EvalKit dataset | [`beacon-ncrna`](/docs/guides/evaluation/#datasets) (`beacon-rna-bioinstructions-v1`) |
| Published score | Accuracy **97.35%** (step 200) |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/rna/ncrna/config.json) |
