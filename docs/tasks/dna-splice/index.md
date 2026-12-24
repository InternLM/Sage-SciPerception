# dna/splice (GUE splice)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/dna/splice.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/dna/splice`; see [DNA](/modalities/biology/dna/) for modality overview and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/dna/splice` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` (`feature_dim=3`, `hidden_dim=256`, `index_dim=8`, `max_atoms=1`, `output_dim=4096`) |
| Input channels | `[1, 3]` calibrated DNABERT-2 readout tensor; `atom_numbering=false` |
| EvalKit dataset | [`gue-splice`](/docs/guides/evaluation/#datasets) (`gue-splice-reconstructed-mcc-v1`) |
| Published score | MCC **87.87%** (step 50) |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/dna/splice/config.json) |
