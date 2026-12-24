# spectra/qm9s (QM9S)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/spectra/qm9s.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/spectra/qm9s`; see [Spectra](/modalities/chemistry/spectra/) for modality overview, datasets, and demos.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/spectra/qm9s` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` (`feature_dim=50`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=384`, `discrete_dim=16`, `discrete_sizes=[3]`, `output_dim=4096`) |
| Input channels | `nodes.npy` `[347, 50]` (`log10(x + 1)` patches) + `discrete` `[347, 1]` (`0`/`1`/`2`); `atom_numbering=true` |
| EvalKit dataset | [`qm9s-allspectra`](/docs/guides/evaluation/#datasets) (`diffspectra-compute-metrics-v1`) |
| Published score | Acc@1 **49.75%** (step 8037) |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/spectra/qm9s/config.json) |
