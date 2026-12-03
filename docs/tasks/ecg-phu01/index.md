# ecg/phu01 (SciTS PHU01)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/ecg/phu01.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/ecg/phu01`; see [Electrocardiogram (ECG)](/modalities/medicine/ecg/) for modality overview and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/ecg/phu01` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` (`feature_dim=768`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=512`, `output_dim=4096`) |
| Input channels | `[360, 768]` lead-aligned ST-MEM patch states; `atom_numbering=false` |
| EvalKit dataset | [`scits-phu01`](/docs/guides/evaluation/#datasets) (`scits-classification-text-3dp-ecg100hz-v1`) |
| Published score | Macro-F1 **71.53%** (step 1068) |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/ecg/phu01/config.json) |
