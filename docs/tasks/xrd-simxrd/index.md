# xrd/simxrd (SimXRD OL)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/xrd/simxrd.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/xrd/simxrd`; see [X-ray Diffraction (XRD)](/modalities/materials/xrd/) for modality overview and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/xrd/simxrd` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` (`feature_dim=512`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=110`, `output_dim=4096`) |
| Input channels | `[110, 512]` convolutional states; `atom_numbering=false` |
| EvalKit dataset | [`simxrd-ol`](/docs/guides/evaluation/#datasets) (`simxrd-ol-crystal7-text-maxbin0.1deg-v1`) |
| Published score | Accuracy **63.60%** (step 500) |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/xrd/simxrd/config.json) |
