# eeg/neu06 (SciTS NEU06)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/eeg/neu06.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/eeg/neu06`; see [Electroencephalogram (EEG)](/modalities/medicine/eeg/) for modality overview and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/eeg/neu06` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` (`feature_dim=512`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=512`, `output_dim=4096`) |
| Input channels | `[34, 512]` REVE-Base patch states with electrode/time positions; `atom_numbering=false` |
| EvalKit dataset | [`scits-neu06`](/docs/guides/evaluation/#datasets) (`scits-neu06-v1`) |
| Published score | Macro-F1 **72.01%** (step 4688) |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/eeg/neu06/config.json) |

End-to-end scripts and the reference training recipe are documented in the [NEU06 example](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/README.md) and [Training guide](/docs/guides/training/).
