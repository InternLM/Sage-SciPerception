# neuro/neuro-fmri (ABIDE-I CC400 Resting-State fMRI)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/neuro/neuro-fmri.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/neuro/neuro-fmri`; see [Modality overview](/modalities/medicine/eeg/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/neuro/neuro-fmri` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `BrainLM-111M` |
| Architecture | `atom` (`feature_dim=768`, `hidden_dim=1024`, `max_atoms=66`, `side_dim=2`, `output_dim=4096`) |
| EvalKit dataset | [`neuro-fmri`](/docs/guides/evaluation/#datasets) (`abide-pcp-cc400-v1`, 307 subject-disjoint subjects across 20 sites, stdlib CPU) |
| Published score | Macro-F1 **55.94%** · Accuracy **57.98%** (step 592; +10.47 pp vs text baseline `45.47%`) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/neuro/neuro-fmri) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/neuro/neuro-fmri/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/neuro/neuro-fmri) (`samples/neuro/neuro-fmri`, config `neuro-fmri`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/neuro/neuro-fmri --local-dir ./checkpoints
scip eval score --task neuro-fmri \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
