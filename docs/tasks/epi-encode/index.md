# epi/epi-encode (ENCODE GRCh38 K562 Chromatin Tracks)

> Checkpoint interface and evaluation parameters for glm-5.3-flash/epi/epi-encode.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation parameters for `glm-5.3-flash/epi/epi-encode`; see [Modality overview](/modalities/biology/dna/) for background and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/epi/epi-encode` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Frozen encoder | `EleutherAI/enformer-official-rough` |
| Architecture | `atom` (`feature_dim=3072`, `hidden_dim=1024`, `max_atoms=65`, `side_dim=5`, `output_dim=4096`) |
| EvalKit dataset | [`epi-encode`](/docs/guides/evaluation/#datasets) (`encode-k562-chromatin-v1`, 1,936 chr8/chr9 chromosome-disjoint 1-kb loci, stdlib CPU) |
| Published score | Macro-F1 **62.63%** · Accuracy **62.76%** (step 564; +39.48 pp vs text baseline `23.16%`) |
| Checkpoint | [Projector (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/epi/epi-encode) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/epi/epi-encode/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/epi/epi-encode) (`samples/epi/epi-encode`, config `epi-encode`) |

## Download & CPU verification

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/epi/epi-encode --local-dir ./checkpoints
scip eval score --task epi-encode \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
