# timeseries/scits (Unified Pure-Raw Scientific Time Series)

> Checkpoint interface and 20+1 bilingual benchmark results for glm-5.3-flash/timeseries/scits.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Technical interface and evaluation summary for the unified pure-raw scientific time-series checkpoint `glm-5.3-flash/timeseries/scits`. See the modality pages for [Astronomy](/modalities/earth/astronomy/), [Seismology](/modalities/earth/seismic/), [Meteorology](/modalities/earth/weather/), [Bioacoustics](/modalities/biology/bioacoustics/), [Radar Signals](/modalities/engineering/radar/), and [Industrial Vibration](/modalities/engineering/vibration/).

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/timeseries/scits` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` projector (`feature_dim=1024`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=512`, `output_dim=4096`) + jointly trained `TimeSeriesEncoder` (`126.7M` encoder + `5.3M` projector = `132.0M` trainable params) |
| Input channels | Raw 1D / multi-channel waveforms (`[T, C]`, up to 240,000 points, `float32`) encoded online into 1,024-dim states via bundled `encoder/` |
| Training recipe | Pure-raw `sage-training-raw-v1` (2.52M bilingual signals, 1 epoch, 6,130 steps, 8K packing, `SCIP_ENCODER_GRAD_CKPT=1`) |
| Published score | 20-set Avg Acc **82.77%** (EN) / **79.70%** (ZH) · F1 **68.87% / 67.46%** · UAR **69.03% / 66.32%** · CWRU Diameter **98.75%** / Position **100.00%** |
| Checkpoint & encoder | [Projector & bundled encoder (`internlm/Sage-SciPerception`)](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/timeseries/scits/config.json) |
| Training sample | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits) (`samples/timeseries/scits`, config `scits`) |

## Quick download & evaluation

```bash
pip install "scipkit[infer]"
hf download internlm/Sage-SciPerception \
  --include "projectors/glm-5.3-flash/timeseries/scits/*" --local-dir ./checkpoints

python tools/eval_scits_glm53_checkpoint.py \
  --checkpoint ./checkpoints/projectors/glm-5.3-flash/timeseries/scits \
  --base-model /path/to/GLM-5.3-Flash-BF16 \
  --api-base http://127.0.0.1:8000/v1 \
  --model sage-sciperception \
  --test-dir /path/to/scits_test_jsonl \
  --time-series-root /path/to/scits_raw_signals \
  --output-dir ./eval_out
```
