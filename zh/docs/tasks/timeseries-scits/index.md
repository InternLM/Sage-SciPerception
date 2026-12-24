# timeseries/scits（纯原始联合科学时序）

> glm-5.3-flash/timeseries/scits 联合权重接口规格与 20+1 项双语基准实测成绩。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出纯原始联合训练科学时序权重 `glm-5.3-flash/timeseries/scits` 的技术接口与评测汇总；各物理信号子域背景与明细请查看[天文信号](/modalities/earth/astronomy/)、[地震波](/modalities/earth/seismic/)、[气象时序](/modalities/earth/weather/)、[生物声学](/modalities/biology/bioacoustics/)、[雷达信号](/modalities/engineering/radar/)与[工业振动](/modalities/engineering/vibration/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/timeseries/scits` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 联合结构 | `atom` projector（`feature_dim=1024`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=512`、`output_dim=4096`）+ 联合训练 `TimeSeriesEncoder`（编码器 `126.7M` + Projector `5.3M` = `132.0M` 可训练参数） |
| 输入通道 | 原始一维/多通道波形（`[T, C]`，最长 240,000 点，`float32`），由随附 `encoder/` 在线编码为 1,024 维状态 |
| 训练配方 | 纯原始 `sage-training-raw-v1`（252 万中英双语样本，1 epoch / 6,130 步，8K packing，开启 `SCIP_ENCODER_GRAD_CKPT=1`） |
| 发布成绩 | 20 项主评测集平均准确率 **EN 82.77% / ZH 79.70%** · F1 **68.87% / 67.46%** · UAR **69.03% / 66.32%** · CWRU 故障直径 **98.75%** / 故障位置 **100.00%** |
| 权重与编码器 | [Projector 与随附编码器（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/timeseries/scits) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/timeseries/scits/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/timeseries/scits)（`samples/timeseries/scits`，config `scits`） |

## 快速下载与评测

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
