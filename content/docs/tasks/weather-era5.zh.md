---
title: weather/weather-era5（WeatherBench2 ERA5 三维大气环流分型预报）
linkTitle: weather/weather-era5
description: glm-5.3-flash/weather/weather-era5 checkpoint 接口规格与评测参数。
weight: 160
---

本页列出 `glm-5.3-flash/weather/weather-era5` 的技术接口与评测参数；模态背景与数据说明请查看[气象模态](/modalities/earth/weather/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/weather/weather-era5` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 投影结构 | `atom`（`feature_dim=1024`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=65`、`side_dim=4`、`side_hidden_dim=128`、`output_dim=4096`） |
| 输入通道 | 65 个标准化 1,024 维冻结 ClimaX-5.625° 全局大气 token（`[65, 1024]`，`float16`：1 个全局均值 + 8×8 空间池化块，覆盖 `32 × 64` 网格 34 个 ERA5 变量通道）+ 校准 4 类环流 `side` 向量（`[4]`，`float32`，`NAO+` / `NAO-` / `Atlantic Ridge` / `Scandinavian Blocking`，`temperature=1.6999`）；`atom_numbering=false` |
| EvalKit 数据集 | [`weather-era5`](/docs/guides/evaluation/#datasets)（`weatherbench2-synoptic-v1`，1,448 个 2019–2020 跨年隔离测试状态，纯标准库 CPU 计分） |
| 发布成绩 | 4 类宏平均 F1 **71.11%** · 准确率 **73.76%**（`1,068 / 1,448`，第 812 步；在全部四个环流型上全面超越文本基线 `41.97%`、+72h 持续性基线 `55.59%` 与独立 ClimaX 读出头 `67.75%`） |
| 权重 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/weather/weather-era5) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/weather/weather-era5/config.json) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/weather/weather-era5)（`samples/weather/weather-era5`，config `weather-era5`） |

## CPU 自检与评测

[`examples/weather_era5/infer_weather_era5.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/weather_era5/infer_weather_era5.py) 支持在纯 PyTorch 环境下直接用 2-row 公开切片做投影前向校验：

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/weather/weather-era5 --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/weather/weather-era5/*" --local-dir ./training-samples

python examples/weather_era5/infer_weather_era5.py \
  --projector ./checkpoints/projectors/glm-5.3-flash/weather/weather-era5 \
  --features ./training-samples/samples/weather/weather-era5/features \
  --index 0 --dry-run

scip eval score --task weather-era5 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
