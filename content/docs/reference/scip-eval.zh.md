---
title: scip-eval 命令行
linkTitle: scip-eval
description: EvalKit 评测命令行参数、输出 JSON 结构与 Python 评分接口说明。
weight: 30
icon: fa-solid fa-terminal
---

`scip-eval` 是 [EvalKit](https://github.com/InternLM/Sage-SciPerception/tree/main/evalkit) 的命令行入口。评分仅需 Python 3.12+ 与 [uv](https://docs.astral.sh/uv/)，在 CPU 上运行，无需 `torch`、`transformers` 或网络连接。

## 基本用法 {#usage}

通过 `pip install scipkit`（同时提供 `scip` 与 `scip-eval`）安装，或在源码目录直接运行：

```bash
scip --version
scip list --json
scip doctor --json
scip eval score --task <TASK> --references <PATH> --responses <PATH> [--out-dir <PATH>] [--only-responded] [--workers <N>] [--format {json,markdown}]
```

`scip-eval`（及 `scip eval`）提供 `list`、`doctor` 与 `score` 子命令，并支持以 `--dataset` 作为 `--task` 别名（同时提供 `scip scorecard` 用于生成、校验与渲染社区评测榜单）。当前 `scipkit` 版本为 `0.4.0`。

## `scip-eval score` 参数 {#score}

| 选项 | 必填 | 说明 |
|---|---|---|
| `--task`、`--dataset` | 是 | `evalkit.datasets.DATASETS` 中注册的 29 个任务 ID：`astro-desi`、`atom3d-psr`、`audio-beans`、`beacon-ncrna`、`cat-oc20`、`em-uhcsdb`、`eo-eurosat`、`epi-encode`、`gue-splice`、`hep-jetclass`、`hpancreas`、`llm4mat-jarvis`、`med3d-ct`、`micro-bbbc021`、`mol-multispectra`、`mol3d-qm9`、`mpbind-ba1`、`msms-massspecgym`、`neuro-fmri`、`nmr-elucidation`、`pde-well`、`qm9s-allspectra`、`scits-neu06`、`scits-phu01`、`sensor-pamap2`、`simxrd-ol`、`video-livecell`、`weather-era5`、`wsi-pathology`。详见[已注册数据集](/docs/guides/evaluation/#datasets)。 |
| `--references` | 是 | 冻结参考集文件或目录路径（例如 SciTS `meta_data.jsonl`）。 |
| `--responses` | 是 | 预测结果 JSONL 路径，每行包含 `eval_id`、`content` 及可选 `status`、`run_id`。 |
| `--out-dir` | 否 | 输出目录；指定后写入 `summary.json` 与 `scores.jsonl`。 |
| `--only-responded` | 否 | 仅对 `--responses` 中出现的冻结 ID 计分，并将 `scope` 标记为子集。默认对全部冻结 ID 计分，缺失 ID 按空内容处理。 |
| `--workers` | 否 | 并行指标数据集（如 `qm9s-allspectra`）的工作进程数（默认：`1`）。 |
| `--format` | 否 | 标准输出格式：`json`（默认）或 `markdown` 汇总表。 |

大多数数据集在 CPU 上仅依赖 Python 3.12 标准库；可选运行时依赖适用于 `atom3d-psr`（`scipy`，仅原始 LMDB 输入提取需 `lmdb`）、`hpancreas`（`h5py`）、`mol-multispectra`（`rdkit`）以及 `qm9s-allspectra` / `nmr-elucidation`（`rdkit`、`myopic-mces`、`pulp`）。命令执行后会在标准输出打印 `summary.json` 的内容。

## 输出结构 {#outputs}

指定 `--out-dir` 时，`evalkit.score.write_outputs` 会写入两个文件。其中信封字段（`task`、`dataset`、`protocol`、`source`、`references_sha256`、`scope`、`responses`、`run`）在所有数据集间共享，协议元信息、指标键名与逐题字段按数据集协议区分（以下以 `scits-neu06` 为例）：

- **`summary.json`**：顶层字段包含 `task`、`dataset`、`protocol`、`source`、`classes`、`references_sha256`、`rules`、`scope`、`responses`（`path`、`unique_ids`、`superseded_records`、`unexpected_ids`）、`run`（`bound`、`run_id`、`unbound_records`）、`rows`、`macro_f1`、`accuracy`、`correct`、`invalid`、`missing`、`statuses` 与 `per_class`。
- **`scores.jsonl`**：每行对应一条受评样本，包含 `eval_id`、`reference`、`prediction`、`valid`、`correct` 与 `status`。

## Python 接口 {#python}

```python
from pathlib import Path
from evalkit.score import score_files, write_outputs

result = score_files(
    "scits-neu06",
    Path("/path/to/SciTS/meta_data.jsonl"),
    Path("/path/to/run/responses.jsonl"),
    only_responded=False,
    workers=1,
)
write_outputs(result, Path("/path/to/run/score"))
```

`evalkit.contract.read_predictions` 会校验运行一致性：如果单个 JSONL 文件混有多个 `run_id`，或同时包含带 `run_id` 与不带 `run_id` 的记录，读取阶段会直接报错拒绝聚合。

> [!TIP] 训练预检命令行
> TrainKit 还提供 `scip-train preflight`，用于在 CPU 上统计 token 长度、XTuner 打包与 collator 对齐情况（`scip-train neu06-preflight` 作为别名保留）。详见[训练指南](/docs/guides/training/#preflight)。
