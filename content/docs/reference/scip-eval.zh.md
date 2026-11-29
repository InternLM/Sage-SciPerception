---
title: scip-eval 命令行
linkTitle: scip-eval
description: EvalKit 评测命令行参数、输出 JSON 结构与 Python 评分接口说明。
weight: 30
icon: fa-solid fa-terminal
---

`scip-eval` 是 [EvalKit](https://github.com/InternLM/Sage-SciPerception/tree/main/evalkit) 的命令行入口。评分仅需 Python 3.12+ 与 [uv](https://docs.astral.sh/uv/)，在 CPU 上运行，无需 `torch`、`transformers` 或网络连接。

## 基本用法 {#usage}

```bash
uv run --project evalkit scip-eval --version
uv run --project evalkit scip-eval score --task <TASK> --references <PATH> --responses <PATH> [--out-dir <PATH>] [--only-responded]
```

当前包版本为 `0.1.0`。

## `scip-eval score` 参数 {#score}

| 选项 | 必填 | 说明 |
|---|---|---|
| `--task` | 是 | `evalkit.datasets.DATASETS` 中注册的任务 ID（当前为 `scits-neu06`）。 |
| `--references` | 是 | 冻结参考集路径（例如 SciTS `meta_data.jsonl`）。 |
| `--responses` | 是 | 预测结果 JSONL 路径，每行包含 `eval_id`、`content` 及可选 `status`、`run_id`。 |
| `--out-dir` | 否 | 输出目录；指定后写入 `summary.json` 与 `scores.jsonl`。 |
| `--only-responded` | 否 | 仅对 `--responses` 中出现的冻结 ID 计分，并将 `scope` 标记为子集。默认对全部冻结 ID 计分，缺失 ID 按空内容处理。 |

命令执行后会在标准输出打印 `summary.json` 的内容。

## 输出结构 {#outputs}

指定 `--out-dir` 时，`evalkit.score.write_outputs` 会写入两个文件：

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
)
write_outputs(result, Path("/path/to/run/score"))
```

`evalkit.contract.read_predictions` 会校验运行一致性：如果单个 JSONL 文件混有多个 `run_id`，或同时包含带 `run_id` 与不带 `run_id` 的记录，读取阶段会直接报错拒绝聚合。

> [!TIP] 训练预检命令行
> TrainKit 还提供 `scip-train preflight`，用于在 CPU 上统计 token 长度、XTuner 打包与 collator 对齐情况（`scip-train neu06-preflight` 作为别名保留）。详见[训练指南](/docs/guides/training/#preflight)。
