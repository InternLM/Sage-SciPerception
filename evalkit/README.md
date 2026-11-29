# EvalKit

EvalKit 维护版本化评测协议、评分和预测生成循环。评分在 CPU 上运行，不需要 torch、transformers 或网络。

## 安装与评分

需要 Python 3.12 和 `uv`。在包含 `evalkit/` 的目录运行：

```bash
uv run --project evalkit scip-eval score --task scits-neu06 \
  --references <SciTS>/meta_data.jsonl \
  --responses <run>/responses.jsonl \
  --out-dir <run>/score
```

`<SciTS>` 为 [OpenTSLab/SciTS](https://huggingface.co/datasets/OpenTSLab/SciTS) revision `6ce690e904898cc8fd9014ea2e5bebdfa749c1d2` 的本地副本。命令打印汇总，并在 `--out-dir` 写入 `summary.json` 和逐题 `scores.jsonl`。库接口为 `evalkit.score.score_files(task, references, responses)`。默认对全部冻结 ID 计分，没有预测的 ID 按空答案计入；`--only-responded` 只对有预测记录的 ID 计分，结果标为子集。

## 扩展

| 模块 | 职责 |
| --- | --- |
| `datasets/base.py` | 小基类 `EvalDataset`：`name`、`protocol`、`load`、`metadata`、`score_items`，以及按 `eval_id` 对齐的 `score` |
| `datasets/<套件>.py` | 一个上游数据集或基准套件一个模块，持有参考答案、题目、解析和指标；套件内各任务按任务 ID 注册 |
| `datasets/__init__.py` | 注册表 `DATASETS` |
| `contract.py`、`score.py`、`cli.py` | 预测文件读取、评分调度、结果写出和 `scip-eval score` |
| `generation.py` | 生成循环：并发、OpenAI 兼容 `/completions` 请求、运行绑定的追加与续跑 |
| `glm_prompt_embeds.py` | GLM 加 projector 载荷的 vLLM `prompt_embeds` 适配（支持多对象、`atom_numbering`/`payload_labels` 及可选 `discrete`/`side`/`counts` 透传），运行时需要 torch、transformers、safetensors |

**新增数据集或任务**：在套件模块中实现一个 `EvalDataset` 子类，在 `datasets/__init__.py` 登记，并在 `tests/` 加固定样例。`tests/test_dataset_contract.py` 用一个非 SciTS 的回归数据集演示，调度和 CLI 不需要改动。

**新增模型**：同一调用方式的模型只需在调用脚本里换权重、配置和服务名。其他调用方式新增一个适配模块，组装请求并给出模型身份，与 `generation.completion` 或自己的传输函数组合成 `generate(eval_id)`，交给 `generation.run`。

## 预测输入

- JSONL 每行一次尝试，含 `eval_id`、`content`，可选 `status`（`ok`、`truncated`、`api_error`）；其他字段不参与评分。同一 `eval_id` 以最后一行为准。
- `generation.run` 给每行写入 `run_id`，并在同目录写 `<文件名>.run.json` 保存运行身份（任务、有序输入、模型、服务地址与模型名、解码参数）。同一身份可续跑并跳过已写 ID，不同身份写同一文件会被拒绝。同一路径同时只允许一个生成进程，靠 `<文件名>.lock` 保证；异常退出后需手工删除残留锁。
- 没有 `run_id` 的旧文件照常评分，但不能续写，补跑写到新文件。

## SciTS NEU06 协议 `scits-neu06-v1`

| 项目 | 定义 |
| --- | --- |
| 测试集 | SciTS `meta_data.jsonl` 中 `task_id` 含 `NEU06` 的 1,024 行，`eval_id = "NEU06:" + id`；载入时核对行数和 `[eval_id, 标签]` 的 SHA-256 `1469911c…7cc` |
| 类别 | Wake、N1、N2、N3、REM，支持数 324、101、365、94、140 |
| 保留集受试者 | `neu06_holdout_subjects(meta)` 核对冻结测试集后返回输入文件名前缀对应的 8 名 Sleep-EDF 受试者，供数据准备排除 |
| 答案解析 | 取最后一个 `</think>` 之后的正文，若有 `<answer>…</answer>` 取最后一个，去掉外层代码块；某行等于类别名即预测该类 |
| 有效性 | 至少一行且每行都是类别名才算有效。有效性单独报告，不清空预测：`N2` 加一行 `unsure` 为无效但仍预测 N2 |
| 缺失与状态 | 缺失 ID 按空答案计分；状态只报告，不影响解析 |
| Macro-F1 | 计分行中出现的参考类别的 F1 均值，TP/FP/FN 按标签集合成员计数 |
| Accuracy | 预测标签集合等于参考集合 |

解析与计分沿用 Sage-SciPerception v0.1.0 发布成绩所用的规则。
