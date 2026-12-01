---
title: 使用 EvalKit 完成端到端评测
description: 生成 SciTS NEU06 预测，恢复中断的运行，并在 CPU 上为已保存的答案评分。
book_kind: chapter
book_number: 4
weight: 40
outputs: [HTML, print, markdown]
linkTitle: EvalKit 端到端评测
icon: fa-solid fa-chart-line
---


SciTS NEU06 的评测流程从原始脑电开始，先提取 REVE-base 特征，再经已发布的脑电投影模块生成 GLM 输出。EvalKit 将保存的答案与固定参考集关联，并在 CPU 上评分。生成和评分共用 `eval_id`，该数据集使用 `NEU06:` 前缀。

## 生成预测文件 {#generate}

按照 [NEU06 示例](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/README.md)安装客户端依赖，下载固定版本的 SciTS、REVE、位置表、GLM 和投影模块，并使用示例中的参数启动 vLLM。然后在仓库根目录运行下列命令，将路径指向下载的文件。特征提取在 CPU 上运行。首次试跑可加 `--limit 16`，并使用单独的 `--out` 路径。

```bash
SCITS=./SciTS
RUN=./neu06-run
REVE=/path/to/reve-base
POSITIONS=/path/to/reve-positions/positions.json
GLM=/path/to/matching-base-model
PROJECTOR=./checkpoints/projectors/glm-5.3-flash/eeg/neu06

python examples/neu06/reve_features.py --scits "$SCITS" --reve "$REVE" \
  --positions "$POSITIONS" --out "$RUN/features"
python examples/neu06/generate_neu06.py --features "$RUN/features" \
  --projector "$PROJECTOR" --projector-code modeling_projector.py \
  --base-model "$GLM" --api-base http://127.0.0.1:8000/v1 \
  --model sage-sciperception --out "$RUN/responses.jsonl"
```

生成脚本在每条预测记录中保存 `run_id`，并将运行标识写入 `responses.jsonl.run.json`。用同一命令和输出文件恢复时，脚本会跳过已写入的 ID。若运行标识变化，例如输入顺序或解码参数有变，需使用新的输出路径。同一文件只允许一个进程写入。

## 在 CPU 上为已保存答案评分 {#score}

使用 Python 3.12 或更高版本及 uv。在公开仓库根目录下载固定版本的参考元数据，再将它和预测日志传给 `scip-eval`。

```bash
SCITS=./SciTS
RUN=./neu06-run

uvx --from huggingface-hub hf download OpenTSLab/SciTS meta_data.jsonl \
  --repo-type dataset --revision 6ce690e904898cc8fd9014ea2e5bebdfa749c1d2 \
  --local-dir "$SCITS"

uv run --project evalkit scip-eval score --task scits-neu06 \
  --references "$SCITS/meta_data.jsonl" --responses "$RUN/responses.jsonl" \
  --out-dir "$RUN/score"
```

NEU06 加载器会检查固定参考集的条数和参考键值对的 SHA-256。评分统计清醒（Wake）、N1、N2、N3 和 REM 的宏平均 F1 与准确率。输出目录包含汇总结果 `summary.json` 和逐条结果 `scores.jsonl`。默认对完整参考集评分，并将缺少预测的样本视为空答案。试跑时可用 `--only-responded` 只评估已有预测记录的 ID，输出会标记为子集结果。

## 选择其他数据集 {#datasets}

`--dataset` 是 `--task` 的别名。`--workers` 指定支持并行的指标所用的进程数，QM9S 的评分就是一例。若任务有额外依赖，请将相应软件包装到评分环境中。


| 数据集 ID | 评测任务 | 额外 CPU 依赖 |
| --- | --- | --- |
| `scits-neu06` | 睡眠分期 | — |
| `scits-phu01` | 心电分类 | — |
| `llm4mat-jarvis` | 晶体形成能预测 | — |
| `qm9s-allspectra` | 三谱联合分子结构识别 | `rdkit`, `myopic-mces`, `pulp` |
| `atom3d-psr` | 蛋白质结构排序 | `scipy` |
| `gue-splice` | 剪接位点分类 | — |
| `beacon-ncrna` | RNA 家族分类 | — |
| `mpbind-ba1` | 蛋白质界面位点预测 | — |
| `simxrd-ol` | 晶系分类 | — |


各数据集的参考文件格式与协议版本见[评测指南](/docs/guides/evaluation/)。
