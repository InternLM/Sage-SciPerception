---
title: 评测
description: 用 EvalKit 在 CPU 上为已保存的预测评分。
weight: 30
icon: fa-solid fa-ruler
---

[EvalKit](https://github.com/InternLM/Sage-SciPerception/tree/main/evalkit) 维护版本化评测协议、评分和预测生成循环。评分在 CPU 上运行，不需要 torch、transformers 或网络，只需 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。

EvalKit 已注册全部 29 个已发布任务的评测协议（并支持通过 `scip scorecard` 生成与校验社区评测榜单记录），下文以 [SciTS NEU06](/docs/tasks/eeg-neu06/) 作为端到端示例。

## 已注册数据集 {#datasets}

| 数据集 ID | 任务 | 协议 | 可选运行时依赖 |
|---|---|---|---|
| `scits-neu06` | [SciTS NEU06](/docs/tasks/eeg-neu06/) | `scits-neu06-v1` | 无（仅标准库） |
| `scits-phu01` | [SciTS PHU01](/docs/tasks/ecg-phu01/) | `scits-classification-text-3dp-ecg100hz-v1` | 无（仅标准库） |
| `llm4mat-jarvis` | [JARVIS-DFT](/docs/tasks/cif-jarvis/) | `llm4mat-jarvis-formation-energy-cif-v1` | 无（仅标准库） |
| `qm9s-allspectra` | [QM9S](/docs/tasks/spectra-qm9s/) | `diffspectra-compute-metrics-v1` | `rdkit`、`myopic-mces`、`pulp`（分子结构评分） |
| `atom3d-psr` | [ATOM3D PSR](/docs/tasks/protein-struct-psr/) | `atom3d-psr-year-backbone-text-gdt-ts-v2` | `scipy`（仅原始 LMDB 输入提取需要 `lmdb`） |
| `gue-splice` | [GUE splice](/docs/tasks/dna-splice/) | `gue-splice-reconstructed-mcc-v1` | 无（仅标准库） |
| `beacon-ncrna` | [BEACON ncRNA](/docs/tasks/rna-ncrna/) | `beacon-rna-bioinstructions-v1` | 无（仅标准库） |
| `mpbind-ba1` | [MPBind](/docs/tasks/protein-seq-mpbind/) | `mpbind-ppi-reconstructed-ba1-sequence-sites-v1` | 无（仅标准库） |
| `simxrd-ol` | [SimXRD OL](/docs/tasks/xrd-simxrd/) | `simxrd-ol-crystal7-text-maxbin0.1deg-v1` | 无（仅标准库） |
| `hpancreas` | [hPancreas](/docs/tasks/sc-rna-hpancreas/) | `scgpt-hpancreas-v1` | `h5py`（`pip install "scipkit[bio]"`） |
| `micro-bbbc021` | [BBBC021](/docs/tasks/micro-bbbc021/) | `bbbc021-moa-v1` | 无（仅标准库） |
| `astro-desi` | [DESI EDR SV3](/docs/tasks/astro-desi/) | `astroclip-desi-v1` | 无（仅标准库） |
| `mol3d-qm9` | [QM9 3D](/docs/tasks/mol3d-qm9/) | `qm9-3d-gap-v1` | 无（仅标准库） |
| `nmr-elucidation` | [Alberts 1H/13C NMR](/docs/tasks/nmr-elucidation/) | `alberts-nmr-v1` | `rdkit`、`myopic-mces`、`pulp`（分子结构评分） |
| `weather-era5` | [WeatherBench2 ERA5](/docs/tasks/weather-era5/) | `weatherbench2-synoptic-v1` | 无（仅标准库） |
| `msms-massspecgym` | [MassSpecGym MS/MS](/docs/tasks/msms-massspecgym/) | `massspecgym-v1` | 无（仅标准库） |
| `sensor-pamap2` | [PAMAP2 100 Hz IMU](/docs/tasks/sensor-pamap2/) | `pamap2-har-subject-disjoint-v1` | 无（仅标准库） |
| `med3d-ct` | [OrganMNIST3D 64³ CT](/docs/tasks/med3d-ct/) | `medmnist3d-organ-v1` | 无（仅标准库） |
| `em-uhcsdb` | [UHCSDB SEM](/docs/tasks/em-uhcsdb/) | `uhcsdb-microconstituent-v1` | 无（仅标准库） |
| `hep-jetclass` | [CERN JetClass-II](/docs/tasks/hep-jetclass/) | `jetclass2-10class-v1` | 无（仅标准库） |
| `wsi-pathology` | [PatchCamelyon WSI](/docs/tasks/wsi-pathology/) | `pcam-camelyon16-v1` | 无（仅标准库） |
| `audio-beans` | [BEANS ENAbirds](/docs/tasks/audio-beans/) | `beans-enabirds-v1` | 无（仅标准库） |
| `eo-eurosat` | [EuroSAT 13 波段](/docs/tasks/eo-eurosat/) | `eurosat-ms-spatial-v1` | 无（仅标准库） |
| `cat-oc20` | [OC20 IS2RE OOD](/docs/tasks/cat-oc20/) | `oc20-is2re-ood-v1` | 无（仅标准库） |
| `mol-multispectra` | [多谱分子跨仪器](/docs/tasks/mol-multispectra-noside/) | `mol-multispectra-v1` | `rdkit`（分子结构与物理 Verifier 评分） |
| `video-livecell` | [LIVECell 显微延时视频](/docs/tasks/video-livecell/) | `livecell-timelapse-v1` | 无（仅标准库） |
| `pde-well` | [The Well 2D PDE](/docs/tasks/pde-well/) | `the-well-trl2d-tcool-v1` | 无（仅标准库） |
| `neuro-fmri` | [ABIDE-I CC400 fMRI](/docs/tasks/neuro-fmri/) | `abide-pcp-cc400-v1` | 无（仅标准库） |
| `epi-encode` | [ENCODE GRCh38 K562](/docs/tasks/epi-encode/) | `encode-k562-chromatin-v1` | 无（仅标准库） |

## 为已保存的预测评分 {#score}

安装 `scipkit`（`pip install scipkit`）后直接运行 `scip eval`（本地源码检出也可用 `uv run --project evalkit scip-eval`）：

```bash
SCITS=/path/to/SciTS      # OpenTSLab/SciTS at revision 6ce690e904898cc8fd9014ea2e5bebdfa749c1d2
RUN=/path/to/neu06-run    # holds responses.jsonl

hf download OpenTSLab/SciTS meta_data.jsonl --repo-type dataset \
  --revision 6ce690e904898cc8fd9014ea2e5bebdfa749c1d2 --local-dir "$SCITS"
scip eval score --task scits-neu06 \
  --references "$SCITS/meta_data.jsonl" --responses "$RUN/responses.jsonl" --out-dir "$RUN/score"
```

`--dataset` 可作为 `--task` 的别名使用，`--workers` 用于设置并行指标（如 `qm9s-allspectra`）的工作进程数。命令打印汇总，并在 `--out-dir` 写入 `summary.json` 和逐题 `scores.jsonl`。库接口为 `evalkit.score.score_files(task, references, responses, *, only_responded=False, workers=1)`。

默认对全部冻结 ID 计分，没有预测的 ID 按空答案计入；`--only-responded` 只对有预测记录的 ID 计分，结果标为子集。

## 预测文件格式 {#format}

- JSONL 每行一次尝试，含 `eval_id`、`content`，可选 `status`（`ok`、`truncated`、`api_error`）；其他字段不参与评分。同一 `eval_id` 以最后一行为准。
- `generation.run` 给每行写入 `run_id`，并在同目录写 `<文件名>.run.json` 保存运行身份（任务、有序输入、模型、服务地址与模型名、解码参数）。同一身份可续跑并跳过已写 ID，不同身份写同一文件会被拒绝。
- 同一路径同时只允许一个生成进程，靠 `<文件名>.lock` 保证；异常退出后需手工删除残留锁。
- 没有 `run_id` 的旧文件照常评分，但不能续写，补跑写到新文件。

## `scits-neu06-v1` 协议 {#protocol}

| 项目 | 定义 |
|---|---|
| 测试集 | SciTS `meta_data.jsonl` 中 `task_id` 含 `NEU06` 的 1,024 行，`eval_id = "NEU06:" + id`；载入时核对行数和 `[eval_id, 标签]` 的 SHA-256 |
| 类别 | Wake、N1、N2、N3、REM，支持数 324、101、365、94、140 |
| 答案解析 | 取最后一个 `</think>` 之后的正文，若有 `<answer>…</answer>` 取最后一个，去掉外层代码块；某行等于类别名即预测该类 |
| 有效性 | 至少一行且每行都是类别名才算有效。有效性单独报告，不清空预测：`N2` 加一行 `unsure` 为无效但仍预测 N2 |
| 缺失与状态 | 缺失 ID 按空答案计分；状态只报告，不影响解析 |
| Macro-F1 | 计分行中出现的参考类别的 F1 均值，TP/FP/FN 按标签集合成员计数 |
| Accuracy | 预测标签集合等于参考集合 |

解析与计分沿用 Sage-SciPerception v0.1.0 发布成绩所用的规则。

## 从原始脑电复现 {#reproduce}

[NEU06 示例](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/README.md)覆盖完整路径：REVE-base 特征提取、对 vLLM 服务生成答案，以及评分。该示例逐项列出输入的来源、版本与许可证，并给出发布运行与复跑两组结果：

| 运行 | Macro-F1（%） | 准确率（%） |
|---|---:|---:|
| 发布版（v0.1.0） | 72.01 | 76.46 |
| 复跑 | 71.82 | 76.46 |

两次运行都覆盖全部 1,024 题。它们是两次独立运行，发布运行的逐题预测未保留。

## 新增数据集或模型 {#extend}

| 模块 | 职责 |
|---|---|
| `datasets/base.py` | 小基类 `EvalDataset`：`name`、`protocol`、`load`、`metadata`、`score_items`、按 `eval_id` 对齐的 `score`，以及共享的 `answer_span` |
| `datasets/<套件>.py` | 一个上游数据集或基准套件一个模块（或包，如 `datasets/qm9s/`），持有参考答案、题目、解析和指标；套件内各任务按任务 ID 注册 |
| `datasets/__init__.py` | 注册表 `DATASETS` |
| `contract.py`、`score.py`、`cli.py` | 预测文件读取、评分调度、结果写出和 `scip-eval score` |
| `generation.py` | 生成循环：并发、记录 `http_status` 的 OpenAI 兼容 `/completions` 请求、运行绑定的追加与续跑 |
| `glm_prompt_embeds.py` | GLM 与通用底座的 vLLM `prompt_embeds` 适配器（`GlmProjectorPrompt` 与可复用的变长 `ProjectorSession` / `GlmProjectorSession`），覆盖全部 {{% stat "cached_checkpoints" %}} 个缓存特征投影模块任务（支持多对象、`atom_numbering`/`payload_labels` 及可选的 `discrete`/`side`/`counts` 透传），运行时需要 torch、transformers、safetensors |
| `transfer.py` | 多模态联合训练的迁移与干扰诊断工具 |

**新增数据集或任务**：在套件模块中实现一个 `EvalDataset` 子类，在 `datasets/__init__.py` 登记，并在 `tests/` 加固定样例。调度和 CLI 不需要改动。

**新增模型**：同一调用方式的模型只需在调用脚本里换权重、配置和服务名。其他调用方式新增一个适配模块，组装请求并给出模型身份，与 `generation.completion` 或自己的传输函数组合成 `generate(eval_id)`，交给 `generation.run`。
