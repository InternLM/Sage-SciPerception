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

使用 Python 3.12 或更高版本并安装 `scipkit`（`pip install scipkit`）。下载固定版本的参考元数据后，传给 `scip eval`（本地源码检出也可用 `uv run --project evalkit scip-eval`）。

```bash
SCITS=./SciTS
RUN=./neu06-run

hf download OpenTSLab/SciTS meta_data.jsonl \
  --repo-type dataset --revision 6ce690e904898cc8fd9014ea2e5bebdfa749c1d2 \
  --local-dir "$SCITS"

scip eval score --task scits-neu06 \
  --references "$SCITS/meta_data.jsonl" --responses "$RUN/responses.jsonl" \
  --out-dir "$RUN/score"
```

NEU06 加载器会检查固定参考集的条数和参考键值对的 SHA-256。评分统计清醒（Wake）、N1、N2、N3 和 REM 的宏平均 F1 与准确率。输出目录包含汇总结果 `summary.json` 和逐条结果 `scores.jsonl`。默认对完整参考集评分，并将缺少预测的样本视为空答案。试跑时可用 `--only-responded` 只评估已有预测记录的 ID，输出会标记为子集结果。

## 选择其他数据集 {#datasets}

运行 `scip eval list`（或 `scip-eval list`）可查看全部 29 个已注册数据集。`--dataset` 是 `--task` 的别名，`--workers` 指定支持并行指标（如 QM9S、NMR）的进程数，`--format markdown`（配合 `scip scorecard`）可生成社区评测榜单条目。若任务有额外依赖，请安装到评分环境中：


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
| `hpancreas` | 单细胞类型注释 | `h5py`（`scipkit[bio]`） |
| `micro-bbbc021` | 荧光显微作用机制（MoA）分类 | — |
| `astro-desi` | 天文光学光谱红移估计 | — |
| `mol3d-qm9` | 3D 分子 HOMO-LUMO 能隙预测 | — |
| `nmr-elucidation` | 1H + 13C NMR 分子结构解析 | `rdkit`, `myopic-mces`, `pulp` |
| `weather-era5` | 三维大气天气型态预报 | — |
| `msms-massspecgym` | 串联质谱（MS/MS）分子检索 | — |
| `sensor-pamap2` | 可穿戴 IMU 活动识别 | — |
| `med3d-ct` | 3D 体积 CT 器官分类 | — |
| `em-uhcsdb` | 钢材电镜（SEM）显微组织分类 | — |
| `hep-jetclass` | 高能物理 10 类粒子喷注标记 | — |
| `wsi-pathology` | 全切片组织病理转移检测 | — |
| `audio-beans` | 生物声学谱图物种识别 | — |
| `eo-eurosat` | 多光谱卫星遥感地物分类 | — |
| `cat-oc20` | 3D 催化表面吸附能预测 | — |
| `mol-multispectra` | 多谱分子从头解析与 RLVR 物理验证 | `rdkit` |
| `video-livecell` | 活细胞延时显微视频分类 | — |
| `pde-well` | 2D 湍流流体 PDE 冷却时间态分类 | — |
| `epi-encode` | 表观基因组染色质状态分类 | — |
| `neuro-fmri` | 静息态 fMRI 脑连接组分类 | — |


各数据集的参考文件格式与协议版本见[评测指南](/docs/guides/evaluation/)。
