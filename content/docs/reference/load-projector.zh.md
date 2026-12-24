---
title: load_projector 接口
linkTitle: load_projector
description: 仓库根目录 load_projector.py 与 modeling_projector.py 提供的命令行和 Python 接口。
weight: 20
icon: fa-solid fa-code
---

[`load_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/load_projector.py) 与 [`modeling_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/modeling_projector.py) 位于仓库根目录，提供命令行下载工具和 Python 加载接口。

## 命令行下载 {#cli}

安装 `scipkit`（`pip install scipkit`）后可直接使用统一命令 `scip download`，也可在源码根目录直接运行 `load_projector.py`：

```bash
scip download <projector_id> [--repo-id REPO_ID] [--revision REVISION] [--local-dir PATH]
# 或在源码根目录直接运行：
python load_projector.py <projector_id> [--repo-id REPO_ID] [--revision REVISION] [--local-dir PATH]
```

| 参数 / 选项 | 默认值 | 说明 |
|---|---|---|
| `projector_id` | —（必填） | Hugging Face 根 `config.json` 中以 `backbone/modality/task` 形式列出的组件 ID（例如 `glm-5.3-flash/cif/jarvis`）。 |
| `--repo-id` | `internlm/Sage-SciPerception` | Hugging Face 仓库 ID。 |
| `--revision` | `main` | 用于解析索引的分支、tag 或 commit revision。 |
| `--local-dir` | `None` | 可选本地目标目录；设置后会将根 `config.json` 与组件文件写入该目录。 |

命令会在标准输出打印下载后的本地组件目录路径。

## Python 函数（`load_projector.py`） {#python}

### `download_projector`

```python
download_projector(
    projector_id,
    repo_id="internlm/Sage-SciPerception",
    revision="main",
    local_dir=None,
    cache_dir=None,
) -> Path
```

先按 `revision` 获取根 `config.json`，读取 `index["projectors"][projector_id]`，再将后续组件 `config.json` 与 `weights` 下载固定到同一解析快照（`index_path.parent.name`）。若传入 `local_dir`，根 `config.json` 也会一并保存到 `local_dir`。返回组件目录的 `Path` 对象。

### `load_projector`

```python
load_projector(directory, device="cpu") -> tuple[nn.Module, dict]
```

从 `directory` 读取 `config.json`，调用 `modeling_projector.build(config["projector"], config["output_dim"])` 构建模型，通过 `safetensors.torch.load_file(..., device="cpu")` 以 `strict=True` 加载 `config["weights"]`，再将模型迁移至 `device` 并设为 `.requires_grad_(False).eval()`，返回 `(model, config)`。

```python
from load_projector import download_projector, load_projector

component_dir = download_projector("glm-5.3-flash/cif/jarvis", local_dir="./checkpoints")
projector, config = load_projector(component_dir, device="cpu")
```

## 模型辅助函数（`modeling_projector.py`） {#modeling}

| 函数 | 说明 |
|---|---|
| `build(spec, output_dim, *, train_core=False, train_side_only=False) -> nn.Module` | 根据 `config["projector"]` 构建 `AtomProjector`、`AtomSetProjector` 或 `LeadProjector`，并按配置挂载可选子模块（`task_head`、`readout`、`side`、`graph`、`context`）。 |
| `load_initial(model, state)` | 用核心权重初始化 `AtomProjector`，并校验可选前缀（`graph.`、`task_head.`、`side.`、`context.`、`readout.`）要么全部存在、要么全部缺失，防止部分加载。 |
