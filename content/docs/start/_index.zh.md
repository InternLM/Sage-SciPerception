---
title: 快速开始
description: 下载任务专用 projector，并在 CPU 上检查加载。
weight: 10
icon: fa-solid fa-rocket
---

这一步无需下载语言模型或准备 GPU。

1. 按任务 ID 下载 projector。
1. 在 CPU 上加载。
1. 将输出与预期输出对照。
{.steps}

## 下载 projector {#download}

```bash
git clone https://github.com/InternLM/Sage-SciPerception.git
cd Sage-SciPerception
python -m pip install -r requirements.txt
python load_projector.py glm-5.3-flash/cif/jarvis --local-dir ./checkpoints
```

所选 checkpoint、任务配置与仓库索引会保存到 `checkpoints/`。

> [!TIP] 更换任务或语言模型版本
> 使用 [HF 组件索引](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/README.md)中的对应 ID。[下载工具](https://github.com/InternLM/Sage-SciPerception/blob/main/load_projector.py)也提供 `download_projector(...)`，可在 Python 中调用。

## 在 CPU 上检查加载 {#verify}

在仓库目录运行以下代码：

```python
from load_projector import load_projector

projector, config = load_projector(
    "checkpoints/projectors/glm-5.3-flash/cif/jarvis", device="cpu"
)
print(config["task"])
print(sum(p.numel() for p in projector.parameters()))
print(config["output_dim"])
```

预期输出：

```text
cif/jarvis
4314304
4096
```

## 下一步 {#next}

- [任务](/docs/tasks/) — 已发布 projector 的指标、得分与 checkpoint 文件。
- [通过 vLLM 推理](https://github.com/InternLM/Sage-SciPerception/blob/main/README_zh.md#通过-vllm-推理) — 将投影后的科学向量发送给语言模型服务。
{.cards}

> [!NOTE]
> 科学特征提取与任务适配科学模型是独立依赖，部分配套科学权重尚未在此发布；准备预测时需匹配各任务的 `scientific_inputs`。
