# 快速开始

> 下载任务专用 projector，并在 CPU 上检查加载。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

这一步无需下载语言模型或准备 GPU。

1. 按任务 ID 下载 projector。
1. 在 CPU 上加载。
1. 将输出与预期输出对照。
{.steps}

## 下载 projector {#download}

```bash
pip install "scipkit[infer]"   # 若仅做 CPU 评分与下载：pip install scipkit
scip doctor
scip download glm-5.3-flash/cif/jarvis --local-dir ./checkpoints
```

所选 checkpoint、任务配置与仓库索引会保存到 `checkpoints/`。若从源码仓库本地安装，请在仓库根目录执行 `pip install -e ".[infer]"`。

> [!TIP] 更换任务或语言模型版本
> 可通过 `scip list` 查看已注册任务，或在 [HF 组件索引](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/README.md)查阅全部检查点 ID。Python 中也可直接调用 `load_projector.download_projector(...)`。

## 在 CPU 上检查加载 {#verify}

在包含 `./checkpoints` 的目录运行以下代码：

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
- [通过 vLLM 推理](/docs/guides/inference/) — 将投影后的科学向量发送给语言模型服务。
{.cards}

> [!NOTE]
> 科学特征提取与任务适配科学模型是独立依赖，部分配套科学权重尚未在此发布；准备预测时需匹配各任务的 `scientific_inputs`。
