---
title: 在 CPU 上下载并校验投影模块
description: 固定 CIF 检查点版本，检查配置，并用合成数据运行前向计算。
book_kind: chapter
book_number: 2
weight: 20
outputs: [HTML, print, markdown]
linkTitle: CPU 下载与校验
icon: fa-solid fa-terminal
---


使用公开的 JARVIS 形成能检查点，验证下载、权重加载与张量接口。以下命令需要 Python，无需下载语言模型，也无需使用 GPU。

## 从固定快照下载 {#download}

```bash
git clone https://github.com/InternLM/Sage-SciPerception.git
cd Sage-SciPerception
python -m pip install -r requirements.txt
python load_projector.py glm-5.3-flash/cif/jarvis \
  --revision 7c228fc03394027fed19bda1ff26388394b0031a \
  --local-dir ./checkpoints
```

`load_projector.py` 先在 Hugging Face 仓库索引中查找组件 ID，再从同一快照下载组件配置和权重。指定 `--local-dir` 后，命令还会将索引复制到 `./checkpoints`，并输出本地组件目录。[查看固定快照](https://huggingface.co/internlm/Sage-SciPerception/tree/7c228fc03394027fed19bda1ff26388394b0031a)。

## 加载并运行投影模块 {#forward}

在仓库根目录保存或运行以下 Python 代码。`load_projector` 将组件配置中的结构和输出宽度传给 `modeling_projector.build`，随后严格加载权重，返回处于评估模式的冻结模块。

{{< eg num="2-1" id="eg-cpu-forward" caption="在 CPU 上投影两行合成数据。" >}}
```python
import torch

from load_projector import load_projector

projector, config = load_projector(
    "checkpoints/projectors/glm-5.3-flash/cif/jarvis", device="cpu"
)
with torch.inference_mode():
    features = torch.zeros(2, config["projector"]["feature_dim"])
    payload = projector(features, torch.arange(features.shape[0]))

assert config["task"] == "cif/jarvis"
assert payload.shape == (2, 4096)
assert torch.isfinite(payload).all()
print(config["task"], tuple(payload.shape))
```
{{< /eg >}}

预期输出为 `cif/jarvis (2, 4096)`。这两行全零数据仅用于检查投影模块。预测形成能时，请按原子顺序准备每个原子 64 维的真实 CHGNet 状态，再继续阅读 [vLLM 部署章节](/book/03-vllm-serving/)。
