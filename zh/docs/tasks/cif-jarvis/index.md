# cif/jarvis（JARVIS-DFT）

> glm-5.3-flash/cif/jarvis checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/cif/jarvis` 的技术接口与评测参数；模态背景、常见数据与演示请查看[晶体模态](/modalities/materials/cif/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/cif/jarvis` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 投影结构 | `atom`（`feature_dim=64`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=512`、`output_dim=4096`，4,314,304 参数） |
| 输入通道 | `[num_atoms, 64]`（CHGNet 0.3.0 原子状态）；`atom_numbering=false` |
| EvalKit 数据集 | [`llm4mat-jarvis`](/docs/guides/evaluation/#datasets)（`llm4mat-jarvis-formation-energy-cif-v1`） |
| 发布得分 | MAD/MAE **15.03**（step 2822） |
| 权重与配置 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/cif/jarvis/config.json) |

`load_projector` 与 [`examples/vllm_cif.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_cif.py) 均以本 checkpoint 为默认加载目标。
