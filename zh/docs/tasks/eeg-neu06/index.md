# eeg/neu06（SciTS NEU06）

> glm-5.3-flash/eeg/neu06 checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/eeg/neu06` 的技术接口与评测参数；模态背景与常见数据请查看[脑电图模态](/modalities/medicine/eeg/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/eeg/neu06` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 投影结构 | `atom`（`feature_dim=512`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=512`、`output_dim=4096`） |
| 输入通道 | `[34, 512]` REVE-Base 片段状态（带电极与时间位置编码）；`atom_numbering=false` |
| EvalKit 数据集 | [`scits-neu06`](/docs/guides/evaluation/#datasets)（`scits-neu06-v1`） |
| 发布得分 | 宏平均 F1 **72.01%**（step 4688） |
| 权重与配置 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/eeg/neu06/config.json) |

端到端脚本与训练配方分别见 [NEU06 示例](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/neu06/README.md)与 [TrainKit 指南](/docs/guides/training/)。
