# ecg/phu01（SciTS PHU01）

> glm-5.3-flash/ecg/phu01 checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/ecg/phu01` 的技术接口与评测参数；模态背景、常见数据与演示请查看[心电图模态](/modalities/medicine/ecg/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/ecg/phu01` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| 投影结构 | `atom`（`feature_dim=768`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=512`、`output_dim=4096`） |
| 输入通道 | `[360, 768]` ST-MEM 导联片段状态；`atom_numbering=false` |
| EvalKit 数据集 | [`scits-phu01`](/docs/guides/evaluation/#datasets)（`scits-classification-text-3dp-ecg100hz-v1`） |
| 发布得分 | 宏平均 F1 **71.53%**（step 1068） |
| 权重与配置 | [Hugging Face 文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/ecg/phu01/config.json) |
