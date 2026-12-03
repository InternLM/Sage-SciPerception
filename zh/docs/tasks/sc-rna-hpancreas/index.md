# sc-rna/hpancreas（hPancreas 单细胞注释）

> glm-5.3-flash/sc-rna/hpancreas checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/sc-rna/hpancreas` 的技术接口与评测参数；模态背景与数据说明请查看[单细胞模态](/modalities/biology/singlecell/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/sc-rna/hpancreas` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`（`frozen-fp8-single-node-ep8`） |
| 投影结构 | `atom`（`feature_dim=512`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=33`、`side_dim=10`、`side_hidden_dim=128`、`output_dim=4096`） |
| 输入通道 | 至多 33 个标准化 512 维 scGPT 状态（`[<=33, 512]`，`float16`）+ 每细胞温度校准 10 类 `side` 概率向量（`[10]`，`float32`，`temperature=0.89746`）；`atom_numbering=false` |
| EvalKit 数据集 | [`hpancreas`](/docs/guides/evaluation/#datasets)（`scgpt-hpancreas-v1`，需 `h5py`） |
| 发布成绩 | 11 类宏平均 F1 **79.73%** · 10 见类 **87.70%** · 准确率 **94.93%**（第 858 步，`SCIP_TRAIN_SIDE_ONLY=1`） |
| 权重与编码器 | [Projector（`yuhangzang/Sage-SciPerception`）](https://huggingface.co/yuhangzang/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) · [config.json](https://huggingface.co/yuhangzang/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/sc-rna/hpancreas/config.json) · [B0 scGPT 读出编码器](https://huggingface.co/yuhangzang/Sage-SciPerception/tree/main/encoders/sc-rna/hpancreas) |
| 训练样例 | [`yuhangzang/Sage-SciPerception-Training`](https://huggingface.co/datasets/yuhangzang/Sage-SciPerception-Training/tree/main/samples/sc-rna/hpancreas)（`samples/sc-rna/hpancreas`，config `hpancreas`） |

## 纯 PyTorch 特征提取与推理

[`examples/hpancreas/scgpt_features.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/hpancreas/scgpt_features.py) 无需安装 `scgpt` 包即可在 CPU 或 GPU 提取与官方完全一致的特征与校准概率：

```bash
pip install "scipkit[infer,bio]"
scip download glm-5.3-flash/sc-rna/hpancreas --repo-id yuhangzang/Sage-SciPerception --local-dir ./checkpoints
hf download yuhangzang/Sage-SciPerception --include "encoders/sc-rna/hpancreas/*" --local-dir ./checkpoints

python examples/hpancreas/scgpt_features.py \
  --h5ad /path/to/demo_test.h5ad \
  --encoder-dir ./checkpoints/encoders/sc-rna/hpancreas \
  --out ./run/features
```
