# mol3d/mol3d-qm9（QM9 3D 分子 HOMO-LUMO 能隙预测）

> glm-5.3-flash/mol3d/mol3d-qm9 checkpoint 接口规格与评测参数。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

本页列出 `glm-5.3-flash/mol3d/mol3d-qm9` 的技术接口与评测参数；模态背景与数据说明请查看[3D 分子模态](/modalities/chemistry/molecule/)。

| 参数 | 值 |
|---|---|
| 任务 ID | `glm-5.3-flash/mol3d/mol3d-qm9` |
| 底座修订 | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`（`frozen-fp8-single-node-ep8`） |
| 投影结构 | `atom`（`feature_dim=512`、`hidden_dim=1024`、`index_dim=32`、`max_atoms=29`、`side_dim=32`、`side_hidden_dim=128`、`output_dim=4096`） |
| 输入通道 | 至多 29 个逐原子 512 维冻结 Uni-Mol（`dptech/Uni-Mol-Models`，`mol_pre_all_h_220816.pt`）表征（`[<=29, 512]`，`float16`）+ 5-fold 校准 32 维能隙 `side` 向量（`[32]`，`float32`，含 `[1.0, 14.0]` eV 区间 30 个 RBF 基与均值/不确定度）；`atom_numbering=false` |
| EvalKit 数据集 | [`mol3d-qm9`](/docs/guides/evaluation/#datasets)（`qm9-3d-gap-v1`，10,000 个零重叠冻结 QM9 测试构象，纯标准库 CPU 计分） |
| 发布成绩 | MAD/MAE **8.58** · MAE **0.1245 eV** · RMSE **0.1792 eV** · R² **0.9803**（第 1,998 步；较 SMILES 文本基线 `0.92` 提升 9.35×，超越独立 5-fold 读出头 `6.27` 达 +36.8%） |
| 权重与读出头 | [Projector（`internlm/Sage-SciPerception`）](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9/config.json) · [5-fold Uni-Mol 读出头](https://huggingface.co/internlm/Sage-SciPerception/tree/main/encoders/mol3d/mol3d-qm9) |
| 训练样例 | [`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/mol3d/mol3d-qm9)（`samples/mol3d/mol3d-qm9`，config `mol3d-qm9`） |

## CPU 自检与评测

[`examples/mol3d_qm9/infer_mol3d_qm9.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/mol3d_qm9/infer_mol3d_qm9.py) 以纯 PyTorch 完整实现 15 层 `UniMolEncoder` 与 5-fold `ReadoutMLP`（零 `unicore` / `unimol_tools` 依赖）：

```bash
pip install "scipkit[infer]"
scip download glm-5.3-flash/mol3d/mol3d-qm9 --local-dir ./checkpoints
hf download internlm/Sage-SciPerception --include "encoders/mol3d/mol3d-qm9/*" --local-dir ./checkpoints
hf download internlm/Sage-SciPerception-Training --repo-type dataset \
  --include "samples/mol3d/mol3d-qm9/*" --local-dir ./training-samples

python examples/mol3d_qm9/infer_mol3d_qm9.py \
  --sample-features ./training-samples/samples/mol3d/mol3d-qm9/features \
  --row 0 \
  --projector-dir ./checkpoints/projectors/glm-5.3-flash/mol3d/mol3d-qm9 \
  --dry-run-embeds

scip eval score --task mol3d-qm9 \
  --references /path/to/test_references.jsonl \
  --responses /path/to/responses.jsonl --out-dir /path/to/score
```
