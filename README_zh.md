<h1 align="center">书生·元征</h1>
<p align="center"><strong>Sage Sci Perception · 让大模型感知科学数据</strong></p>
<p align="center">通过任务专用投影模块，将晶体、谱图、生物序列与生理信号接入语言模型。</p>

<p align="center">
  <a href="https://internlm.github.io/Sage-SciPerception/zh/">文档站</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="https://huggingface.co/internlm/Sage-SciPerception">🤗 模型权重</a> ·
  <a href="https://huggingface.co/datasets/internlm/Sage-SciPerception-Training">🤗 训练样例</a> ·
  <a href="#评测结果">评测结果</a> ·
  <a href="https://github.com/InternLM/Sage-SciPerception/issues/new">反馈</a> ·
  <a href="README.md">English</a>
</p>

<p align="center">
  <img src="assets/branding/sage-sciprojector-hero-zh.png" alt="书生在科学花园中探索分子、核酸、晶格与谱图表征。" width="640">
</p>

书生·元征（Sage Sci Perception）将科学编码器状态、谱图片段与科学读出映射到语言模型的输入嵌入，使其能够围绕分子结构识别、材料性质预测、生物序列分析与生理信号分类生成自然语言分析和结构化科学答案。

**完整指南与参考手册请访问[文档站](https://internlm.github.io/Sage-SciPerception/zh/)，模型权重与公开训练样例分别发布于 [Hugging Face 模型库](https://huggingface.co/internlm/Sage-SciPerception)与[数据集库](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training)。**

## 示例展示

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="assets/spectra-zh.gif" alt="三谱联合输入、流式解析与预测的分子结构。" width="100%"><br>
      <b>三谱联合 → 分子结构</b><br>
      <sub>红外、拉曼与紫外—可见光谱，配合流式解析和历史预测回放。</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/protein-zh.gif" alt="蛋白质序列位置与界面参考标注。" width="100%"><br>
      <b>蛋白质界面位点</b><br>
      <sub>序列位置与逐残基界面参考标注。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/crystal-zh.gif" alt="晶体几何结构及其形成能参考值。" width="100%"><br>
      <b>晶体结构与形成能</b><br>
      <sub>原子几何结构与材料性质参考值。</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/rna-iterations-zh.gif" alt="RNA 接入方案实验与评测反馈回放。" width="100%"><br>
      <b>RNA 接入方案迭代</b><br>
      <sub>根据实验反馈修订接入方案。</sub>
    </td>
  </tr>
</table>

## 快速开始

下载任务专用投影模块并在 CPU 上验证加载（无需下载语言模型或准备 GPU，详见[快速开始指南](https://internlm.github.io/Sage-SciPerception/zh/docs/start/)）：

```bash
git clone https://github.com/InternLM/Sage-SciPerception.git
cd Sage-SciPerception
python -m pip install -r requirements.txt
python load_projector.py glm-5.3-flash/cif/jarvis --local-dir ./checkpoints
```

```python
from load_projector import load_projector

projector, config = load_projector(
    "checkpoints/projectors/glm-5.3-flash/cif/jarvis", device="cpu"
)
print(config["task"], sum(p.numel() for p in projector.parameters()), config["output_dim"])
# cif/jarvis 4314304 4096
```

## 文档与指南

| 主题 | 文档站页面 | 仓库入口 |
|---|---|---|
| 快速开始 | [快速开始](https://internlm.github.io/Sage-SciPerception/zh/docs/start/) | [`load_projector.py`](load_projector.py)、[`modeling_projector.py`](modeling_projector.py) |
| 通过 vLLM 推理 | [推理指南](https://internlm.github.io/Sage-SciPerception/zh/docs/guides/inference/) | [`examples/README.md`](examples/README.md)、[`examples/vllm_projector.py`](examples/vllm_projector.py)、[`examples/vllm_cif.py`](examples/vllm_cif.py) |
| 训练投影模块 | [训练指南](https://internlm.github.io/Sage-SciPerception/zh/docs/guides/training/) | [`trainkit/README.md`](trainkit/README.md) · [训练样例](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training) |
| 评测 | [评测指南](https://internlm.github.io/Sage-SciPerception/zh/docs/guides/evaluation/) | [`evalkit/`](evalkit/)、[`examples/neu06/README.md`](examples/neu06/README.md) |
| 整体框架 | [整体框架](https://internlm.github.io/Sage-SciPerception/zh/docs/framework/) | checkpoint 结构与各模块运行边界 |
| 参考手册 | [参考手册](https://internlm.github.io/Sage-SciPerception/zh/docs/reference/) | `config.json`、`load_projector` 接口、`scip-eval` 命令行 |

## 评测结果

得分来自各任务选定 checkpoint 的生成答案。每个任务页列出对应的科学编码器、`scientific_inputs` 与训练步数。

| 榜单 / 任务 | 指标 ↑ | 得分 | 权重 | 评测 |
|---|---|---:|---|---|
| [JARVIS-DFT](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/cif-jarvis/)<br>形成能预测 | MAD/MAE | **15.03** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) | [`llm4mat-jarvis`](evalkit/README.md#registered-datasets) |
| [MPBind](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/protein-seq-mpbind/)<br>PPI 界面位点 | 逐蛋白 F1（%） | **61.12** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) | [`mpbind-ba1`](evalkit/README.md#registered-datasets) |
| [QM9S](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/spectra-qm9s/)<br>分子结构识别 | Acc@1（%） | **49.75** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) | [`qm9s-allspectra`](evalkit/README.md#registered-datasets) |
| [SciTS PHU01](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/ecg-phu01/)<br>心电分类 | 宏平均 F1（%） | **71.53** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) | [`scits-phu01`](evalkit/README.md#registered-datasets) |
| [GUE splice](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/dna-splice/)<br>剪接位点分类 | MCC（%） | **87.87** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) | [`gue-splice`](evalkit/README.md#registered-datasets) |
| [SciTS NEU06](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/eeg-neu06/)<br>睡眠分期 | 宏平均 F1（%） | **72.01** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) | [`scits-neu06`](evalkit/README.md#registered-datasets) · [NEU06 指南](examples/neu06/README.md) |
| [BEACON ncRNA](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/rna-ncrna/)<br>RNA 家族分类 | 准确率（%） | **97.35** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) | [`beacon-ncrna`](evalkit/README.md#registered-datasets) |
| [SimXRD OL](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/xrd-simxrd/)<br>晶系分类 | 准确率（%） | **63.60** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) | [`simxrd-ol`](evalkit/README.md#registered-datasets) |
| [ATOM3D PSR](https://internlm.github.io/Sage-SciPerception/zh/docs/tasks/protein-struct-psr/)<br>蛋白质结构排序 | Spearman（%） | **35.36** | [文件](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) | [`atom3d-psr`](evalkit/README.md#registered-datasets) |

不同任务的指标不能直接比较：**MAD/MAE 是越高越好的比值。** MPBind 使用 assembly-1 重建评测集及逐蛋白平均 F1；PSR 使用平均 Spearman。表中成绩来自分别训练的任务模块。

## 反馈与参与

需要接入帮助、反馈问题，或希望贡献新的科学编码器、模态与任务时，请[提交 issue](https://github.com/InternLM/Sage-SciPerception/issues/new)说明科学表征、输入格式以及希望运行的步骤。

## 许可证

本仓库代码与文档采用 [Apache License 2.0](LICENSE) 开源。上游数据集、底座语言模型与科学编码器分别遵循各自的原许可证。

## 引用

如果你在研究或项目中使用了书生·元征（Sage-SciPerception），请引用：

```bibtex
@misc{sage_sciperception,
  author       = {{InternLM}},
  title        = {{Sage-SciPerception}},
  version      = {0.1.0},
  note         = {GitHub repository},
  year         = {2026},
  url          = {https://github.com/InternLM/Sage-SciPerception}
}
```
