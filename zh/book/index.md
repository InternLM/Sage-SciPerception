# 教程

> 逐步加载、部署、评测和训练 Sage-SciPerception 投影模块。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

先了解[投影模块架构](/book/01-concepts/)，再完成 [CPU 快速校验](/book/02-quickstart-cpu/)。接下来[通过 vLLM](/book/03-vllm-serving/) 运行晶体示例，并完成一次[脑电端到端评测](/book/04-end-to-end-eval/)。随后两章介绍如何用 [TrainKit](/book/05-training-new-modality/) 准备训练并扩展评测数据集，以及如何通过 [`examples/` 指南](/book/06-inference-examples/)运行全九模态统一客户端与 NEU06 完整示例。

## 目录

- [1 感知与投影架构](/Sage-SciPerception/zh/book/01-concepts/)
  - [检查点的内容](/Sage-SciPerception/zh/book/01-concepts/#checkpoint)
  - [九种已发布模态](/Sage-SciPerception/zh/book/01-concepts/#modalities)
- [2 CPU 下载与校验](/Sage-SciPerception/zh/book/02-quickstart-cpu/)
  - [从固定快照下载](/Sage-SciPerception/zh/book/02-quickstart-cpu/#download)
  - [加载并运行投影模块](/Sage-SciPerception/zh/book/02-quickstart-cpu/#forward)
- [3 vLLM 推理部署](/Sage-SciPerception/zh/book/03-vllm-serving/)
  - [启动匹配的主干模型](/Sage-SciPerception/zh/book/03-vllm-serving/#serve)
  - [发送晶体提示词](/Sage-SciPerception/zh/book/03-vllm-serving/#crystal)
  - [为变长输入建立会话](/Sage-SciPerception/zh/book/03-vllm-serving/#session)
- [4 EvalKit 端到端评测](/Sage-SciPerception/zh/book/04-end-to-end-eval/)
  - [生成预测文件](/Sage-SciPerception/zh/book/04-end-to-end-eval/#generate)
  - [在 CPU 上为已保存答案评分](/Sage-SciPerception/zh/book/04-end-to-end-eval/#score)
  - [选择其他数据集](/Sage-SciPerception/zh/book/04-end-to-end-eval/#datasets)
- [5 训练与模态扩展](/Sage-SciPerception/zh/book/05-training-new-modality/)
  - [读取训练导出数据](/Sage-SciPerception/zh/book/05-training-new-modality/#data)
  - [训练前检查打包结果](/Sage-SciPerception/zh/book/05-training-new-modality/#preflight)
  - [选择训练配方并导出](/Sage-SciPerception/zh/book/05-training-new-modality/#train)
  - [添加评测数据集](/Sage-SciPerception/zh/book/05-training-new-modality/#extend)
- [6 全模态推理示例](/Sage-SciPerception/zh/book/06-inference-examples/)
  - [准备客户端环境](/Sage-SciPerception/zh/book/06-inference-examples/#setup)
  - [直接消费公开训练样例（\-\-sample\-dir）](/Sage-SciPerception/zh/book/06-inference-examples/#sample-dir)
  - [十项任务的输入张量与附加通道](/Sage-SciPerception/zh/book/06-inference-examples/#channels)
  - [SciTS NEU06 完整示例（原始 EEG → 评测）](/Sage-SciPerception/zh/book/06-inference-examples/#neu06)
    - [固定版本输入来源](/Sage-SciPerception/zh/book/06-inference-examples/#固定版本输入来源)
    - [仅对已有预测文件评分（CPU）](/Sage-SciPerception/zh/book/06-inference-examples/#仅对已有预测文件评分cpu)
  - [hPancreas 单细胞注释完整示例（原始 \.h5ad → 评测）](/Sage-SciPerception/zh/book/06-inference-examples/#hpancreas)
    - [从原始 EEG 波形重现特征、生成并评分](/Sage-SciPerception/zh/book/06-inference-examples/#从原始-eeg-波形重现特征生成并评分)
  - [hPancreas 单细胞注释完整示例（原始 \.h5ad → 评测）](/Sage-SciPerception/zh/book/06-inference-examples/#hpancreas)

## 图目录

- [图 1-1](/Sage-SciPerception/zh/book/01-concepts/#fig-framework) — 从科学输入到语言模型嵌入。

## 表目录

- [表 1-1](/Sage-SciPerception/zh/book/01-concepts/#tbl-modalities) — 各已发布检查点所需的科学输入。

## 示例目录

- [示例 2-1](/Sage-SciPerception/zh/book/02-quickstart-cpu/#eg-cpu-forward) — 在 CPU 上投影两行合成数据。
- [示例 6-1](/Sage-SciPerception/zh/book/06-inference-examples/#eg-vllm-projector-variants) — 使用 vllm\_projector\.py 运行光谱离散通道、RNA\/蛋白侧输入与多对象比较。

---

本节页面：

- [科学感知与投影模块架构](/Sage-SciPerception/zh/book/01-concepts/): 了解科学表征如何成为 GLM-5.3-Flash 的提示词嵌入。
- [在 CPU 上下载并校验投影模块](/Sage-SciPerception/zh/book/02-quickstart-cpu/): 固定 CIF 检查点版本，检查配置，并用合成数据运行前向计算。
- [通过 vLLM 部署科学投影](/Sage-SciPerception/zh/book/03-vllm-serving/): 在客户端组装提示词嵌入，再通过 completions API 发送。
- [使用 EvalKit 完成端到端评测](/Sage-SciPerception/zh/book/04-end-to-end-eval/): 生成 SciTS NEU06 预测，恢复中断的运行，并在 CPU 上为已保存的答案评分。
- [训练投影模块并扩展评测](/Sage-SciPerception/zh/book/05-training-new-modality/): 准备特征导出数据，检查 XTuner 打包，并注册新的评测数据集。
- [全模态推理示例与通道指南](/Sage-SciPerception/zh/book/06-inference-examples/): 在线复用 vllm_projector.py 覆盖十个任务（九种科学模态），以及 NEU06 与 hPancreas 完整示例。
