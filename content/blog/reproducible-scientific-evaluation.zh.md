---
title: 让九项科学基准评测可复现
description: 固定参考集、可恢复的预测日志，以及按数据集实现的 CPU 评分。
date: 2026-11-29
authors: [internlm]
images:
  - https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/spectra-zh.gif
linkTitle: 可复现科学评测
icon: fa-solid fa-check-double
---


EvalKit 从 SciTS NEU06 睡眠分期起步，如今通过同一个 `scip-eval score` 命令提供九个数据集 ID。各数据集实现负责自己的参考集、答案规则和指标。评分器按 ID 将参考答案和 JSONL 预测记录对齐，再写出逐条结果和汇总报告。

## 校验参考集并明确答案解析规则

以 SciTS NEU06 为例，加载器将参考条数及有序 `[eval_id, label]` 键值对的 SHA-256 与协议中的固定值核对。其他基准会记录各自的指纹，或校验对应的参考文件。即使基准所用的文件格式不同，这些校验和元数据也能标识评分所用的参考集。

共享函数 `answer_span` 取最后一个 `</think>` 之后的文本。如有完整的 `<answer>…</answer>`，则取最后一个这类区间，然后去掉外层 Markdown 代码围栏。各数据集自行定义预测的有效性和评分规则。例如，NEU06 可以报告格式不合规，同时保留从中提取出的睡眠阶段标签。

## 将预测日志绑定到生成运行

生成循环根据有序输入、模型与服务标识及解码参数绑定 `run_id`。运行标识写入伴随文件，每条追加记录也带有这个 ID。标识一致时，恢复运行会跳过已写入的 ID。设置变化后，应写入新文件。已有的预测文件即使没有 `run_id` 也可以评分。同一个 `eval_id` 如有多条记录，评分器使用最后一条。

默认对固定参考集中的所有 ID 评分，将缺失预测计为空答案。`--only-responded` 只对已有响应的子集评分，并在结果中注明这一选择。

## 按指标引入 CPU 依赖

核心包优先使用 Python 标准库。ATOM3D PSR 用 `scipy` 计算排序指标，QM9S 分子评分使用 `rdkit`、`myopic-mces` 和 `pulp`。根目录的 CPU CI 作业安装这些可选依赖，运行根目录、EvalKit 和 TrainKit 的测试，有任何测试被跳过就判定失败。

[评测教程](/book/04-end-to-end-eval/)包含 NEU06 的完整流程和九个数据集 ID。[查看 CI 工作流](https://github.com/InternLM/Sage-SciPerception/blob/main/.github/workflows/ci.yml)。
