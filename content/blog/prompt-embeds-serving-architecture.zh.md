---
title: 通过提示词嵌入接入科学输入
description: 由客户端组装科学提示词，由 vLLM 提供主干模型推理服务。
date: 2026-11-18
authors: [internlm]
images:
  - https://raw.githubusercontent.com/InternLM/Sage-SciPerception/main/assets/crystal-zh.gif
linkTitle: 提示词嵌入推理架构
icon: fa-solid fa-microchip
---


公开的晶体示例将 CHGNet 原子状态映射到 GLM-5.3-Flash 文本词元所在的嵌入空间。投影在客户端完成，原版 vLLM 服务可以通过现有的 `prompt_embeds` 接口接收结果。新增任务可使用自己的科学表征和投影模块配置，同时沿用同一个语言模型端点。

## 按主干模型的要求组装提示词

客户端按检查点指定的原生对话模板渲染提示词，为科学载荷预留位置，并从 vLLM 部署的同一主干快照读取所需的文本嵌入行。随后，客户端投影科学特征，检查行数是否与预留区间匹配，再将投影结果转换为文本嵌入矩阵的数据类型并写入矩阵。客户端序列化完整矩阵并发送到 `/v1/completions`，由 vLLM 继续生成。

因此，模型修订版本是接口的一部分。分词器、文本嵌入行和提示词布局必须与检查点及部署的主干一致。本地客户端只需读取用到的嵌入行，无需加载完整语言模型。

## 针对不同载荷复用模型状态

`GlmProjectorPrompt` 缓存固定问题及其载荷布局。NEU06 示例中的脑电分段具有统一的特征长度，因此使用了这个适配器。`GlmProjectorSession` 在输入长度各异的问题间复用投影模块和分词器，并为每个提示词计算载荷区间、读取对应的文本嵌入行。

对多对象提示词，适配器接收按对象排列的特征行，以及每个对象的长度。配置可通过 `atom_numbering` 渲染带编号的位置，调用者可按对象分组提供 `payload_labels`。可选的 `discrete` 和 `side` 输入取决于投影模块配置。需要 `counts` 时，默认使用各对象长度。以上细节均由客户端适配器处理，vLLM 接收组装完成的嵌入矩阵。

启动参数和晶体推理命令见[部署教程](/book/03-vllm-serving/)。[查看适配器源码](https://github.com/InternLM/Sage-SciPerception/blob/main/evalkit/src/evalkit/glm_prompt_embeds.py)。
