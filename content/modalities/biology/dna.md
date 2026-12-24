---
title: DNA & Epigenomics
linkTitle: DNA
description: Genomic DNA sequence overview, common benchmarks, and GUE splice-site classification results.
weight: 50
url: /modalities/dna/
---

## Overview

DNA sequences consist of four bases (`A`, `C`, `G`, `T`) encoding exons, introns, and regulatory motifs. Because subword tokenization blurs single-base boundary positions, general language models struggle to localize exact splice junctions from raw character strings alone.

Sage-SciPerception pairs **DNABERT-2** task-adapted probability readouts (`[1, 3]` over acceptor, donor, and neither at the central boundary of 400-base human fragments) with a dedicated projector into GLM-5.3-Flash for structured JSON classification.

## Common datasets

| Dataset | Scope and characteristics | Usage in Sage-SciPerception |
| --- | --- | --- |
| **GUE `splice/reconstructed`** | Human splice-site benchmark (acceptor / donor / neither) from Genome Understanding Evaluation | `gue-splice` (4,562 test fragments; train/dev deduplicated against test under canonical reverse-complement groups) |
| **Genomic Benchmarks / NT Benchmarks** | Public regulatory-element and chromatin benchmarks | Same genomic sequence foundation-model ecosystem |

## Sage-SciPerception capabilities & results

| Dimension | Details |
| --- | --- |
| Supported task | **Splice-site classification** (`0` acceptor, `1` donor, `2` neither) |
| Benchmark result | **GUE splice MCC = 87.87%** (`glm-5.3-flash/dna/splice` v0.1.0 checkpoint) |
| Input channels | `[1, 3]` calibrated DNABERT-2 readout tensor |

- Checkpoint specification: [GUE splice task reference](/docs/tasks/dna-splice/)
- Inference example: [`examples/vllm_projector.py`](https://github.com/InternLM/Sage-SciPerception/blob/main/examples/vllm_projector.py)
- Public training slice: [`samples/dna/splice/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/dna/splice)
## v0.4.0 Extension: Epigenomics & Chromatin Tracks (`epi-encode`)

In `v0.4.0`, this modality group expands to **epigenomic chromatin regulatory tracks** via **ENCODE GRCh38 K562** (`encode-k562-chromatin-v1`, chr8/chr9 chromosome-disjoint test split). Strand-equivariant 3,072-dim **Enformer** tokens (`[65, 3072]`) paired with a 5-state calibrated readout (`side.npy`) reach **Macro-F1 = 62.63%** and **Accuracy = 62.76%**.

- Checkpoint specification: [ENCODE K562 Chromatin task reference](/docs/tasks/epi-encode/)
- Public training slice: [`samples/epi/epi-encode/`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/main/samples/epi/epi-encode)
