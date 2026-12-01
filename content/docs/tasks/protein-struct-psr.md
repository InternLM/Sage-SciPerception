---
title: protein-struct/psr (ATOM3D PSR)
linkTitle: protein-struct/psr
description: Checkpoint interface and evaluation parameters for glm-5.3-flash/protein-struct/psr.
weight: 90
---

Technical interface and evaluation parameters for `glm-5.3-flash/protein-struct/psr`; see [Proteins](/modalities/biology/protein/) for modality overview and datasets.

| Field | Value |
|---|---|
| Task ID | `glm-5.3-flash/protein-struct/psr` |
| Backbone revision | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb` |
| Architecture | `atom` (`feature_dim=384`, `hidden_dim=1024`, `index_dim=32`, `max_atoms=512`, `task_head_outputs=1`, `output_dim=4096`) |
| Input channels | `[<=256, 384]` ProteinMPNN `v48-020` three-layer concatenated mean-binned states; `atom_numbering=false` |
| EvalKit dataset | [`atom3d-psr`](/docs/guides/evaluation/#datasets) (`atom3d-psr-year-backbone-text-gdt-ts-v2`) |
| Published score | Mean Spearman **35.36%** (step 200) |
| Checkpoint | [Files on Hugging Face](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) · [config.json](https://huggingface.co/internlm/Sage-SciPerception/blob/main/projectors/glm-5.3-flash/protein-struct/psr/config.json) |
