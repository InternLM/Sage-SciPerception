# Tutorial

> Load, serve, evaluate, and train a Sage-SciPerception projector.

---

LLMS index: [llms.txt](/Sage-SciPerception/llms.txt)

---

Start with the [projector architecture](/book/01-concepts/) and run a [CPU smoke check](/book/02-quickstart-cpu/). Then serve a crystal example [through vLLM](/book/03-vllm-serving/) and follow a full [EEG evaluation](/book/04-end-to-end-eval/). The remaining chapters use [TrainKit](/book/05-training-new-modality/) to prepare training and add evaluation datasets, and walk through all nine modalities in the [inference examples guide](/book/06-inference-examples/).

## Contents

- [1 Projector Architecture](/Sage-SciPerception/book/01-concepts/)
  - [What a checkpoint contains](/Sage-SciPerception/book/01-concepts/#checkpoint)
  - [The nine released modalities](/Sage-SciPerception/book/01-concepts/#modalities)
- [2 CPU Quickstart](/Sage-SciPerception/book/02-quickstart-cpu/)
  - [Download from the pinned snapshot](/Sage-SciPerception/book/02-quickstart-cpu/#download)
  - [Load and exercise the module](/Sage-SciPerception/book/02-quickstart-cpu/#forward)
- [3 vLLM Serving](/Sage-SciPerception/book/03-vllm-serving/)
  - [Serve the matching backbone](/Sage-SciPerception/book/03-vllm-serving/#serve)
  - [Send a crystal prompt](/Sage-SciPerception/book/03-vllm-serving/#crystal)
  - [Build a session for variable\-length inputs](/Sage-SciPerception/book/03-vllm-serving/#session)
- [4 End\-to\-End Eval](/Sage-SciPerception/book/04-end-to-end-eval/)
  - [Generate a prediction file](/Sage-SciPerception/book/04-end-to-end-eval/#generate)
  - [Score the saved answers on CPU](/Sage-SciPerception/book/04-end-to-end-eval/#score)
  - [Choose another dataset](/Sage-SciPerception/book/04-end-to-end-eval/#datasets)
- [5 Train \& Extend](/Sage-SciPerception/book/05-training-new-modality/)
  - [Read a training export](/Sage-SciPerception/book/05-training-new-modality/#data)
  - [Check packing before training](/Sage-SciPerception/book/05-training-new-modality/#preflight)
  - [Choose a recipe and export](/Sage-SciPerception/book/05-training-new-modality/#train)
  - [Add an evaluation dataset](/Sage-SciPerception/book/05-training-new-modality/#extend)
- [6 Ten\-Task Demos](/Sage-SciPerception/book/06-inference-examples/)
  - [Install client dependencies](/Sage-SciPerception/book/06-inference-examples/#setup)
  - [Run directly from public training samples \(\-\-sample\-dir\)](/Sage-SciPerception/book/06-inference-examples/#sample-dir)
  - [Input shapes and extra channels across all 10 tasks](/Sage-SciPerception/book/06-inference-examples/#channels)
  - [Full SciTS NEU06 walkthrough \(raw EEG to EvalKit\)](/Sage-SciPerception/book/06-inference-examples/#neu06)
    - [Pinned inputs](/Sage-SciPerception/book/06-inference-examples/#pinned-inputs)
    - [Score existing predictions on CPU](/Sage-SciPerception/book/06-inference-examples/#score-existing-predictions-on-cpu)
  - [hPancreas Single\-Cell Full Example \(Raw \.h5ad → Evaluation\)](/Sage-SciPerception/book/06-inference-examples/#hpancreas)
    - [Extract REVE features\, serve\, generate\, and score](/Sage-SciPerception/book/06-inference-examples/#extract-reve-features-serve-generate-and-score)
  - [hPancreas Single\-Cell Full Example \(Raw \.h5ad → Evaluation\)](/Sage-SciPerception/book/06-inference-examples/#hpancreas)

## Figures

- [Figure 1-1](/Sage-SciPerception/book/01-concepts/#fig-framework) — From scientific inputs to language\-model embeddings\.

## Tables

- [Table 1-1](/Sage-SciPerception/book/01-concepts/#tbl-modalities) — Scientific input for each released checkpoint\.

## Examples

- [Example 2-1](/Sage-SciPerception/book/02-quickstart-cpu/#eg-cpu-forward) — Run a synthetic two\-row projection on CPU\.
- [Example 6-1](/Sage-SciPerception/book/06-inference-examples/#eg-vllm-projector-variants) — Run spectra discrete channels\, RNA\/protein side channels\, and multi\-object prompts with vllm\_projector\.py\.

---

Section pages:

- [Scientific perception and projector architecture](/Sage-SciPerception/book/01-concepts/): How scientific representations become GLM-5.3-Flash prompt embeddings.
- [Download and verify a projector on CPU](/Sage-SciPerception/book/02-quickstart-cpu/): Pin the CIF checkpoint, inspect its configuration, and check a synthetic forward pass.
- [Serve projected inputs with vLLM](/Sage-SciPerception/book/03-vllm-serving/): Build an embedding prompt on the client and send it through the completions API.
- [Run an end-to-end evaluation with EvalKit](/Sage-SciPerception/book/04-end-to-end-eval/): Generate SciTS NEU06 predictions, resume a run, and score the saved answers on CPU.
- [Train a projector and extend evaluation](/Sage-SciPerception/book/05-training-new-modality/): Prepare a feature export, check XTuner packing, and register a new evaluation dataset.
- [Inference examples and channel guide](/Sage-SciPerception/book/06-inference-examples/): Unified ten-task inference with vllm_projector.py and full walkthroughs for NEU06 and single-cell hPancreas.
