# Community Benchmark Scorecards

Reproducible full-split evaluation entries for all registered EvalKit protocols. Each row is backed by a validated JSON record under [`entries/`](entries/).

## Submit a scorecard

1. Score predictions on the full frozen test split:
   ```bash
   scip eval score --task <task> --references <refs> --responses <responses.jsonl> \
     --out-dir ./score --format markdown
   ```
2. Create a sanitized scorecard entry (no local paths or credentials):
   ```bash
   scip scorecard add --summary ./score/summary.json \
     --model "<model-name>" --backbone "<backbone>" --encoder "<encoder>" \
     --out scorecards/entries/<slug>.json --markdown
   ```
3. Validate all entries and re-render the table before opening a PR:
   ```bash
   scip scorecard validate
   scip scorecard render
   ```

> Percentage metrics are labeled `(%)` (e.g., `Acc@1 (%)`); all other classification/ranking metrics use the native EvalKit scale (`0`–`1`), and `MAD/MAE` is a dimensionless ratio (higher is better).

## Leaderboard

| Task | Protocol | Metric | Score | Model | Backbone | Encoder | Date | Link |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- |
| `astro-desi` | `astroclip-desi-v1` | MAD/MAE | 19.9371 | Sage-SciPerception (astro-spectra/astro-desi) | zai-org/GLM-5.3-Flash-BF16 | SpecFormer + calibrated readout | 2026-12-22 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/astro-spectra/astro-desi) |
| `atom3d-psr` | `atom3d-psr-year-backbone-text-gdt-ts-v2` | Mean Spearman | 0.3536 | Sage-SciPerception (protein-struct/psr) | zai-org/GLM-5.3-Flash-BF16 | ProteinMPNN v48-020 | 2026-12-01 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-struct/psr) |
| `audio-beans` | `beans-enabirds-v1` | Macro-F1 | 0.3354 | Sage-SciPerception (audio/audio-beans) | zai-org/GLM-5.3-Flash-BF16 | AST + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/audio/audio-beans) |
| `beacon-ncrna` | `beacon-rna-bioinstructions-v1` | Acc | 0.9735 | Sage-SciPerception (rna/ncrna) | zai-org/GLM-5.3-Flash-BF16 | RNA-FM + RiNALMo readout | 2026-12-01 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/rna/ncrna) |
| `cat-oc20` | `oc20-is2re-ood-v1` | MAD/MAE | 2.5974 | Sage-SciPerception (catalysis/cat-oc20) | zai-org/GLM-5.3-Flash-BF16 | EquiformerV2-31M + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/catalysis/cat-oc20) |
| `em-uhcsdb` | `uhcsdb-microconstituent-v1` | Macro-F1 | 0.6138 | Sage-SciPerception (em/em-uhcsdb) | zai-org/GLM-5.3-Flash-BF16 | DINOv2-base + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/em/em-uhcsdb) |
| `eo-eurosat` | `eurosat-ms-spatial-v1` | Macro-F1 | 0.9469 | Sage-SciPerception (eo/eo-eurosat) | zai-org/GLM-5.3-Flash-BF16 | Clay v1.5 + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eo/eo-eurosat) |
| `epi-encode` | `encode-k562-chromatin-v1` | Macro-F1 | 0.6263 | Sage-SciPerception (epi/epi-encode) | zai-org/GLM-5.3-Flash-BF16 | Enformer + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/epi/epi-encode) |
| `gue-splice` | `gue-splice-reconstructed-mcc-v1` | MCC | 0.8787 | Sage-SciPerception (dna/splice) | zai-org/GLM-5.3-Flash-BF16 | DNABERT-2 | 2026-12-01 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/dna/splice) |
| `hep-jetclass` | `jetclass2-10class-v1` | Macro-F1 | 0.6697 | Sage-SciPerception (hep/hep-jetclass) | zai-org/GLM-5.3-Flash-BF16 | ParT + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/hep/hep-jetclass) |
| `hpancreas` | `scgpt-hpancreas-v1` | Macro-F1 | 0.7973 | Sage-SciPerception (sc-rna/hpancreas) | zai-org/GLM-5.3-Flash-BF16 | scGPT whole-human (B0 readout) | 2026-12-03 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sc-rna/hpancreas) |
| `llm4mat-jarvis` | `llm4mat-jarvis-formation-energy-cif-v1` | MAD/MAE | 15.0300 | Sage-SciPerception (cif/jarvis) | zai-org/GLM-5.3-Flash-BF16 | CHGNet 0.3.0 | 2026-12-01 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/cif/jarvis) |
| `med3d-ct` | `medmnist3d-organ-v1` | Macro-F1 | 0.9005 | Sage-SciPerception (med3d/med3d-ct) | zai-org/GLM-5.3-Flash-BF16 | M3D-CLIP + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/med3d/med3d-ct) |
| `micro-bbbc021` | `bbbc021-moa-v1` | Macro-F1 | 0.6533 | Sage-SciPerception (microscopy/micro-bbbc021) | zai-org/GLM-5.3-Flash-BF16 | OpenPhenom (vit_small_patch16_256) | 2026-12-22 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/microscopy/micro-bbbc021) |
| `mol-multispectra` | `mol-multispectra-v1` | InChIKey14@1 | 0.0708 | Sage-SciPerception (mol-multispectra/mol-multispectra-noside) | zai-org/GLM-5.3-Flash-BF16 | MultiSpectraAligner (readout-free + RDKit verifier) | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol-multispectra/mol-multispectra-noside) |
| `mol3d-qm9` | `qm9-3d-gap-v1` | MAD/MAE | 8.5756 | Sage-SciPerception (mol3d/mol3d-qm9) | zai-org/GLM-5.3-Flash-BF16 | Uni-Mol + 5-fold calibrated readout | 2026-12-22 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/mol3d/mol3d-qm9) |
| `mpbind-ba1` | `mpbind-ppi-reconstructed-ba1-sequence-sites-v1` | Per-protein F1 | 0.6112 | Sage-SciPerception (protein-seq/mpbind) | zai-org/GLM-5.3-Flash-BF16 | ESM-2 650M + ESMC readout | 2026-12-01 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/protein-seq/mpbind) |
| `msms-massspecgym` | `massspecgym-v1` | Acc@1 | 0.3608 | Sage-SciPerception (msms/msms-massspecgym) | zai-org/GLM-5.3-Flash-BF16 | DreaMS SSL + calibrated readout | 2026-12-22 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/msms/msms-massspecgym) |
| `neuro-fmri` | `abide-pcp-cc400-v1` | Macro-F1 | 0.5594 | Sage-SciPerception (neuro/neuro-fmri) | zai-org/GLM-5.3-Flash-BF16 | BrainLM-111M + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/neuro/neuro-fmri) |
| `nmr-elucidation` | `alberts-nmr-v1` | Acc@1 (%) | 56.7500 | Sage-SciPerception (nmr/nmr-elucidation) | zai-org/GLM-5.3-Flash-BF16 | 1D ResNet-Transformer NMR encoder + calibrated readout | 2026-12-22 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/nmr/nmr-elucidation) |
| `pde-well` | `the-well-trl2d-tcool-v1` | Macro-F1 | 0.7411 | Sage-SciPerception (pde/pde-well) | zai-org/GLM-5.3-Flash-BF16 | Poseidon-B + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/pde/pde-well) |
| `qm9s-allspectra` | `diffspectra-compute-metrics-v1` | Acc@1 (%) | 49.7500 | Sage-SciPerception (spectra/qm9s) | zai-org/GLM-5.3-Flash-BF16 | IR/Raman/UV-Vis spectral patches | 2026-12-01 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/spectra/qm9s) |
| `scits-neu06` | `scits-neu06-v1` | Macro-F1 | 0.7201 | Sage-SciPerception (eeg/neu06) | zai-org/GLM-5.3-Flash-BF16 | REVE-Base | 2026-12-01 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/eeg/neu06) |
| `scits-phu01` | `scits-classification-text-3dp-ecg100hz-v1` | Macro-F1 | 0.7153 | Sage-SciPerception (ecg/phu01) | zai-org/GLM-5.3-Flash-BF16 | ST-MEM | 2026-12-01 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/ecg/phu01) |
| `sensor-pamap2` | `pamap2-har-subject-disjoint-v1` | Macro-F1 | 0.8832 | Sage-SciPerception (sensor/sensor-pamap2) | zai-org/GLM-5.3-Flash-BF16 | MOMENT-1-base + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/sensor/sensor-pamap2) |
| `simxrd-ol` | `simxrd-ol-crystal7-text-maxbin0.1deg-v1` | Accuracy | 0.6360 | Sage-SciPerception (xrd/simxrd) | zai-org/GLM-5.3-Flash-BF16 | SimXRD residual CNN | 2026-12-01 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/xrd/simxrd) |
| `video-livecell` | `livecell-timelapse-v1` | Macro-F1 | 1.0000 | Sage-SciPerception (video/video-livecell) | zai-org/GLM-5.3-Flash-BF16 | V-JEPA 2 + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/video/video-livecell) |
| `weather-era5` | `weatherbench2-synoptic-v1` | Macro-F1 | 0.7111 | Sage-SciPerception (weather/weather-era5) | zai-org/GLM-5.3-Flash-BF16 | ClimaX-5.625deg + calibrated readout | 2026-12-22 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/weather/weather-era5) |
| `wsi-pathology` | `pcam-camelyon16-v1` | Macro-F1 | 0.9077 | Sage-SciPerception (wsi/wsi-pathology) | zai-org/GLM-5.3-Flash-BF16 | Phikon ViT-B/16 + calibrated readout | 2026-12-24 | [Artifact](https://huggingface.co/internlm/Sage-SciPerception/tree/main/projectors/glm-5.3-flash/wsi/wsi-pathology) |
