# Sage-SciPerception v0.4.0

> 全面完成 v0.4.0 路线图：统一跨模态协同投影架构、旗舰多谱分子 RLVR、生物学跨模态迁移与 6 轴规模化机理消融，并新增 12 大前沿科学模态（33 类模态 / 50 项基准 / 31 组权重）。

---

LLMS 索引： [llms.txt](/Sage-SciPerception/zh/llms.txt)

---

**v0\.4\.0 · 2026-12-24**
- [查看版本](https://github.com/InternLM/Sage-SciPerception/releases/tag/v0.4.0)
- [源码 · tar\.gz](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.4.0.tar.gz)
- [源码 · zip](https://github.com/InternLM/Sage-SciPerception/archive/refs/tags/v0.4.0.zip)
- [InternLM\/Sage\-SciPerception](https://github.com/InternLM/Sage-SciPerception)

`v0.4.0`（`scipkit==0.4.0`）全面交付全部 **18 项 `v0.4.0` 路线图任务**，将书生·元征拓展至 **33 类表征模态（19 学科方向）、50 项基准与 31 组公开 `GLM-5.3-Flash-BF16` 投影权重**，并系统建立了多模态协同架构、迁移诊断与机理消融体系。

## 统一跨模态协同架构、迁移与机理

- **统一协同投影器（`#20`、`#23`）**：推出 `kind="synergistic"` 插件（共享主干 + 模态保留分支 + 凸组合 `AdaptiveGate` + `pair_group_id` 跨仪器融合），配套 `trainkit.mixture` 温度混合/梯度均衡诊断与 `evalkit.transfer` 标准化迁移差值报告。
- **旗舰多谱分子对齐与物理 Verifier / RLVR（`#21`，`mol-multispectra`）**：27,271 唯一分子（0 Murcko 骨架泄漏）实现 1/2/3+ 模态单调增益（Tanimoto **0.2083 → 0.2443 → 0.2490**）、无 `side.npy` 纯编码器（**0.2618**）及 2 轮 RDKit 物理 Verifier 精修（**7.08%** InChIKey14@1 / **72.92%** 分子式合法率 / **0.2790** Tanimoto，4 模态交集达 **23.53%**），双臂权重均已开源。
- **生物学跨模态迁移与无读出消融（`#22`）**：去侧通道显著提升细胞对象级任务（`hpancreas` **81.06%** Macro-F1 / 联合 **97.27%** Acc；`micro-bbbc021` **68.29%**），而致密残基级 `mpbind-ba1` 验证了 `+17.44 pp` 读出依赖；`pair_group_id` 融合在细胞对（`38.28% → 41.41%`）与蛋白对（有效率 `83.59% → 97.66%`、PPI F1 `17.15% → 55.66%`）双双带来一致正增益。
- **6 轴机理与 `N=1→20` 规模化消融（`#24`）**：`AdaptiveGate` 防止 `-57.3 pp` 少数模态灾难崩塌（`micro-bbbc021` **58.61% vs 1.29%**、`weather-era5` **69.61% > Gate 1 67.75% vs 36.78%**），清晰划分三类 `side.npy` 依赖区间，且 Verifier 迭代精修在全部四个领域超越 greedy `K=1`（联合 `msms` 最高 **2.31×**）。

## 新增 12 大前沿科学模态（`#25`–`#36`）

- **活细胞显微延时视频（`video/video-livecell`）**：冻结 `V-JEPA 2` → **100.00% Macro-F1 / 100.00% Acc**（1,008 未见孔板测试片段，超文本基线 +91.75 pp）。
- **2D 流体动力学 PDE 场（`pde/pde-well`）**：冻结 `Poseidon-B` → **74.11% Macro-F1 / 0.0672 `log10` MAE**（855 未见轨迹测试片段，超越 Gate 1 `73.19%`）。
- **2D 生物声学谱图（`audio/audio-beans`）**：冻结 `AST` → **33.54% Macro-F1 / 66.39% Sample-F1**（2,250 录音隔离窗口）。
- **可穿戴多轴 IMU 传感（`sensor/sensor-pamap2`）**：冻结 `MOMENT-1-base` → **88.32% Macro-F1 / 90.93% Acc**（1,003 被试隔离窗口，超越 Gate 1 `87.98%`）。
- **3D 体积医学 CT（`med3d/med3d-ct`）**：冻结 `M3D-CLIP` → **90.05% Macro-F1 / 89.34% Acc**（610 例 OrganMNIST3D 三维 CT）。
- **多光谱卫星遥感（`eo/eo-eurosat`）**：冻结 `Clay v1.5` → **94.69% Macro-F1 / 96.41% Acc**（5,400 经度隔离 13 波段遥感瓦片，超越 Gate 1 `94.41%`）。
- **材料 SEM 扫描电镜（`em/em-uhcsdb`）**：冻结 `DINOv2-base` → **61.38% Macro-F1 / 81.39% Acc**（231 试样隔离电镜显微图）。
- **表观基因组染色质轨迹（`epi/epi-encode`）**：冻结 `Enformer` → **62.63% Macro-F1 / 62.76% Acc**（1,936 个 `chr8/chr9` 染色体隔离位点）。
- **催化表面 3D 原子系统（`catalysis/cat-oc20`）**：冻结 `EquiformerV2-31M` → **2.60 MAD/MAE / 0.6283 eV MAE**（2,000 OOD 催化表面，文本基线 3.26×）。
- **高能物理粒子喷注（`hep/hep-jetclass`）**：冻结 `ParT` → **66.97% Macro-F1 / 66.92% Acc**（2,500 分片隔离 JetClass-II 喷注）。
- **全切片组织病理 WSI（`wsi/wsi-pathology`）**：冻结 `Phikon` → **90.77% Macro-F1 / 90.82% Acc**（2,048 切片隔离 PatchCamelyon 块）。
- **静息态 fMRI 脑连接组（`neuro/neuro-fmri`）**：冻结 `BrainLM-111M` → **55.94% Macro-F1 / 57.98% Acc**（307 跨 20 中心被试隔离样本）。
- **62 行公开训练样例集**：[`internlm/Sage-SciPerception-Training`](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training) 扩充至全部 **31** 组 2-row 切片（`samples/overview.jsonl` 共 **62 行**）。
