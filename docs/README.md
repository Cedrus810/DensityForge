# DensityForge 文档索引

更新日期：2026-12-25

## 先读什么

| 文档 | 用途 | 状态 |
|---|---|---|
| [`../README.md`](../README.md) | 构建、CLI、测试和仓库导航 | 当前实现 |
| [`CPP_DDEC6_STATUS.md`](CPP_DDEC6_STATUS.md) | C++ 主路径进度、oracle 结果、已知限制 | 持续更新 |
| [`M0_CHARGEMOL_ORACLE.md`](M0_CHARGEMOL_ORACLE.md) | Chargemol 3.5 下载、校验、构建和 smoke test | 已完成 |
| [`specs/ddec6_equation_map.md`](specs/ddec6_equation_map.md) | 代码函数与论文公式、ESI、测试的映射 | 候选映射，待补全 |
| [`specs/exact_profile.md`](specs/exact_profile.md) | 当前数值语义、容差和兼容性边界 | 候选 profile，待冻结 |
| [`specs/refdb_format.md`](specs/refdb_format.md) | Chargemol 参考密度库格式、预处理和氧化态规则 | 当前兼容规格 |
| [`specs/grid_and_pbc.md`](specs/grid_and_pbc.md) | 网格、径向壳、零值阈值、空壳和周期边界语义 | 当前兼容规格 |
| [`specs/reshaping_ab_results.md`](specs/reshaping_ab_results.md) | 兼容/QP 双路径 A/B 结果与默认路径决策 | P0 已完成 |
| [`specs/numerical_invariance_results.md`](specs/numerical_invariance_results.md) | 晶胞复制、原点、加密、真空和低密度尾部回归 | P2 已完成 |
| [`specs/wfx_format.md`](specs/wfx_format.md) | WFX 支持子集、密度积分与 ozone 回归 | P3 首版已完成 |
| [`specs/vasp_format.md`](specs/vasp_format.md) | VASP/PAW 支持子集、核心校正与 NaCl 回归 | P4 首版已完成 |
| [`specs/exact_profile_gate.md`](specs/exact_profile_gate.md) | 严格 exact profile 冻结门槛与剩余缺口 | P5 已评估，未冻结 |
| [`specs/cpu_baseline.md`](specs/cpu_baseline.md) | CPU 性能基线、阶段耗时与优化次序 | P6 首轮已完成 |
| [`specs/cuda_baseline.md`](specs/cuda_baseline.md) | CUDA CSR 后端、数值对照与性能基线 | P6 原型已完成 |
| [`specs/differentiable_core.md`](specs/differentiable_core.md) | 固定几何 stockholder VJP、反向公式和有限差分验证 | P7 首版已完成 |
| [`specs/differentiable_reshaping.md`](specs/differentiable_reshaping.md) | 径向 QP/KKT 固定活动集 VJP、伴随公式与 oracle 回归 | P7 第二项已完成 |
| [`specs/differentiable_reference.md`](specs/differentiable_reference.md) | 参考密度固定相邻节点插值 VJP、链式法则与守恒验证 | P7 第三项已完成 |
| [`specs/differentiable_stockholder_reference.md`](specs/differentiable_stockholder_reference.md) | CPU/CUDA 参考电荷 → profile → stockholder 链式 VJP 与跨后端验证 | P7 第四项已完成 |
| [`specs/differentiable_geometry_response.md`](specs/differentiable_geometry_response.md) | 坐标/晶胞有限差分拓扑响应与不可微边界标记 | P7 第五项已完成 |
| [`specs/cuda_vjp.md`](specs/cuda_vjp.md) | CUDA 固定几何 stockholder VJP、确定性 kernel 与 CPU/CUDA 对照 | P7 第六项已完成 |
| [`specs/differentiable_tail_reshape.md`](specs/differentiable_tail_reshape.md) | 尾部指数 reshape 固定分支隐式 VJP、四类梯度与多活动集回归 | P7 第七项已完成 |
| [`specs/differentiable_conditioning.md`](specs/differentiable_conditioning.md) | Stage 3 conditioning 固定分支 VJP、壳和/参考电荷/核心人口梯度与守恒验证 | P7 第八项已完成 |
| [`specs/differentiable_weighted_average.md`](specs/differentiable_weighted_average.md) | Stage 4–7 weighted spherical average/slope 固定拓扑 VJP 与随机有限差分验证 | P7 第九项已完成 |
| [`specs/differentiable_kappa.md`](specs/differentiable_kappa.md) | κ renormalization 指数/floor/reset 固定分支 VJP 与随机有限差分验证 | P7 第十项已完成 |
| [`specs/differentiable_stockholder_statistics.md`](specs/differentiable_stockholder_statistics.md) | Stockholder shell statistics 固定几何 VJP、population 等价与随机有限差分验证 | P7 第十一项已完成 |
| [`specs/differentiable_ddec6_chain.md`](specs/differentiable_ddec6_chain.md) | Stage 3–7 固定分支链式 VJP、API、梯度边界与全分量有限差分验证 | P7 第十二项已完成 |
| [`specs/atom_centered_engine.md`](specs/atom_centered_engine.md) | 原子中心网格可微引擎（Python/JAX）：做法、与 Chargemol 的差异、导数与速度 | 第 1–3 步已完成；B1–B6 已完成 |
| [`plans/2026-12-24_atom_centered_engine.md`](plans/2026-12-24_atom_centered_engine.md) | 上项的施工计划 | 已执行 |
| [`plans/2026-12-24_charge_model_base.md`](plans/2026-12-24_charge_model_base.md) | 多极、省内存 ESP、参考库、训练分区参数的施工计划 | B1–B6 已完成 |
| [`../experiments/2026-12-24_atom_centered/results/conformations.md`](../experiments/2026-12-24_atom_centered/results/conformations.md) | B4 构象固定电荷代价 | 已完成 |
| [`../experiments/2026-12-24_atom_centered/results/reference_library_comparison.md`](../experiments/2026-12-24_atom_centered/results/reference_library_comparison.md) | B5 独立参考库换库对照 | 已完成 |
| [`specs/learned_partition.md`](specs/learned_partition.md) | 可训练分区参数模型、目标、导数边界与适用限制 | v0 训练完成，仍为原型 |
| [`../experiments/2026-12-24_atom_centered/results/training_params.md`](../experiments/2026-12-24_atom_centered/results/training_params.md) | B6 训练参数、梯度检查与留出集结果 | 已完成 |
| [`../DDEC6_Reimplementation_Project_Design.md`](../DDEC6_Reimplementation_Project_Design.md) | 长期科学目标、GPU/可微路线和里程碑 | 设计文档，非当前能力清单 |

## 当前事实与长期设计

`README.md`、`CPP_DDEC6_STATUS.md` 和 `specs/` 描述**当前 C++ 实现**。

`DDEC6_Reimplementation_Project_Design.md` 描述**长期目标**。其中完整 Python/JAX 包结构、CUDA 默认后端、批处理和七阶段可微接口仍属于规划；当前已实现固定几何 stockholder VJP、径向 QP/KKT 固定活动集 VJP、参考密度固定节点插值 VJP、CPU/CUDA 参考电荷 stockholder 链式 VJP、坐标/晶胞拓扑响应诊断、CUDA 固定几何 stockholder VJP、尾部指数 reshape 固定分支 VJP、Stage 3 conditioning 固定分支 VJP、Stage 4–7 weighted spherical average 固定拓扑 VJP、κ 固定更新分支 VJP、stockholder shell statistics 固定几何 VJP 和 Stage 3–7 固定分支链式 VJP，不应据此假设完整 DDEC6-AD 已可用。

## 规格标注规则

规格文档使用以下标签：

- **已实现**：代码中存在对应路径；
- **已对照**：至少一个 Chargemol 3.5 同输入案例通过；
- **待映射**：尚未逐项核对论文正文、ESI 或 2022 勘误；
- **计划**：当前代码未实现。

“已对照”不等于“对所有输入严格等价”。只有完成公式映射、边界条件审计和更广泛回归后，才能把 profile 从 `chargemol_3_5_exact_candidate` 升级为严格 DDEC6-exact。

## 当前验证入口

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j2
ctest --test-dir build/release --output-on-failure

DENSITYFORGE_BIN="$PWD/build/release/densityforge" \
  ./scripts/validate_cpp_ddec6.sh

python3 scripts/validate_cpp_ddec6_cases.py \
  --densityforge build/release/densityforge \
  --output-dir build/validation/ddec6_cases

python3 scripts/compare_reshaping_paths.py \
  --densityforge build/release/densityforge \
  --output-dir build/validation/reshaping_ab

python3 scripts/validate_numerical_invariance.py \
  --densityforge build/release/densityforge \
  --reference /path/to/atomic_densities \
  --output-dir build/validation/numerical_invariance

python3 scripts/validate_wfx_ozone.py \
  --densityforge build/release/densityforge \
  --reference /path/to/atomic_densities \
  --output-dir build/validation/wfx_ozone

python3 scripts/validate_vasp_nacl.py \
  --densityforge build/release/densityforge \
  --reference /path/to/atomic_densities \
  --output-dir build/validation/vasp_nacl
```
