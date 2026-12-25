# DensityForge

DensityForge 包含独立的 C++ DDEC6 电荷分区实现和面向小分子电荷模型的 Python/JAX 可微引擎。C++ 路径以复现 Chargemol 3.5 的数值语义为目标；Python/JAX 路径使用原子中心球面网格，支持电荷响应、多极、径向矩和分区参数训练。

> **当前状态（2026-12-25）**：C++ 主路径可运行，92 个单元测试通过；CUBE oracle、reshaping A/B、P2 数值不变性、WFX ozone、VASP4/VASP5 NaCl、固定几何 stockholder VJP、径向 QP/KKT VJP、参考插值 VJP、参考电荷 stockholder 链式 VJP、坐标/晶胞拓扑响应、尾部 reshape VJP、Stage 3 conditioning VJP、Stage 4–7 weighted spherical average VJP、κ VJP、stockholder shell statistics VJP 和 Stage 3–7 固定分支链式 VJP 均已回归。实现仍标记为 `chargemol_3_5_exact_candidate`。Python/JAX 引擎已完成 B1–B6 及后续多模型迁移评估：多极/径向矩、流式 ESP、12 分子模型阶梯、构象测试、独立参考库、v0 参数训练和 L0/L1/L2/L2+P 对照；JAX 回归 33 项、PySCF 回归 11 项通过。

## 当前能力

- Gaussian CUBE 读取、仿射网格积分和周期图像枚举。
- 非周期全电子 GTO WFX 解析、MO 密度网格评估和紧芯解析积分。
- 周期 VASP CHGCAR/AECCAR0/AECCAR2/POTCAR 解析与 PAW 核心密度校正。
- 可选 CUDA CSR 分区后端（FP64、确定性归约），CPU 仍为默认。
- CUDA 固定几何 stockholder VJP：与 CPU 一致的密度、profile 和 localized power 梯度。
- Chargemol 格式参考原子密度加载、分数电荷插值和核密度重建。
- Hirshfeld/stockholder 分区及 localized-power 分区。
- 固定几何 stockholder VJP：支持密度、原子壳 profile 和 localized power 的反向传播。
- 径向 QP/KKT 固定活动集 VJP：支持 reshape 密度与积分权重梯度，并通过 KKT oracle 和有限差分验证。
- 参考密度固定相邻节点插值 VJP：支持参考电荷、下节点和上节点梯度，并通过有限差分与电子数守恒验证。
- 参考电荷 stockholder 链式 VJP：组合参考插值与固定几何分区，支持密度、参考电荷和 localized power 的端到端梯度。
- CUDA 参考电荷 stockholder 链式 VJP：复用 CUDA 分区 VJP，在 host 端传播参考插值梯度。
- 尾部指数 reshape 固定分支 VJP：支持密度、积分权重和两类指数梯度，通过多活动集有限差分与随机压力测试。
- Stage 3 conditioning 固定分支 VJP：支持壳密度和、参考电荷、核心人口和价电子数梯度，并通过守恒与随机有限差分验证。
- Stage 4–7 weighted spherical average 固定拓扑 VJP：支持三类壳统计、slope 和体积元梯度，并通过恒等上游与随机有限差分验证。
- κ renormalization 固定更新分支 VJP：支持指数/floor/reset 分支的 profile、旧重标定、价电子人口和 slope 梯度。
- Stockholder shell statistics 固定几何 VJP：支持 population、壳密度和、加权密度和与加权点数上游，并通过 population-only 等价和随机有限差分验证。
- Stage 3–7 固定分支链式 VJP：组合 conditioning、QP、weighted average、尾部 reshape 与 κ，支持密度、初始 profile、参考电荷、核心人口、价电子数和尾部指数梯度。
- 坐标/晶胞有限差分拓扑响应：固定拓扑内计算中心差分，跨壳/cutoff/周期图像切换时显式标记不可微。
- DDEC6 七阶段候选主路径，输出净原子电荷、参考电荷、阶段 trace、径向密度和诊断。
- 径向单调 reshaping 的独立活动集 KKT oracle 与加权 PAVA 精确 QP 路径。
- `version`、`reference inspect`、`stockholder`、`ddec6`、`analyze --mode exact` CLI。
- 独立 Chargemol oracle 回归脚本。

尚未实现 SIESTA 解析器、Stage 1–2 与完整七阶段 DDEC6-AD、解析坐标/晶胞 VJP 和 C++ 的 Python/JAX 绑定；CUDA 后端仍为可选原型。

面向小分子电荷的可微引擎（Python/JAX，原子中心网格，支持 dq/dF、dq/dR、多极与径向矩）在 `python/densityforge/`；流式 ESP、12 分子模型阶梯、构象测试、独立参考库和参数训练结果见 [`docs/specs/atom_centered_engine.md`](docs/specs/atom_centered_engine.md) 与 [`docs/specs/learned_partition.md`](docs/specs/learned_partition.md)。v0 参数在 L1/L2/L2+P 上的迁移评估见 [`trained_model_ladder.md`](experiments/2026-12-24_atom_centered/results/trained_model_ladder.md)。

独立生成的原子参考密度位于 `reference/generated_atomic_densities/`，可用 `load_reference` 直接加载，不依赖 Chargemol 数据库。

Python 测试需分开运行 JAX 与 PySCF 环境，避免 PySCF 环境的 JAX CPU 编译问题：

```bash
cd python
JAX_PLATFORMS=cpu /path/to/jax-env/bin/python -m pytest -q \
  tests/test_radial.py tests/test_ddec6.py tests/test_multipoles.py \
  tests/test_generated_reference.py tests/test_training_helpers.py \
  tests/test_conformation_helpers.py tests/test_training_result.py \
  tests/test_trained_model_evaluation.py
/path/to/pyscf-env/bin/python -m pytest -q tests/test_pyscf.py tests/test_esp.py
```

复现训练参数的多模型迁移评估（需先准备 B2/B4 的 QM 与 ESP 缓存）：

```bash
/path/to/jax-env/bin/python \
  experiments/2026-12-24_atom_centered/evaluate_trained_models.py WORKDIR
```

## 构建与测试

需要 CMake 3.16+ 和 C++17 编译器。

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j2
ctest --test-dir build/release --output-on-failure
./build/release/densityforge version
```

Sanitizer 构建：

```bash
cmake -S . -B build/sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
cmake --build build/sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ./build/sanitize/tests/densityforge_tests
```

## 使用方法

参考原子密度库不随仓库分发。将 Chargemol 3.5 的 `atomic_densities` 目录放在本地，并通过 `--ref` 指定。

```bash
# 查看参考库
./build/release/densityforge reference inspect --path /path/to/atomic_densities

# 全电子 CUBE
./build/release/densityforge ddec6 total_density.cube \
  --ref /path/to/atomic_densities \
  --net-charge 0 \
  --output result.json

# 价电子 CUBE：显式给出每个原子的核电子数
./build/release/densityforge ddec6 valence_density.cube \
  --ref /path/to/atomic_densities \
  --periodic \
  --valence --core-electrons 2,0,0 \
  --output result.json

# 可选：使用式 (61) 的严格离散 QP monotonic reshape
./build/release/densityforge ddec6 total_density.cube \
  --ref /path/to/atomic_densities \
  --reshape qp \
  --output result_qp.json

# 非周期全电子 GTO WFX
./build/release/densityforge ddec6 input.wfx \
  --ref /path/to/atomic_densities \
  --grid-spacing 0.1 --grid-padding 6 --threads 8 \
  --output result_wfx.json

# VASP 目录：POTCAR + AECCAR2/AECCAR0（或 CHGCAR 回退）
./build/release/densityforge ddec6 /path/to/vasp_calculation \
  --ref /path/to/atomic_densities \
  --output result_vasp.json

# 可选 CUDA 后端
./build/cuda/densityforge ddec6 total_density.cube \
  --ref /path/to/atomic_densities --backend cuda \
  --output result_cuda.json

# stockholder 基线
./build/release/densityforge stockholder total_density.cube \
  --ref /path/to/atomic_densities \
  --output stockholder.json
```

JSON 输出使用原子单位：长度为 bohr，密度为 `e/bohr^3`，电荷为 e。DDEC6 输出包含：

- `atoms`：每个原子的 `population` 和 `charge`；
- `hirshfeld_charges`；
- `reference_charges_stage1` / `reference_charges_stage2`；
- `stage_traces`：阶段与 κ 内循环轨迹；
- `final_profiles` / `radial_density`：最终径向 profile，用于路径对照；
- `diagnostics`：收敛、电荷守恒、电子数、负密度截断和未覆盖密度等；
- `provenance`：算法、参考库摘要、精度、profile 名称和 `monotonic_reshape` 模式。

## Oracle 回归

先按 [`docs/M0_CHARGEMOL_ORACLE.md`](docs/M0_CHARGEMOL_ORACLE.md) 准备 Chargemol 3.5 oracle，然后运行：

```bash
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

当前 oracle 对照覆盖：

1. 官方 CP2K 水分子价密度 CUBE；
2. 中性 HF 合成密度；
3. `H3+` 合成密度；
4. 周期 NaCl 价电子合成密度；
5. 触发 κ 内循环的 `Na2+` 合成密度。

误差目标和实测值见 [`docs/CPP_DDEC6_STATUS.md`](docs/CPP_DDEC6_STATUS.md)。

## 仓库导航

- [`DDEC6_Reimplementation_Project_Design.md`](DDEC6_Reimplementation_Project_Design.md)：长期设计、R0/R1/R2 路线及 GPU/可微规划，不代表当前已实现功能。
- [`docs/README.md`](docs/README.md)：文档索引。
- [`docs/CPP_DDEC6_STATUS.md`](docs/CPP_DDEC6_STATUS.md)：当前 C++ 实现、测试结果和限制。
- [`docs/specs/ddec6_equation_map.md`](docs/specs/ddec6_equation_map.md)：函数到论文公式、原版模块和测试的映射。
- [`docs/specs/exact_profile.md`](docs/specs/exact_profile.md)：当前候选数值 profile 与待冻结项。
- [`docs/specs/reshaping_ab_results.md`](docs/specs/reshaping_ab_results.md)：兼容路径与 QP 路径的五案例 A/B 结果和主路径决策。
- [`docs/specs/numerical_invariance_results.md`](docs/specs/numerical_invariance_results.md)：晶胞复制、原点、加密、真空和低密度尾部回归结果。
- [`docs/specs/wfx_format.md`](docs/specs/wfx_format.md)：WFX 支持子集、密度积分和 ozone 回归结果。
- [`docs/specs/vasp_format.md`](docs/specs/vasp_format.md)：VASP/PAW 支持子集、核心校正和 NaCl 回归结果。
- [`docs/specs/cpu_baseline.md`](docs/specs/cpu_baseline.md)：CPU wall time、RSS、阶段耗时与优化次序。
- [`docs/specs/cuda_baseline.md`](docs/specs/cuda_baseline.md)：CUDA CSR 后端、数值对照与性能基线。
- [`docs/specs/differentiable_core.md`](docs/specs/differentiable_core.md)：固定几何 stockholder VJP 的数学边界、API 和验证。
- [`docs/specs/differentiable_reshaping.md`](docs/specs/differentiable_reshaping.md)：径向 QP/KKT 固定活动集 VJP 的数学边界、API 和验证。
- [`docs/specs/differentiable_reference.md`](docs/specs/differentiable_reference.md)：参考密度固定节点插值 VJP 的数学边界、API 和验证。
- [`docs/specs/differentiable_stockholder_reference.md`](docs/specs/differentiable_stockholder_reference.md)：参考电荷 stockholder 链式 VJP 的数学边界、API 和验证。
- [`docs/specs/differentiable_geometry_response.md`](docs/specs/differentiable_geometry_response.md)：坐标/晶胞有限差分拓扑响应与不可微边界标记。
- [`docs/specs/cuda_vjp.md`](docs/specs/cuda_vjp.md)：CUDA 固定几何 stockholder VJP 的确定性 kernel、API 和数值对照。
- [`docs/specs/differentiable_tail_reshape.md`](docs/specs/differentiable_tail_reshape.md)：尾部指数 reshape 固定分支隐式 VJP、四类梯度与多活动集回归。
- [`docs/specs/differentiable_conditioning.md`](docs/specs/differentiable_conditioning.md)：Stage 3 conditioning 固定分支 VJP、壳和/参考电荷/核心人口梯度与守恒验证。
- [`docs/specs/differentiable_weighted_average.md`](docs/specs/differentiable_weighted_average.md)：Stage 4–7 weighted spherical average/slope 固定拓扑 VJP 与随机有限差分验证。
- [`docs/specs/differentiable_kappa.md`](docs/specs/differentiable_kappa.md)：κ renormalization 指数/floor/reset 固定分支 VJP 与随机有限差分验证。
- [`docs/specs/differentiable_stockholder_statistics.md`](docs/specs/differentiable_stockholder_statistics.md)：Stockholder shell statistics 固定几何 VJP、population 等价与随机有限差分验证。
- [`docs/specs/differentiable_ddec6_chain.md`](docs/specs/differentiable_ddec6_chain.md)：Stage 3–7 固定分支链式 VJP、API、梯度边界与全分量有限差分验证。
- [`docs/specs/atom_centered_engine.md`](docs/specs/atom_centered_engine.md)：Python/JAX 新引擎、多极/ESP、构象测试、独立参考库与参数训练。
- [`docs/specs/learned_partition.md`](docs/specs/learned_partition.md)：可训练分区参数模型的数学定义、训练目标与导数边界。
- [`experiments/2026-12-24_atom_centered/results/training_params.md`](experiments/2026-12-24_atom_centered/results/training_params.md)：v0 训练参数、梯度检查、训练/留出集与 L0* 对照。
- [`experiments/2026-12-24_atom_centered/results/trained_model_ladder.md`](experiments/2026-12-24_atom_centered/results/trained_model_ladder.md)：v0 参数在 L0/L1/L2/L2+P 上的迁移评估、联合拟合控制与逐分子结果。
- [`docs/specs/exact_profile_gate.md`](docs/specs/exact_profile_gate.md)：严格 exact profile 冻结门槛评估。
- [`include/densityforge/`](include/densityforge/)：公共 C++ API。
- [`src/`](src/)：核心实现。
- [`tests/`](tests/)：单元测试。
- [`scripts/`](scripts/)：oracle 准备、构建和回归脚本。
- [`reference/generated_atomic_densities/`](reference/generated_atomic_densities/)：独立生成的球平均原子/离子参考密度与校验和。

## Acknowledgements

The development of DensityForge used large language models made available through StepThesis (阶跃科研助力计划), the research support program of StepFun (阶跃星辰).

## 许可与引用

Chargemol 仅作为独立测试 oracle；本仓库不 vendoring 其二进制、源码或参考数据库，也不逐行翻译原版实现。发布前仍需完成参考数据授权审计。使用 Chargemol 结果发表论文时须引用 DDEC6 原论文和 Chargemol 3.5。

仓库当前尚未确定最终发布许可证，不应将候选实现直接作为已发布软件再分发。
