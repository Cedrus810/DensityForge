# CUDA stockholder VJP

日期：2026-12-24  
状态：**CUDA 固定几何 stockholder VJP 已实现并通过 CPU/CUDA 回归。**

## 1. 范围

首版 CUDA VJP 与 CPU `partition_profiles_vjp` 使用相同数学定义和输入域：

- 固定 `System`、`DensityGrid`、`PartitionGeometry` 和 incidence 拓扑；
- 可微变量为密度、atom-shell profile 和 localized power；
- 主科学归约使用 FP64 确定性顺序，不使用 FP64 atomic；
- 仅活动计数和标量诊断使用整数/FP64 atomic。

不包含参考电荷插值、七阶段 DDEC6、坐标/晶胞响应或 CUDA 自动微分框架。

## 2. API

```cpp
auto result = densityforge::partition_profiles_vjp_cuda(
    system, grid, geometry, profiles, localized_power,
    denominator_tolerance, upstream_populations, workspace);

auto stateless = densityforge::partition_profiles_vjp_cuda(
    system, grid, geometry, profiles, localized_power,
    denominator_tolerance, upstream_populations);
```

返回 `ProfilePartitionVjpResult`，字段与 CPU 一致，`derivative_mode` 为 `fixed_geometry_stockholder_vjp_cuda`。

## 3. 确定性 kernel 布局

1. `build_vjp_grid_kernel`：每个网格点按 grid CSR 固定顺序计算分母、上游 fraction 和 `S_i`，同时按相同顺序累加密度梯度。
2. `vjp_shell_kernel`：每个 atom-shell 按 shell CSR 固定顺序累加 profile 梯度。
3. `vjp_atom_kernel`：每个原子按原始 incidence 顺序计算 population、localized power 梯度和活动 incidence 数。
4. `power_gradient_reduce_kernel`：单线程按原子顺序归约 localized power 梯度。

grid CSR 保持 atom-major incidence 顺序；shell CSR 保持同一 atom-shell 内原始顺序；atom kernel 保持原子内原始顺序。localized power 梯度使用逐原子部分和，再按原子顺序归约，因此结合顺序与 CPU 的全局 incidence 累加不完全相同，但保持确定性；Host/device `pow`/`log` 的末位差异通过 FP64 容差吸收。

## 4. Workspace 扩展

在现有 `CudaPartitionWorkspace` 中复用：

- `rho`、powered profiles、grid/shell CSR、denominator、population 和 events。

新增 device buffer：

- 原始 profile（用于幂导数与 `log(w)`）；
- 上游 population；
- 上游 fraction 和 `S_i`；
- 密度梯度、profile 梯度；
- 每原子 power 梯度、标量 power 梯度；
- 活动网格点和活动 incidence 计数；
- atom incidence offsets，用于按 CPU 原始顺序归约。

## 5. 校验与诊断

- 输入校验与 CPU VJP 一致：尺寸、有限值、非负 profile、正 localized power、非负 tolerance、零 profile 奇异幂次。
- workspace 必须匹配 system/grid/nshells。
- 结果包含 population、密度梯度、profile 梯度、power 梯度和活动计数。
- 测试比较 CPU/CUDA 所有分量，并覆盖 power=1、power=4、零 profile、未覆盖点和重复 incidence。

## 6. 验证结果

- `cuda_vjp_matches_cpu_fp64`：population、密度、profile、power 梯度和活动计数与 CPU 一致，并验证同一 workspace 二次调用。
- `cuda_vjp_power_one_zero_and_uncovered`：power=1、零 profile、未覆盖点和重复 incidence 与 CPU 一致。
- `cuda_vjp_rejects_invalid_inputs`：空 workspace、奇异零 profile 幂次和非有限上游被拒绝。
- `cuda_vjp_empty_geometry`：零 incidence 时所有梯度为零。
- `cuda_vjp_deterministic_cases`：12 组确定性案例覆盖 power=1/1.7/4、零 profile、负密度和重复 incidence。

额外 120 组确定性随机压力对照的最大绝对差：population `8.88e-16`、密度梯度 `1.11e-16`、profile 梯度 `2.66e-15`、power 梯度 `2.22e-16`。CPU/CUDA/sanitizer 测试分别为 `70/70`、`76/76`、`70/70`。

## 7. 性能边界

首版优先正确性和确定性，不承诺端到端加速。每个 VJP 调用需要上传 profile/upstream 并下载完整梯度；后续可增加 pinned memory、异步拷贝和复用梯度缓冲。Nsight Compute 仍受 `ERR_NVGPUCTRPERM` 限制。
