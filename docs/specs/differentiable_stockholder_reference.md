# 参考电荷 stockholder 链式 VJP

日期：2026-12-24  
状态：**CPU/CUDA 参考电荷 stockholder 链式 VJP 已实现并通过有限差分、守恒和跨后端回归。**

## 1. 数学边界

首版把单阶段 stockholder 分区的参考原子 profile 视为参考电荷 `r_A` 的固定相邻节点插值：

```math
w_{As}=(1-t_A)L_{As}+t_AU_{As},\qquad
t_A=\frac{r_A-r_{A,L}}{r_{A,U}-r_{A,L}}.
```

随后使用固定几何 stockholder 分区：

```math
p_{Ai}=\frac{w_{As}^{\alpha}}{W_i},\qquad
N_A=\sum_{i,s\in A,i}\rho_i p_{Ai}\,\Delta V.
```

可微变量为网格密度 `rho`、参考电荷 `r_A` 和 localized power `alpha`。几何、incidence 拓扑、参考库整数节点和 `oxidation_density` 内部构造均固定。

该模块只覆盖单阶段 stockholder，不包含七阶段 DDEC6 迭代、conditioning、radial reshape、κ 或坐标/晶胞响应。整数参考电荷、库端点和节点切换处明确拒绝。

## 2. 链式反向传播

给定上游 population 梯度 `g_A`，先调用固定几何 stockholder VJP，得到 `bar rho`、`bar w_As` 和 `bar alpha`。再对每个原子调用参考密度固定节点插值 VJP：

```math
\frac{\partial L}{\partial r_A}
=\sum_s \bar w_{As}\frac{U_{As}-L_{As}}{r_{A,U}-r_{A,L}}.
```

节点密度梯度不继续向 `oxidation_density` 内部传播；它们相对于固定的氧化态密度节点。

## 3. API 与诊断

API：

```cpp
auto result = densityforge::stockholder_reference_vjp(
    system, grid, geometry, reference, reference_charges,
    localized_power, denominator_tolerance, upstream_populations);
```

CUDA 版本复用同一参考插值语义，并将固定几何分区替换为 `partition_profiles_vjp_cuda`：

```cpp
auto gpu = densityforge::stockholder_reference_vjp_cuda(
    system, grid, geometry, reference, reference_charges,
    localized_power, denominator_tolerance, upstream_populations, workspace);

auto gpu_stateless = densityforge::stockholder_reference_vjp_cuda(
    system, grid, geometry, reference, reference_charges,
    localized_power, denominator_tolerance, upstream_populations);
```

CUDA 链式 VJP 返回与 CPU 相同的 `StockholderReferenceVjpResult` 字段，`derivative_mode` 为 `fixed_geometry_reference_stockholder_vjp_cuda`。参考插值本身仍在 host 上执行；CUDA 负责 profile 到 population 的固定几何 VJP。workspace 必须由同一 system/grid/geometry/nshells 创建。

结果包含前向 population、密度梯度、参考电荷梯度、localized power 梯度、profile 梯度、活动网格/incidence 计数，以及每个原子的插值分数和相邻节点电荷。

## 4. 验证结果

- `stockholder_reference_vjp_forward_and_metadata`：前向 population 与 `partition_profiles(reference_density_for_charge(...))` 一致，插值分数/相邻节点正确，profile 与 power 梯度等于直接 stockholder VJP。
- `stockholder_reference_vjp_finite_difference`：密度、每个参考电荷和 localized power 均与独立中心差分一致。
- `stockholder_reference_vjp_conservation_and_validation`：上游全为 1 时密度梯度满足总 population 守恒；整数节点、库端点、库外电荷和尺寸不匹配均被拒绝。
- `stockholder_reference_vjp_cuda_matches_cpu`：CUDA 链式 VJP 的 population、密度、参考电荷、localized power、profile 梯度和插值元数据与 CPU 一致，并验证 workspace 复用。
- `stockholder_reference_vjp_cuda_stateless_and_validation`：CUDA stateless API 与 CPU 一致；空 workspace 和整数参考电荷节点被拒绝。

额外 80 组确定性随机链式对照的最大绝对差：population `4.44e-16`、密度梯度 `5.55e-17`、profile 梯度 `1.42e-14`、power 梯度 `6.11e-16`、参考电荷梯度 `2.22e-16`。CPU、CUDA 和 ASan/UBSan 构建分别通过 `70/70`、`78/78`、`70/70` 个测试。
