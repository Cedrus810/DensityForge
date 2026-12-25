# 可微核心首版规格

日期：2026-12-24  
状态：**固定几何 stockholder VJP；不是完整七阶段 DDEC6-AD。**

## 1. 数学边界

首版对固定 `System` 网格、参考 profile 数值、`PartitionGeometry` 和 incidence 拓扑定义：

```math
p_{Ai}=\frac{w_{As}^{\alpha}}{W_i},\qquad
W_i=\sum_B\sum_{s\in B,i}w_{Bs}^{\alpha},
```

```math
N_A=\sum_{i,s\in A,i}\rho_i p_{Ai}\,\Delta V,
\qquad q_A=Z_A-N_A.
```

可微变量为网格密度 `rho`、原子壳 profile `w` 和 localized power `alpha`。原子坐标、晶胞、cutoff、壳赋值及 incidence 拓扑不在首版导数内；改变这些输入必须重建几何，并重新检查活动集。

## 2. 反向传播

令 `x_{As}=w_{As}^{\alpha}`。给定上游 population 梯度 `g_A`，对每个分母有效的网格点：

```math
\bar\rho_i=\Delta V\sum_A g_Ap_{Ai},
```

```math
\bar x_{As}=\Delta V\rho_i
\left(\frac{g_A}{W_i}-\frac{\sum_Bg_Bp_{Bi}}{W_i}\right),
```

原始 profile 与 localized power 的梯度由链式法则得到：

```math
\frac{\partial w_{As}^{\alpha}}{\partial w_{As}}
=\alpha w_{As}^{\alpha-1},\qquad
\frac{\partial w_{As}^{\alpha}}{\partial\alpha}
=w_{As}^{\alpha}\log w_{As}.
```

同一 incidence 多次出现时按 FP64 固定顺序累加，与 CPU 前向顺序一致。分母不超过 tolerance 的点采用局部零导数；零 profile 的幂导数按连续延拓处理，非正幂或奇异幂次明确拒绝。

## 3. 不变式与诊断

- 上游全为 1（对总 population 求和）时，每个活动网格点满足 `sum_A(bar rho_i) = Delta V`。
- 分区对 profile 的整体缩放不变，因此所有 profile 梯度的总和应为零。
- localized power 梯度没有齐次性导致的零和约束，必须与有限差分比较。
- 有限差分只在活动集、壳赋值和零值分支不变的邻域内比较。
- 结果保留活动集计数、有效 incidence 数和导数模式 provenance。

## 4. 非目标

本文的 stockholder 首版不包含七阶段迭代、conditioning、尾部 reshape、κ 子问题或 Python/JAX 绑定。径向 QP/KKT 固定活动集 VJP、参考密度固定节点插值 VJP、CPU/CUDA 参考电荷 stockholder 链式 VJP、CUDA 固定几何 stockholder VJP 和 Stage 3–7 固定分支链式 VJP 已作为独立模块实现；坐标/晶胞当前仅提供有限差分拓扑响应诊断，不是解析 VJP。见 [`differentiable_reshaping.md`](differentiable_reshaping.md)、[`differentiable_reference.md`](differentiable_reference.md)、[`differentiable_stockholder_reference.md`](differentiable_stockholder_reference.md)、[`differentiable_geometry_response.md`](differentiable_geometry_response.md)、[`cuda_vjp.md`](cuda_vjp.md) 与 [`differentiable_ddec6_chain.md`](differentiable_ddec6_chain.md)。这些模块都不得宣称完整 DDEC6-AD 或严格 DDEC6-exact 导数。

## 5. C++ API

```cpp
#include "densityforge/stockholder.hpp"

auto result = densityforge::partition_profiles_vjp(
    system, grid, geometry, profiles,
    localized_power, denominator_tolerance, upstream_populations);
```

`upstream_populations` 是标量目标对每个原子 population 的上游梯度。若目标直接使用电荷 `q_A=Z_A-N_A`，传入的 population 上游梯度应为电荷上游梯度的相反数。结果包含前向 population、密度梯度、profile 梯度、localized power 梯度和活动集计数。

## 6. 验证结果

- `differentiable_vjp_finite_difference`：密度、每个 profile 壳和 localized power 均与独立中心差分一致。
- `differentiable_vjp_conservation_and_zero`：总 population 上游、profile 缩放不变性和零分母分支通过。
- `differentiable_vjp_power_one_zero_and_partial`：power=1 零 profile 单侧导数、power 导数和部分未覆盖网格通过。
- `differentiable_vjp_duplicates_and_validation`：重复 incidence 与非法输入通过。

CPU、CUDA 和 ASan/UBSan 构建分别通过 `52/52`、`53/53`、`52/52` 个测试。
