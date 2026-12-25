# Stockholder shell statistics 固定几何 VJP

日期：2026-12-24  
状态：**已实现；population 等价、随机有限差分、守恒与 sanitizer 回归通过。**

## 1. 前向计算

该原语扩展固定几何 stockholder VJP，使其同时接受 population 和三类 shell statistics 上游。对每条 incidence `i=(A,k,g)`：

```math
q_i=w_{Ak}^{\alpha},\qquad
D_g=\sum_{i:g_i=g}q_i,\qquad
f_i=\frac{q_i}{D_g}.
```

前向统计为：

```math
N_A=\sum_{i:A_i=A}v\rho_{g_i}f_i,
```

```math
S_{Ak}=\sum_{i:A_i=A,k_i=k}\rho_{g_i}f_i,\qquad
T_{Ak}=\sum_{i:A_i=A,k_i=k}\rho_{g_i}f_i^2,
```

```math
P_{Ak}=\sum_{i:A_i=A,k_i=k}f_i.
```

其中 `S` 是 `sum_density`，`T` 是 `sum_weighted_density`，`P` 是 `sum_weighted_points`；壳点数 `N^point_{Ak}` 是固定整数拓扑，不作为可微变量。

## 2. 固定分支 VJP

给定上游 `u^N_A`、`u^S_{Ak}`、`u^T_{Ak}`、`u^P_{Ak}`，定义每条 incidence 的局部伴随：

```math
A_i=vu^N_{A_i}+u^S_{A_i k_i},\qquad
B_i=u^T_{A_i k_i},\qquad
C_i=u^P_{A_i k_i},
```

```math
h_i=\rho_{g_i}(A_i+2B_if_i)+C_i.
```

密度梯度：

```math
\bar\rho_g\mathrel{+}=A_if_i+B_if_i^2.
```

分母伴随：

```math
\bar D_g=-\frac{1}{D_g}\sum_{i:g_i=g}h_if_i.
```

幂 profile 梯度：

```math
\bar q_i=\frac{h_i}{D_g}+\bar D_g.
```

最后传播回原 profile 和 localized power：

```math
\bar w_{Ak}\mathrel{+}=\bar q_i\,\alpha w_{Ak}^{\alpha-1},
```

```math
\bar\alpha\mathrel{+}=\bar q_i\,q_i\log w_{Ak}\quad(w_{Ak}>0).
```

## 3. 结果与边界

结果包含前向 population、完整 shell statistics、密度梯度、profile 梯度、localized power 梯度、活动网格/incidence 计数和导数模式。首版明确拒绝：

- 尺寸不匹配、非有限上游、非正 localized power 或负容差；
- 负或非有限 profile，以及 `alpha<1` 时零 profile 的奇异幂导数；
- incidence 网格或壳索引越界；
- 分母低于容差的活动分支切换。

几何、incidence 拓扑和壳点数固定。该原语是 Stage 3–7 链式 VJP 的连接件，不自行构建几何或决定 reshape/κ 活动集。

## 4. 验证计划

- population-only 上游与现有 `partition_profiles_vjp` 逐项一致；
- 随机 shell statistics 上游的密度、profile 和 localized power 全分量中心差分；
- population 守恒上游、重复 incidence、零权和未覆盖点回归；
- 非法尺寸、非有限上游和奇异零权幂导数回归；
- Release、CUDA、ASan/UBSan 与文档链接检查。

## 5. 实现与验证结果

公共入口为 `partition_profiles_statistics_vjp`，返回前向 population、完整 shell statistics、密度、profile 和 localized power 梯度，以及活动计数和 `fixed_geometry_stockholder_statistics_vjp` 模式标记。

2026-12-24 验证结果：

- population-only 上游与现有 `partition_profiles_vjp` 的密度、profile 和 power 梯度逐项一致；
- 随机 shell statistics 上游的密度、profile 和 localized power 全分量中心差分通过；
- 1,000 组确定性随机案例最大密度/profile/power 误差分别为 `1.30e-9`、`1.65e-9`、`1.11e-9`；
- population 守恒、重复 incidence、零权/未覆盖点和非法输入回归通过；
- Release/CUDA/ASan+UBSan 单元测试分别为 `87/87`、`95/95`、`87/87`；
- 官方 CP2K 水分子 Chargemol oracle 回归通过，最大 NAC 误差 `4.85e-7`。
