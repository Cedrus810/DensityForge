# DDEC6 Stage 3–7 固定分支链式 VJP

日期：2026-12-24  
状态：**Stage 3–7 固定分支链式 VJP 已实现，并通过前向对照、全分量有限差分、守恒、sanitizer 与 CUDA 构建回归。**

## 1. 范围与调用边界

该原语组合已实现的 stockholder shell statistics、conditioning、严格径向 QP、weighted spherical average、尾部 reshape 和 κ VJP，覆盖固定几何、固定 incidence、固定壳点数、固定 reshape 活动集和固定 κ 更新日程下的 Stage 3–7 链式反传。

输入边界为 Stage 2 之后的 `initial_profiles` 与 `reference_charges`。两者在链内作为独立变量，不强制满足参考库插值关系；Stage 1–2、参考插值、tau/指数构造、坐标/晶胞和核心重建不在本原语内。`first_exp` 与 `second_exp` 作为固定输入，但其梯度由尾部 reshape 返回。

首版仅支持严格正密度、严格正壳权的 `ExactQp` monotonic reshape 与规则尾部 reshape 分支。零壳、空壳、恒等早退和弱活动分支明确拒绝。

## 2. 前向链

### 2.1 Stage 3

```math
C=\operatorname{partition}(P^0,\alpha=1),
```

```math
\Sigma=\operatorname{condition}(C.S,C.N,v,Z,e,c,q,n,\epsilon),
```

```math
P^3=\operatorname{QPReshape}(\Sigma,w),\qquad w_{Ak}=vN_{Ak}.
```

### 2.2 Stage 4–7

每次迭代固定执行：

```math
C^j=\operatorname{partition}(P^j,\alpha=1),
```

```math
Y^j,R^j=\operatorname{WeightedAverage}(C^j.S,C^j.T,C^j.P,C^j.N,v),
```

```math
p^{raw}_{j,A}=v\sum_k C^j.S_{Ak}-c_A,\qquad
\eta_j=\frac{n}{\sum_Ap^{raw}_{j,A}},\qquad
p_{j,A}=\eta_jp^{raw}_{j,A},
```

```math
q_{j,A}=Z_A-e_A-p_{j,A}.
```

κ 更新分支：

```math
P^{j+1},\rho'_j=\operatorname{Kappa}(P^j,\rho_j,p_j,R^j,\epsilon/100).
```

完成阶段分支：

```math
P^{j+1}=\operatorname{TailReshape}(Y^j,f,s,w).
```

`kappa_schedule` 的每一项对应一次迭代：`true` 表示 κ 更新，`false` 表示完成一个 partitioning stage。日程必须恰好包含四个 `false`，最后一项为最终完成阶段，且第一项必须为 `false`。

## 3. 标量目标与反向传播

目标为：

```math
L=\sum_Ag^q_Aq_{7,A}+\sum_{A,k}g^P_{Ak}P^{final}_{Ak}.
```

反向从最终阶段开始，按迭代逆序执行。

### 3.1 归一化伴随

给定 `bar p`：

```math
\bar\eta=\sum_A\bar p_Ap^{raw}_A,\qquad
\bar p^{raw}_A=\eta\bar p_A,
```

```math
\bar n\mathrel{+}=\frac{\bar\eta}{\sum_Ap^{raw}_A},\qquad
\bar p^{raw}_A\mathrel{+}=-\bar\eta\frac{n}{(\sum_Ap^{raw}_A)^2},
```

```math
\bar S_{Ak}\mathrel{+}=v\bar p^{raw}_A,\qquad
\bar c_A\mathrel{-}=\bar p^{raw}_A.
```

最终电荷上游贡献 `bar p_A=-g^q_A`。中间完成阶段的电荷不进入目标，只用于固定日程诊断。

### 3.2 κ 与尾部 reshape

κ 分支调用 `kappa_renormalization_vjp`，将 `bar P^{j+1}` 传播为 `bar P^j`、`bar rho_j`、`bar p_j` 与 `bar R_j`；`bar R_j` 进入 weighted average VJP。

完成且非最终分支调用 `tail_exponential_reshape_vjp`，产生 `bar Y^j`、`bar f`、`bar s`；`bar Y^j` 进入 weighted average VJP。最终完成阶段没有尾部 reshape，`g^P` 直接叠加到最终 partition 的 profile 上游。

### 3.3 Stockholder 与 Stage 3

每次迭代将归一化和 weighted average 的壳统计上游相加，调用 `partition_profiles_statistics_vjp`，积累密度梯度并得到 `bar P^j`。

Stage 3 最后调用：

1. `monotonic_decay_reshape_qp_vjp`：`bar P^3 -> bar Sigma`；
2. `condition_reference_density_vjp`：产生初始壳和、参考电荷、核心人口和价电子数梯度；
3. `partition_profiles_statistics_vjp`：产生 `initial_profiles` 与密度梯度。

## 4. 输出

结果包含最终电荷、population、最终 profile、最终径向密度、各完成阶段电荷与归一化诊断，以及以下梯度：

- 网格密度；
- 初始 profile；
- 参考电荷；
- 核心人口；
- 价电子数；
- 第一尾部指数；
- 第二尾部指数。

同时返回完成阶段数、κ 更新数和 `fixed_branch_ddec6_stage3_7_vjp` 模式标记。

## 4.1 公共 API

入口为 `include/densityforge/ddec6_vjp.hpp`：

```cpp
auto result = densityforge::ddec6_stage3_7_vjp(
    system, grid, geometry, initial_profiles, reference_charges,
    core_population, first_exp, second_exp, valence_electrons,
    charge_tolerance, denominator_tolerance, kappa_schedule,
    upstream_charges, upstream_final_profiles);
```

`kappa_schedule` 使用 `false` 表示完成一个 partitioning stage、`true` 表示执行一次 κ 更新。结果中的 `iterations` 按前向顺序保存每次迭代的 κ 标记、完成阶段、电荷、价电子人口、旧重标定系数和归一化诊断。梯度字段与第 4 节列出的一致；积分权重和体积元保持固定，不返回梯度。

## 5. 不可微边界

- 几何、incidence 顺序、壳点数、体积元和晶胞固定；
- 原子序数、核心电子数、容差和 κ 日程固定；
- Stage 1–2、参考库节点插值、tau/指数构造和核心重建不反传；
- QP/尾部 reshape 的活动集切换、零值/空壳、弱钳制和恒等早退拒绝；
- κ slope/floor 弱活动、指数溢出和日程不完整拒绝；
- 中间阶段电荷、旧电荷变化和终止判据不进入导数，只按固定日程执行。

## 6. 验证结果

- 无 κ 与两次 κ 日程的前向电荷、最终 profile 和径向密度，与独立组装路径在 `2e-13` 容差内逐项一致；
- 密度、初始 profile、参考电荷、核心人口、价电子数、两类尾部指数的全分量中心差分通过，断言容差为 `2e-7`；
- 最终电荷上游全为 1 时，总电荷对价电子数的导数为 `-1`，其余请求梯度为零；初始 profile 全局缩放的方向导数为零；
- 日程不完整、首项/末项为 κ、零密度、零 profile、空壳和非有限上游均被拒绝；
- Release `92/92`、CUDA 构建 `100/100`、ASan/UBSan `92/92` 通过；官方 CP2K 水分子 oracle 最大 NAC 误差保持 `4.85e-7`。
