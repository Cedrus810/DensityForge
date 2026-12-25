# 尾部指数 reshape 固定分支 VJP

日期：2026-12-24  
状态：**已实现；固定分支有限差分、守恒、随机压力测试与 sanitizer 回归通过。**

## 1. 前向计算

输入为严格正密度 `d_k`、严格正壳权 `w_k`，以及有限非负指数 `f_k`、`s_k`。首版仅覆盖规则根求解分支，拒绝恒等早退、括号失败、阈值边界和弱活动钳制。

第一阶段在固定钳制分支上求根 `a`：

```math
r_k=d_k+a\sqrt{d_k},
```

```math
r_0=\max(r_0,0),\qquad
r_k=\min(\max(r_k,0),r_{k-1}f_k),
```

```math
F(a,d,w,f)=\sum_k d_kw_k-\sum_k r_kw_k=0.
```

第二阶段施加过收缩下界：

```math
v_0=r_0,\qquad v_k=\max(r_k,v_{k-1}s_k).
```

最后按电子数归一化：

```math
I=\sum_k d_kw_k,\qquad J=\sum_k v_kw_k,\qquad y_k=\frac{I}{J}v_k.
```

## 2. 固定分支 VJP

给定上游密度梯度 `g_k=∂L/∂y_k`，先反向归一化：

```math
\bar v_k=\frac{I}{J}g_k-\frac{g^Tv\,I}{J^2}w_k,
```

```math
\bar I=\frac{g^Tv}{J},\qquad
\bar w_k=-\frac{g^Tv\,I}{J^2}v_k+\bar I d_k.
```

第二阶段下界按固定活动分支反向；活动时 `v_k=v_{k-1}s_k`，否则 `v_k=r_k`。由此得到 `bar r` 与 `bar s`。

根约束使用隐函数伴随。令 `lambda=-L_a/F_a`，则：

```math
\bar r_k \leftarrow \bar r_k-\lambda w_k,\qquad
\bar I \leftarrow \bar I+\lambda,
```

```math
\bar w_k \leftarrow \bar w_k+\lambda(d_k-r_k).
```

随后按第一阶段固定钳制分支反向 `r_k`，并将 `bar I` 传播回 `d` 与 `w`。`f` 的梯度来自活动上界 `r_k=r_{k-1}f_k`。

实现中保留归一化直接产生的 `direct_integral_adjoint`，权重梯度使用该值，而隐式根约束只更新后续密度反传使用的 `bar I`。这避免把根约束乘子误作用于 `I` 对权重的直接导数。

## 3. 结果与边界

结果包含前向密度、四个输入梯度、根系数、根残差、活动上界/下界计数和导数模式。以下情况明确拒绝或标记不可微：

- 非正密度/权重、非有限输入、负指数；
- 恒等早退、无括号、根残差过大或 `F_a` 接近零；
- 任意钳制分支 equality 或弱活动约束；
- 归一化阈值分支。

有限差分只在同一活动分支和同一根区间内比较。

## 4. API 与验证

公共入口为 `tail_exponential_reshape_vjp`，返回前向密度、密度/第一指数/第二指数/权重梯度、根系数、根残差、活动上下界计数和 `fixed_branch_tail_exponential_vjp` 模式标记。

2026-12-24 验证结果：

- 规则上界活动分支：四个输入的全分量中心差分通过；
- 3 个上界与 3 个下界同时活动的回归：四个输入的全分量中心差分通过；
- 总电子数上游梯度：密度梯度严格恢复为积分权重；
- 1,000 组确定性随机输入：936 组进入固定分支导数域，64 组按规则拒绝；最大密度/第一指数/第二指数/权重误差分别为 `2.40e-9`、`2.74e-9`、`2.77e-9`、`3.12e-9`；
- Release/CUDA/ASan+UBSan 单元测试分别为 `74/74`、`82/82`、`74/74`；
- 官方 CP2K 水分子 Chargemol oracle 回归通过，最大 NAC 误差 `4.85e-7`。
