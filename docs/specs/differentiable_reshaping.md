# 径向 QP reshape 固定活动集 VJP

日期：2026-12-24  
状态：**固定活动集径向 QP VJP 已实现并通过有限差分与 KKT oracle 回归。**

## 1. 前向问题

首版仅支持严格正密度 `d_k > 0`、严格正壳权 `w_k > 0`：

```math
\min_x \frac12\sum_k \frac{w_k}{d_k}(x_k-d_k)^2
```

约束为电子数守恒与径向单调衰减：

```math
\sum_k w_kx_k=\sum_k w_kd_k,\qquad x_k\ge x_{k+1}.
```

零密度、零权重、活动集切换和弱活动约束不在首版导数域内；现有前向 QP 对零值分支的确定性处理保持不变，但 VJP 首版明确拒绝这些输入。

## 2. 固定活动集 KKT 系统

令 `H_kk=w_k/d_k`，`C` 包含电子数等式行 `w` 以及所有满足 `x_k=x_{k+1}` 的活动单调行 `e_k-e_{k+1}`。固定活动集下：

```math
M z=b,\qquad
M=\begin{pmatrix}H&C^T\\C&0\end{pmatrix},\qquad
z=\begin{pmatrix}x\\\eta\end{pmatrix},\qquad
b=\begin{pmatrix}Hd\\\sum_k w_kd_k\\0\end{pmatrix}.
```

首版使用稠密部分主元线性求解，径向壳数量很小；不依赖 PAVA 的内部块结构来推导梯度。

## 3. VJP

给定上游密度梯度 `g_k=∂L/∂x_k`，求解伴随系统：

```math
M p=\begin{pmatrix}g\\0\end{pmatrix}.
```

记 `p_k` 为前 `n` 个 stationarity 伴随量，`p_eq` 为电子数等式伴随量，`eta_eq` 为前向 KKT 的电子数乘子。则：

```math
\frac{\partial L}{\partial d_k}
=p_k\frac{w_kx_k}{d_k^2}+p_{eq}w_k,
```

```math
\frac{\partial L}{\partial w_k}
=-p_k\left(\frac{x_k-d_k}{d_k}+\eta_{eq}\right)
-p_{eq}(x_k-d_k).
```

结果保留前向密度、密度梯度、权重梯度、活动约束数、KKT 残差和导数模式。有限差分只在活动集不变的邻域内比较。

## 4. C++ API

```cpp
#include "densityforge/reshaping.hpp"

auto result = densityforge::monotonic_decay_reshape_qp_vjp(
    density, integration_weight, upstream_density);
```

`upstream_density` 是标量目标对 reshape 输出密度的上游梯度。结果包含前向密度、密度梯度、积分权重梯度、活动单调约束数、KKT 残差和导数模式。

## 5. 验证结果

- `monotonic_qp_vjp_no_active_constraints`：`x=d`、密度梯度等于上游梯度、权重梯度为零。
- `monotonic_qp_vjp_active_set_finite_difference`：活动单调约束下，每个密度与权重分量均与独立中心差分一致。
- `monotonic_qp_vjp_electron_conservation`：上游梯度取积分权重时，密度梯度等于积分权重。
- `monotonic_qp_vjp_deterministic_oracle_and_finite_difference`：12 组确定性案例与现有活动集 KKT oracle 的前向密度、目标函数、活动约束数一致，并通过全分量有限差分。
- `monotonic_qp_vjp_rejects_weak_active_constraint`：相邻壳值相等但单调约束乘子为零时显式拒绝，避免把弱活动约束当成强活动约束。
- `monotonic_qp_vjp_rejects_invalid_inputs`：空输入、非正密度/权重、非有限上游和尺寸不匹配均被拒绝。

CPU、CUDA 和 ASan/UBSan 构建分别通过 `58/58`、`59/59`、`58/58` 个测试。
