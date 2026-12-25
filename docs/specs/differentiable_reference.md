# 参考密度插值固定节点 VJP

日期：2026-12-24  
状态：**固定相邻节点参考插值 VJP 已实现并通过有限差分与电子数守恒回归。**

## 1. 数学边界

首版把相邻整数参考电荷对应的两个氧化态密度视为固定节点输入：

```math
y_k=(1-t)L_k+tU_k,\qquad
t=\frac{q-q_L}{q_U-q_L},\qquad q_L<q<q_U.
```

可微变量为参考电荷 `q`、下节点密度 `L` 和上节点密度 `U`。节点电荷 `q_L/q_U` 固定。该模块不反向传播 `oxidation_density` 内部的 cusp 修正、单调包络、归一化或氧化态迭代；这些节点密度在调用前计算并视为常量。

整数电荷、库端点和活动节点切换处存在单侧导数，首版 VJP 明确拒绝，避免返回任意一侧导数。库外缩放分支也不在首版范围内。

## 2. 反向传播

给定上游密度梯度 `g_k=∂L/∂y_k`：

```math
\frac{\partial L}{\partial q}
=\sum_k g_k\frac{U_k-L_k}{q_U-q_L},
```

```math
\frac{\partial L}{\partial L_k}=(1-t)g_k,\qquad
\frac{\partial L}{\partial U_k}=t g_k.
```

结果保留前向插值密度、电荷梯度、两个节点密度梯度、插值分数和导数模式。

## 3. 不变式与验证

- 前向结果与现有 `reference_density_for_charge` 的相邻节点线性插值分支一致。
- 对 `q`、每个下节点分量和每个上节点分量进行独立中心差分。
- 上游取壳体积时，电荷梯度等于两节点电子数差除以电荷间距；本实现相邻节点间距为 1，因此归一化节点给出 `-1`。
- 上游取壳体积时，两个节点梯度之和的总和等于总体积。
- 拒绝空输入、尺寸不匹配、非有限值、负密度、非严格相邻节点和端点电荷。

## 4. C++ API

```cpp
#include "densityforge/reference.hpp"

auto primitive = densityforge::interpolate_reference_density_vjp(
    lower_density, upper_density, lower_charge, upper_charge, charge,
    upstream_density);

auto query = densityforge::reference_density_for_charge_vjp(
    reference, atomic_number, charge, upstream_density);
```

`interpolate_reference_density_vjp` 显式接收两个固定节点密度；`reference_density_for_charge_vjp` 按现有前向规则解析相邻整数节点、计算氧化态密度后调用原语。两者返回的节点梯度都是相对于氧化态密度节点，而不是原始参考库文件密度。

## 5. 验证结果

- `reference_interpolation_vjp_finite_difference`：电荷、下节点和上节点全分量与独立中心差分一致。
- `reference_interpolation_vjp_library_wrapper`：包装函数前向密度与 `reference_density_for_charge` 一致，节点梯度与解析式一致。
- `reference_interpolation_vjp_electron_conservation`：壳体积上游给出正确电子数积分、电荷梯度 `-1` 和节点梯度体积和。
- `reference_interpolation_vjp_rejects_invalid_inputs`：空输入、非相邻节点、端点、尺寸不匹配、整数节点和库外电荷均被拒绝。

CPU、CUDA 和 ASan/UBSan 构建分别通过 `62/62`、`63/63`、`62/62` 个测试。
