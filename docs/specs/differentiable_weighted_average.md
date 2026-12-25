# Stage 4–7 weighted spherical average 固定拓扑 VJP

日期：2026-12-24  
状态：**已实现；固定拓扑有限差分、恒等上游、随机压力测试与 sanitizer 回归通过。**

## 1. 前向计算

该原语对应 DDEC6 Stage 4–7 每个原子、每个径向壳的 weighted spherical average 与 κ 更新所用 slope。输入为壳统计：

- `D_Ak = sum_density`；
- `W_Ak = sum_weighted_density`；
- `P_Ak = sum_weighted_points`；
- `N_Ak = sum_points`，作为固定整数拓扑；
- 网格体积元 `v`。

当 `N_Ak>0` 时：

```math
S_{Ak}=\frac{D_{Ak}}{N_{Ak}},
```

```math
A_{Ak}=D_{Ak}-W_{Ak}+0.2P_{Ak}S_{Ak},\qquad
B_{Ak}=N_{Ak}-0.8P_{Ak},
```

```math
Y_{Ak}=\frac{A_{Ak}}{B_{Ak}}.
```

每个原子的 slope 为：

```math
R_A=v\sum_{k:N_{Ak}>0}(D_{Ak}-W_{Ak}).
```

空壳 `N_Ak=0` 的 `Y_Ak` 和对 slope 的贡献均为零；为避免隐藏未定义状态，空壳必须携带零统计值。

## 2. 固定拓扑 VJP

给定上游 `g_Ak=∂L/∂Y_Ak` 和 `h_A=∂L/∂R_A`，非空壳先反向加权平均：

```math
\bar A_{Ak}=\frac{g_{Ak}}{B_{Ak}},\qquad
\bar B_{Ak}=-g_{Ak}\frac{Y_{Ak}}{B_{Ak}},
```

```math
\bar D_{Ak}\mathrel{+}=\bar A_{Ak}\left(1+0.2\frac{P_{Ak}}{N_{Ak}}\right),
```

```math
\bar W_{Ak}\mathrel{+}=-\bar A_{Ak},
```

```math
\bar P_{Ak}\mathrel{+}=0.2\bar A_{Ak}\frac{D_{Ak}}{N_{Ak}}-0.8\bar B_{Ak}.
```

随后传播 slope：

```math
\bar D_{Ak}\mathrel{+}=h_Av,\qquad
\bar W_{Ak}\mathrel{-}=h_Av,\qquad
\bar v\mathrel{+}=h_A\sum_k(D_{Ak}-W_{Ak}).
```

`N_Ak` 是离散壳点数，不作为可微变量。

## 3. 结果与边界

结果包含前向 `Y`、slope、三类壳统计梯度、体积元梯度、非空/空壳计数和导数模式。首版明确拒绝：

- 尺寸不匹配、非有限输入、非正体积元；
- 空壳携带非零统计；
- `P_Ak<0` 或 `P_Ak>N_Ak`；
- 分母 `B_Ak` 接近零；
- 非有限上游梯度。

该原语不反向传播壳点数、incidence 拓扑、κ 活动分支或终止判据；这些量在调用前固定。κ 子问题可在取得 `R_A` 梯度后按固定更新分支另行组合。

## 4. 验证计划

- 随机壳统计的 `D`、`W`、`P`、体积元和 slope 上游全分量中心差分；
- 与 DDEC6 Stage 4–7 当前公式逐项对照；
- 空壳、非法统计、弱分母和非法输入回归；
- 加权平均恒等上游 `g=B` 的解析梯度核对；
- Release、CUDA、ASan/UBSan 与文档链接检查。

## 5. 实现与验证结果

公共入口为 `weighted_spherical_average` 与 `weighted_spherical_average_vjp`，返回前向加权平均、slope、三类壳统计梯度、体积元梯度、空壳计数和 `fixed_topology_weighted_spherical_average_vjp` 模式标记。

2026-12-24 验证结果：

- 前向公式和 slope 与 DDEC6 Stage 4–7 当前实现逐项一致；
- `D`、`W`、`P`、体积元和 slope 上游全分量中心差分通过；
- 上游 `g=B` 的解析恒等梯度通过；
- 1,000 组确定性随机输入全部进入固定拓扑导数域；最大密度/加权密度/加权点/体积元误差分别为 `4.06e-9`、`5.87e-9`、`2.75e-9`、`1.80e-9`；
- 空壳、非法统计、越界加权点和非有限上游回归通过；
- Release/CUDA/ASan+UBSan 单元测试分别为 `81/81`、`89/89`、`81/81`；
- 官方 CP2K 水分子 Chargemol oracle 回归通过，最大 NAC 误差 `4.85e-7`。
