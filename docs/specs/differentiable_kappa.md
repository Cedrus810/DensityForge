# κ renormalization 固定更新分支 VJP

日期：2026-12-24  
状态：**已实现；固定更新分支有限差分、随机压力测试与 sanitizer 回归通过。**

## 1. 前向计算

该原语对应 DDEC6 Stage 5–7 κ 内循环中每个原子的 profile 重标定。输入为原子壳 profile `x_Ak`、旧重标定系数 `r_A`、价电子人口 `p_A`、slope `s_A` 和非重叠容差 `epsilon`。

当 `s_A>epsilon` 时计算指数候选：

```math
c_A=r_A\exp(-p_A/s_A),\qquad r'_A=\max(1,c_A).
```

否则重置 `r'_A=1`。输出 profile 为：

```math
y_{Ak}=\frac{x_{Ak}}{r_A}r'_A.
```

## 2. 固定分支 VJP

给定 profile 上游 `g_Ak=∂L/∂y_Ak` 和新重标定系数上游 `h_A=∂L/∂r'_A`，定义：

```math
\bar r'_A=h_A+\sum_k g_{Ak}\frac{x_{Ak}}{r_A}.
```

### 2.1 指数活动分支

当 `s_A>epsilon` 且 `c_A>1` 时，`r'_A=c_A`：

```math
y_{Ak}=x_{Ak}\exp(-p_A/s_A),
```

```math
\bar x_{Ak}=g_{Ak}\frac{r'_A}{r_A},\qquad
\bar r_A\mathrel{+}=h_A\frac{r'_A}{r_A},
```

```math
\bar p_A\mathrel{+}=-\bar r'_A\frac{r'_A}{s_A},\qquad
\bar s_A\mathrel{+}=\bar r'_A\frac{r'_Ap_A}{s_A^2}.
```

### 2.2 常数重标定分支

当 `s_A<=epsilon` 或 `c_A<1` 时，`r'_A=1`：

```math
y_{Ak}=\frac{x_{Ak}}{r_A},\qquad
\bar x_{Ak}=\frac{g_{Ak}}{r_A},\qquad
\bar r_A\mathrel{+}=-\sum_k g_{Ak}\frac{x_{Ak}}{r_A^2}.
```

该分支不向 `p_A` 或 `s_A` 传播梯度。

## 3. 结果与边界

结果包含前向 profile、新重标定系数、profile/旧重标定/价电子人口/slope 梯度、指数活动/floor/reset 计数和导数模式。首版明确拒绝：

- 尺寸不匹配、非有限输入、非正旧重标定系数、负容差；
- `s_A` 与 `epsilon` 弱活动；
- 指数候选 `c_A` 与 1 弱活动；
- 指数溢出或输出非有限；
- 非有限上游梯度。

壳数、原子拓扑和 κ 活动/终止判据在调用前固定。该原语只覆盖一次重标定更新，不自行决定是否进入 κ 内循环。

## 4. 验证计划

- 指数活动、floor 和 reset 三类分支的 profile/旧重标定/人口/slope 全分量中心差分；
- 新重标定系数上游 `h` 的有限差分；
- 前向公式与 DDEC6 κ 更新逐项对照；
- 弱活动、指数溢出和非法输入回归；
- Release、CUDA、ASan/UBSan 与文档链接检查。

## 5. 实现与验证结果

公共入口为 `kappa_renormalization` 与 `kappa_renormalization_vjp`，返回前向 profile、新重标定系数、profile/旧重标定/价电子人口/slope 梯度、指数/floor/reset 计数和 `fixed_branch_kappa_renormalization_vjp` 模式标记。

2026-12-24 验证结果：

- 指数活动、floor、reset 三类分支的前向公式与 DDEC6 κ 更新逐项一致；
- profile、旧重标定、价电子人口、slope 和新重标定上游的全分量中心差分通过；
- 1,000 组确定性随机输入全部进入固定分支导数域；最大相对 profile/旧重标定/人口/slope 误差分别为 `2.71e-9`、`2.59e-8`、`2.09e-9`、`1.19e-8`；
- 弱 slope、弱 floor、指数溢出和非法输入回归通过；
- Release/CUDA/ASan+UBSan 单元测试分别为 `83/83`、`91/91`、`83/83`；
- 官方 CP2K 水分子 Chargemol oracle 回归通过，最大 NAC 误差 `4.85e-7`。
