# Stage 3 conditioning 固定分支 VJP

日期：2026-12-24  
状态：**已实现；固定分支有限差分、守恒、随机压力测试与 sanitizer 回归通过。**

## 1. 前向计算

该原语对应 DDEC6 Stage 3 中由 stockholder shell statistics 构造 conditioned reference density 的步骤。输入为每个原子、每个径向壳的密度和 `S_Ak`、点数 `N_Ak`、网格体积元 `v`、原子序数 `Z_A`、核心电子数 `e_A`、核心人口 `c_A`、参考电荷 `q_A`、价电子数 `n` 和电荷容差 `epsilon`。

```math
p_A=v\sum_k S_Ak,\qquad
V=\sum_A(p_A-c_A),\qquad
\eta=\frac{n}{V},
```

```math
T_A=\frac{Z_A-e_A-q_A}{\eta}+c_A.
```

当 `p_A>epsilon` 时执行固定活动缩放分支：

```math
a_A=\frac{T_A}{p_A},\qquad
x_{Ak}=\frac{S_{Ak}}{N_{Ak}}a_A,\qquad
y_{Ak}=\max(x_{Ak},0).
```

否则保留未缩放壳平均 `y_{Ak}=S_{Ak}/N_{Ak}`。空壳 `N_{Ak}=0` 输出零且不参与梯度。

## 2. 固定分支 VJP

给定上游 `g_{Ak}=∂L/∂y_{Ak}`，活动原子先反向下标钳制与缩放：

```math
\bar x_{Ak}=g_{Ak}\quad(x_{Ak}>0),\qquad
\bar x_{Ak}=0\quad(x_{Ak}<0),
```

```math
\bar S_{Ak}\mathrel{+}=\bar x_{Ak}\frac{a_A}{N_{Ak}},\qquad
\bar a_A\mathrel{+}=\bar x_{Ak}\frac{S_{Ak}}{N_{Ak}}.
```

随后传播目标、population 和归一化：

```math
\bar T_A\mathrel{+}=\frac{\bar a_A}{p_A},\qquad
\bar p_A\mathrel{+}=-\bar a_A\frac{T_A}{p_A^2},
```

```math
\bar q_A\mathrel{+}=-\frac{\bar T_A}{\eta},\qquad
\bar c_A\mathrel{+}=\bar T_A,\qquad
\bar\eta\mathrel{+}=-\bar T_A\frac{Z_A-e_A-q_A}{\eta^2}.
```

非活动原子直接传播 `bar S_Ak += g_Ak/N_Ak`。最后：

```math
\bar n=\frac{\bar\eta}{V},\qquad
\bar V=-\bar\eta\frac{n}{V^2},\qquad
\bar p_A\mathrel{+}=\bar V,\qquad
\bar c_A\mathrel{-}=\bar V,
```

```math
\bar S_{Ak}\mathrel{+}=v\bar p_A.
```

## 3. 结果与边界

结果包含前向 conditioned density、`S` 梯度、参考电荷梯度、核心人口梯度、价电子数梯度、归一化系数、活动缩放原子数、钳制壳数和导数模式。

首版明确拒绝：

- 尺寸不匹配、非有限输入、负体积元/价电子数/容差；
- 空壳携带非零密度和；
- `V` 接近零、归一化非有限；
- `p_A` 与 `epsilon` 弱活动；
- 活动缩放壳的 `x_Ak=0` 弱钳制；
- 非有限上游梯度。

原子序数和核心电子数是离散元数据，不作为可微变量。壳点数、几何、incidence 拓扑和 reshape 活动集固定。

## 4. 验证计划

- 活动/非活动原子混合案例的四类连续输入全分量中心差分；
- 全原子活动且参考电荷守恒时，总电子数上游梯度满足 `sum(dq)=0`，并对 `n` 和核心人口返回正确守恒导数；
- 负目标导致严格钳制、空壳、弱活动和非法输入回归；
- 与 DDEC6 Stage 3 前向公式逐项对照；
- Release、CUDA、ASan/UBSan 与文档链接检查。

## 5. 实现与验证结果

公共入口为 `condition_reference_density` 与 `condition_reference_density_vjp`，返回前向 conditioned density、shell sum、参考电荷、核心人口和价电子数梯度，以及归一化系数、活动缩放原子数、钳制壳数和 `fixed_branch_conditioning_vjp` 模式标记。

2026-12-24 验证结果：

- 活动/非活动原子混合案例：shell sum、参考电荷、核心人口和价电子数全分量中心差分通过；
- 全原子活动且总参考电荷等于体系总电荷时，电子数上游梯度恢复 shell sum 的体积元导数、参考电荷的 `-1/eta` 导数、核心人口零导数和价电子数 `-1/eta` 导数；
- 严格负目标钳制返回零梯度；弱活动、弱钳制、空壳非零和与非法输入明确拒绝；
- 1,000 组确定性随机输入：965 组进入固定分支导数域、35 组按规则拒绝；最大 shell sum/参考电荷/核心人口/价电子数误差分别为 `1.67e-8`、`1.28e-8`、`1.89e-8`、`9.36e-7`；
- Release/CUDA/ASan+UBSan 单元测试分别为 `78/78`、`86/86`、`78/78`；
- 官方 CP2K 水分子 Chargemol oracle 回归通过，最大 NAC 误差 `4.85e-7`。
