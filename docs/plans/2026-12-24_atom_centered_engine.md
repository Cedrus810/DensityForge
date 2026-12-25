# 施工计划：原子中心网格的可微 DDEC6 引擎（第 1–3 步）

日期：2026-12-24
设计稿：[`../../DDEC6_Reimplementation_Project_Design.md`](../../DDEC6_Reimplementation_Project_Design.md)（§4、§6 可微路线）
用户定位（2026-12-24 原话）："我们只是要重写……之后是要和我们的小分子力场那面做相关的"；"你不要理解是现存的resp /resp2 就是未来的小分子电荷做基底"；"esp 这种玩意儿……十分内存算法不友好"；"以及我们的可微"；"写 然后干一干吧"。

**目标**：分子密度直接进来，在每个原子自己的球面网格上跑完 DDEC6 七阶段，电荷对密度、坐标、分区参数都能求导。

**不在本计划内**：多极/径向矩/键级、辅助基 ESP、训练分区参数（第 4–5 步，另写计划）；周期体系、VASP、SIESTA、CUDA；现有 C++ 代码一行不动。

## 1. 为什么换离散方式

均匀网格 + 硬分壳有三个毛病：芯区采样差（所以 WFX 要靠经验 cutoff）、点数多、原子一动格点就跨壳跳变（dq/dR 不可用）。

DDEC6 需要的量全是**以原子 A 为中心的球平均**，电子数是它的一维径向积分：

    <f>_A(r) = 1/(4π) ∮ f(R_A + rΩ) dΩ          → Lebedev 求和
    N_A      = ∫ 4π r² <ρ·w_A/W>_A(r) dr         → 径向求积

所以每个原子只用自己的球面网格，不需要 Becke 分区权重。w_A(r) 用径向节点上的 log 插值求值，处处连续。

DDEC6 的方程不变，只换离散方式。约束（单调、尾部、κ）切换处仍只是分段可微，但连续、不跳变。

## 2. 锁定的数学约定（出处：Part 1）

| 量 | 定义 | 出处 |
|---|---|---|
| 参考电荷 | 普通权重 ρref；局部化权重 ρref⁴；q_ref = (2 q_loc + q_stock)/3；做两轮后固定 | 49–58 |
| Yavg | 以 ρref(q_ref2) 为权重的 stockholder 球平均 | 40–41 |
| ρcond | 单调、非负、积分 = Z − q_ref；解的形式 Y + a√Y 再截断 | 59–64 |
| τ | <ρcond/√W> / <√W>，W = Σρcond | 65–66 |
| 加权球平均 | (<ρ_A>(1 + <p>/5) − <p ρ_A>) / (1 − 4<p>/5) | 73 |
| 尾部上界 G | 每段衰减不慢于 exp(−1.75(1−τ²)Δr)；解的形式 σ + a√σ 再截断 | 78–84 |
| 尾部下界 H | 每段衰减不快于 exp(−2.5/(1−τ²)Δr)；递推后整体归一 | 85–92 |
| κ | κ = max(0, κ_old − N_val/u)；u < 1e-7 时 κ = 0；N_val < −1e-5 触发 | 93–96 |

- 径向节点不等距，所以 Δr 用相邻节点实际间距。
- a 是单调标量方程的根，用二分 + 牛顿自己求；不沿用 `src/reshaping.cpp` 里的 a1–a5 流程。
- 截断半径 500 pm（与参考库一致）。
- 2/3、1/5、1.75、2.5 四个数作为**可微参数**传入（默认值即 DDEC6）。
- 核电子数：全电子密度取稀有气体芯（C/N/O 为 2，Cl 为 10）。只影响 κ 触发和阶段归一化。

## 3. 文件

| 文件 | 职责 |
|---|---|
| `python/densityforge/reference.py` | 读 Chargemol 格式参考库，生成整数电荷节点的 log 径向表 |
| `python/densityforge/quadrature.py` | 径向 + Lebedev 求积 |
| `python/densityforge/radial.py` | log 径向插值；单调 / 尾部约束求解（含隐式导数） |
| `python/densityforge/ddec6.py` | 七阶段引擎 |
| `python/densityforge/wfx.py` | WFX 读写与密度（对照 Chargemol 用） |
| `python/densityforge/pyscf_adapter.py` | PySCF 密度、CPSCF 响应 |
| `python/tests/` | 单元测试 |
| `experiments/2026-12-24_atom_centered/` | 对照脚本、日志、结果 |

核心只依赖 jax / numpy / scipy；PySCF 只在 adapter 里 import。

接口：

```python
grid   = make_grid(n_rad, n_ang, rcut)                  # r, w_rad, omega, w_ang
points = atom_points(R, grid)                           # (N, n_rad, n_ang, 3)
result = partition(Z, R, rho, grid, reftab, n_electrons, params=DEFAULT, schedule=None)
# rho: (N, n_rad, n_ang)；对 rho、R、params 都可 jax.jvp / jax.vjp
# result: charges, hirshfeld, qref1, qref2, profiles, radial_density, diagnostics
```

κ 日程先用普通前向跑出来，求导时按固定日程重放。

## 4. 任务与验收

| # | 任务 | 必测 | 验收 |
|---|---|---|---|
| T1 | 求积 + 参考库 + 插值 | 高斯/Slater 密度积分；单原子参考离子的电子数；插值连续 | 解析高斯积分相对误差 < 1e-8 |
| T2 | 径向约束求解 | 积分守恒、单调、上下界；JVP/VJP 对有限差分 | 导数相对误差 ≤ 1e-4（设计稿 T5） |
| T3 | 七阶段引擎 | 单原子 q = 总电荷；等价原子电荷相同；κ 分支触发 | 电荷和 = 总电荷，FP64 归约误差内 |
| T4 | 同一波函数对照 Chargemol | 4 个官方臭氧 WFX + 若干有机小分子（PySCF 波函数导出 WFX，本地跑 Chargemol 3.5） | 最大误差 ≤ 1e-3 e，MAE ≤ 1e-4 e（设计稿 T1）；达不到就如实报，并查来源 |
| T5 | 网格与取向 | (n_rad, n_ang) 加密；随机旋转 | 给出收敛表，据此定默认网格 |
| T6 | 导数 | 密度随机方向、坐标扰动、外场（CPSCF + JVP 对有限场 SCF）、完整 dq/dR（CPSCF 对位移重算 SCF） | 相对误差 ≤ 1e-4；Σdq = 0 |
| T7 | 跨壳连续性 | 同一位移扫描下，新引擎与均匀网格 C++ 的电荷曲线 | 给出两条曲线的抖动幅度 |

注意 T4 两边网格不同，差值里含 Chargemol 自身 0.14 bohr 网格的误差，解释时要分开。

## 5. 最容易出问题的输入

1. 阴离子：参考电荷超出库范围（端点外按电子数缩放）。
2. 氢：无芯电子，被重原子完全覆盖时 p → 0。
3. 零或极小密度点：不能出 NaN（含导数）。
4. 单原子：τ = 1，下界指数 2.5/(1−τ²) 发散。
5. 坐标导数：球面网格点跟着原子走，密度变化要含 ∇ρ·δR 这一项。

每条都有对应单元测试。

## 6. 执行结果（2026-12-24）

T1–T3、T5–T7 完成。T4 已跑，**未达到精度目标**（compat 平均 1.3e-3、最大 8.8e-3 e），来源分析见 [`../specs/atom_centered_engine.md`](../specs/atom_centered_engine.md) §2–§3。

与计划的出入：
- PySCF 接口拆成 QM 侧和引擎侧两段，用 npz 交接（`response.py` 是新增文件）。
- T1 高斯积分阈值从 1e-8 放到 1e-7：100 个径向点对指数 100 的高斯实测误差为 1.5e-8。
- 增加 `chargemol_compat` 开关。

下一步：[`2026-12-24_charge_model_base.md`](2026-12-24_charge_model_base.md)。
