# DDEC6 方程与实现映射

更新日期：2026-12-24  
状态：**候选映射**。本文把当前 C++ 函数放到 DDEC6 论文流程中，但尚未完成 Part 1 ESI、Part 4 的 14 个 Lagrangian 和 2022 勘误的逐项核验。

标签说明：**已对照**表示至少一个 Chargemol 3.5 同输入案例通过；**待映射**表示实现存在，但论文/ESI 对应关系或最优性仍未完全证明。

## 1. 基础定义

对原子 \(A\)、周期像 \(L\) 和网格点 \(\mathbf r\)：

\[
W(\mathbf r)=\sum_{A,L}w_A(r_{A,L}),\qquad
p_{A,L}(\mathbf r)=\frac{w_A(r_{A,L})}{W(\mathbf r)}.
\]

\[
\rho_{A,L}(\mathbf r)=p_{A,L}(\mathbf r)\rho(\mathbf r),\qquad
N_A=\sum_L\int_\Omega \rho_{A,L}(\mathbf r)\,d\mathbf r,\qquad
q_A=Z_A-N_A.
\]

当前实现保留以下不变量：

- 每个已覆盖网格点满足 \(\sum_{A,L}p_{A,L}=1\)，诊断为 `max_fraction_sum_error`；
- 分区人口之和按目标价电子数归一化；
- 最终电荷之和等于体系净电荷；
- 周期像作为独立 incidence 累加，然后归并到主晶胞原子。

## 2. 函数映射表

| 当前代码 | 数学角色 | 论文/资料线索 | 测试或 oracle | 状态 |
|---|---|---|---|---|
| `read_cube` | 输入 \(\rho(\mathbf r)\)、\(R_A\)、网格和单位 | Part 1 输入定义；CUBE 格式 | `cube_reader_synthetic`、`cube_reader_rejects_short_density` | 已实现 |
| `load_chargemol_reference` | 构造 \(w_A(r;q)\) 参考库 | Part 1/2 与参考密度数据说明 | `reference_loader_synthetic`、`reference inspect` | 已实现，数据语义待映射 |
| `prepare_profile` | 径向 profile 单调化、cusp/第一壳修正、电子数归一化 | Part 1 ESI 与 Chargemol profile 规则 | `reference_loader_synthetic` | 待 ESI 映射 |
| `oxidation_density` | 整数参考离子密度构造 | Part 1 Stage 1–2 参考离子说明 | `reference_charge_interpolation` | 待映射 |
| `reference_density_for_charge` | 分数参考电荷插值 | Part 1 Eqs. 49–58 附近参考离子流程 | `reference_fractional_charge_electron_count`、oracle | 已对照 |
| `periodic_image_shifts` | 枚举 \(L\) | Part 1 周期分区定义 | `geometry_periodic_images_match_brute_force_skew_cell`、`geometry_partial_pbc_keeps_nonperiodic_axis_fixed`、`stockholder_periodic_multiple_images` | 已测试 |
| `build_partition_geometry` | 网格点到原子/径向壳 incidence | Part 1 径向离散与 ESI | stockholder/DDEC6 全部数值测试 | 待 ESI 映射 |
| `partition_profiles` | 计算 \(W\)、\(p_A\)、\(\rho_A\)、人口和壳统计 | Part 1 基础定义 | `stockholder_single_atom`、`stockholder_two_identical_atoms` | 已对照/测试 |
| `stockholder_partition` | 独立 stockholder/Hirshfeld 基线 | Part 1 Stage 1 | `stockholder_*` 系列 | 已实现 |
| `ddec6_partition` Stage 1–2 | 普通与 localized 分区，组合参考电荷 | Part 1 Eqs. 49–58 | 水分子、HF、H3+ oracle | 已对照 |
| `ddec6_partition` conditioning | 由参考离子分区构造 \(Y_A(r)\) | Part 1 Eqs. 59–64 | 水分子和合成案例 | 待逐式映射 |
| `monotonic_decay_reshape` | Chargemol 兼容的单调衰减与积分恢复 | Part 1 Eqs. 59–64 与 ESI 径向子问题 | `monotonic_reshape_preserves_integral_and_decay`、`chargemol_monotonic_reshape_is_feasible_against_qp_oracle` | 已对照；不是离散 QP 精确解 |
| `monotonic_decay_reshape_qp` | 式 (61) 离散 QP 的加权 PAVA 精确解 | Part 1 Eq. 61–64 | `monotonic_qp_reshape_matches_active_set_oracle`、`monotonic_qp_reshape_matches_oracle_across_deterministic_cases` | 已通过独立 KKT oracle |
| `ddec6_partition` tau | 计算 conditioning 参数 \(\tau_A(r)\) | Part 1 Eq. 66 | 水分子和合成案例 | 已对照轨迹，待逐式映射 |
| weighted spherical average | 组合普通平均、\(p_A\) 平均和 \((1-p_A)\rho_A\) 平均 | Part 1 Eqs. 73–75 | 全部 DDEC6 oracle | 已对照，待逐式映射 |
| `tail_exponential_reshape` | 施加过弥散/过收缩尾部约束 | Part 1 Eq. 78 与后续式子、ESI | `tail_reshape_preserves_integral_and_bounds` | 待 ESI 映射 |
| κ update block | 非负价电子人口约束 | Part 1 Stage 5–7；Part 4 并行实现 | `ddec6_kappa_cycle_preserves_nonnegative_valence_population`、`cation_na2_kappa` | 已对照一个分支 |
| `reconstruct_core_density` | 价密度到全电子密度的空间核重建 | Part 4 密度修正规程、Chargemol 核 profile | `core_reconstruction_synthetic`、NaCl/Na2+/水分子 oracle | 已对照，待逐式映射 |
| CLI JSON diagnostics | 阶段、收敛、守恒和 provenance | Part 4 输出与诊断思想 | `validate_cpp_ddec6*.py/sh` | 已实现 |

## 3. Stage 1–2：参考电荷

Part 1 Eqs. (49–58) 描述普通 stockholder 与 localized 参考权重，以及第二阶段参考离子构造。当前实现：

\[
q_A^{\mathrm{ref}}=
\frac{2q_A^{\mathrm{localized}}+q_A^{\mathrm{stockholder}}}{3},
\qquad w_A^{\mathrm{localized}}=w_A^4.
\]

Stage 1 保存 `hirshfeld_charges` 和 `reference_charges_stage1`；Stage 2 保存 `reference_charges_stage2`。Stage 2 结束后参考电荷固定，不再随最终 \(q_A\) 更新。

**待核验**：局部化权重幂、两类分区的核电子扣除顺序、归一化顺序与 ESI 的逐式对应。

## 4. Stage 3：conditioning 与径向 reshaping

当前 conditioning 先对 Stage 2 参考离子做普通 stockholder 分区，按径向壳求平均，再按目标人口缩放。DDEC6 主路径随后调用 `monotonic_decay_reshape`，在非负、单调衰减约束下恢复积分。

Part 1 Eqs. (59–64) 与 ESI 是权威定义。当前一维根求解器满足：

- 密度非负；
- 径向单调不增；
- reshape 前后积分一致；
- 记录积分残差和迭代次数。

这些性质**不等于已经证明该离散解是原文变分问题的最优解**。本轮已建立独立活动集 KKT oracle，并新增 `monotonic_decay_reshape_qp`：对正密度、正壳权的离散 Eq. (61)，先用加权 PAVA 求单调投影，再用标量恢复电子数。该路径与 oracle 的活动集解、目标函数和积分残差一致。

兼容路径仍与 QP 最优解存在差异。例如输入 `density={1,3,2,0.5}`、`weight={1,2,1,1}` 时，兼容路径目标值约 `1.42243`，QP 最优值约 `0.973171`。五案例 A/B 已量化 NAC/trace 影响：QP 路径在 `Na2+ κ` 案例中消除 10 次 κ 更新并偏移 NAC `2.35e-3 e`。因此默认继续使用 Chargemol 兼容路径，QP 仅通过 `--reshape qp` 显式启用。详见 [`reshaping_ab_results.md`](reshaping_ab_results.md)。

## 5. Stage 4–7：weighted spherical average

对同一原子和径向 shell，令 \(p_A=w_A/W\)，shell 平均记为 \(\langle\cdot\rangle_r\)。Part 1 Eqs. (73–75) 可等价写为：

\[
\omega_A(\mathbf r)=1-p_A(\mathbf r)+\frac15\langle p_A\rangle_r,
\qquad
\rho_A^{\mathrm{wavg}}(r)=
\frac{\langle\omega_A\rho_A\rangle_r}{\langle\omega_A\rangle_r}.
\]

当前 `partition_profiles` 保存四个独立 accumulator：

- `sum_density`；
- `sum_weighted_density`；
- `sum_weighted_points`；
- `sum_points`。

`ddec6_partition` 将它们组合为 weighted spherical average。该实现不能替换为简单算术平均。

**待核验**：空 shell 的权重、shell 边界点归属、积分权重与点数平均的组合方式。

## 6. 尾部约束

Part 1 Eq. (78) 及后续式子约束过于弥散或过于收缩的径向尾部。当前实现使用两类指数界：

- `first_exp`：由 `tau`、`scalefactor` 和埋藏尾部指数范围计算；
- `second_exp`：第二指数界；
- `tail_exponential_reshape`：依次施加下界并恢复积分。

`scalefactor = nshells / cutoff_bohr`，长度单位为 bohr。

**待核验**：各指数的精确分段条件、边界 shell、tau 接近 0/1 的行为，以及 ESI 中三个 reshaping 子问题的顺序。

## 7. κ 与非负价电子约束

Stage 5 起显式处理：

\[
N_A-N_A^{\mathrm{core}}\ge 0.
\]

当前规则：

1. 任一价电子人口小于 `-charge_tolerance` 时触发 κ；
2. `update_kappa` 一旦为真会保持；
3. 当 `max(max_change, old_change) < charge_tolerance` 时关闭 κ；
4. 更新按原子的非重叠斜率做指数 renormalization；
5. κ 更新不增加 `completed_steps`，只有完成一个阶段才增加。

`cation_na2_kappa` 已验证 10 次 κ 更新和 17 条 trace，与 Chargemol 轨迹一致。

**待核验**：真实分子和周期体系中的阈值、斜率退化、最大 renormalization 及终止顺序。

## 8. Part 4 的 14 个 Lagrangian

Part 4 Table 2 将 14 个 Lagrangian 编入七个 charge partitioning steps。记 \(F^{(i)}\) 为第 \(i\) 个 stockholder Lagrangian，\(h^I\) 为 conditioned reference density 的单调/积分 reshaping，\(h^{II}\) 为防止尾部过弥散，\(h^{III}\) 为防止尾部过收缩。

| # | Part 4 符号 | 所属 Stage | 当前代码路径 | 诊断/测试 | 覆盖状态 |
|---|---|---|---|---|---|
| 1 | \(F^{(1)}\) | 1 | `ddec6_partition` stage 1：普通与 localized `partition_profiles`，得到 Hirshfeld 与 `q_ref1` | `reference_charges_stage1`、`hirshfeld_charges`；水分子/HF/H3+ oracle | 已对照 |
| 2 | \(F^{(2)}\) | 2 | `ddec6_partition` stage 2：用 `q_ref1` 构造参考离子并固定 `q_ref2` | `reference_charges_stage2`；水分子/HF/H3+ oracle | 已对照 |
| 3 | \(F^{(3)}\) | 3 | `partition_profiles` 使用 Stage 2 参考离子，计算 conditioning 壳统计与人口 | `conditioning_normalization`、Stage 3 trace | 已实现，离散细节待 ESI 审计 |
| 4 | \(h^I\) | 3 | `monotonic_decay_reshape`（兼容路径）；`monotonic_decay_reshape_qp`（严格离散 QP 路径） | `reshaping_iterations`；QP/KKT 对照测试 | 兼容路径已对照；QP 路径已验证 |
| 5 | \(F^{(4)}\) | 4 | 第 4 次 `partition_profiles(partial_density)`，计算 stockholder 人口与 weighted spherical average | `max_charge_change`、`normalization`；全部 DDEC6 oracle | 已对照 |
| 6 | \(h^{II}\) | 4 | `tail_exponential_reshape` 的第一指数界（过弥散） | Stage 4 trace；`tail_reshape_preserves_integral_and_bounds` | 已实现，待 ESI 逐式映射 |
| 7 | \(h^{III}\) | 4 | `tail_exponential_reshape` 的第二指数界（过收缩） | Stage 4 trace；`tail_reshape_preserves_integral_and_bounds` | 已实现，待 ESI 逐式映射 |
| 8 | \(F^{(5)}\) | 5 | 完成 Stage 4 后的下一次 `partition_profiles`；启用 κ 约束 | `update_kappa`、`minimum_valence_population`；`cation_na2_kappa` | 已对照一个 κ 分支 |
| 9 | \(h^{II}\) | 5 | `tail_exponential_reshape` 第一指数界 | Stage 5 trace | 已实现，待 ESI 逐式映射 |
| 10 | \(h^{III}\) | 5 | `tail_exponential_reshape` 第二指数界 | Stage 5 trace | 已实现，待 ESI 逐式映射 |
| 11 | \(F^{(6)}\) | 6 | 完成 Stage 5 后的下一次 `partition_profiles`；继续 κ 约束 | Stage 6 trace | 已实现，真实 κ 案例待补 |
| 12 | \(h^{II}\) | 6 | `tail_exponential_reshape` 第一指数界 | Stage 6 trace | 已实现，待 ESI 逐式映射 |
| 13 | \(h^{III}\) | 6 | `tail_exponential_reshape` 第二指数界 | Stage 6 trace | 已实现，待 ESI 逐式映射 |
| 14 | \(F^{(7)}\) | 7 | 最后一次 `partition_profiles`，输出 NAC/人口；不再做尾部 reshape | `completed_steps=7`、`converged=1`；全部 DDEC6 oracle | 已对照 |

当前 `ddec6_partition` 主路径仍调用 Chargemol 兼容的 `monotonic_decay_reshape`，因此 profile 保持 `chargemol_3_5_exact_candidate`。新增 `monotonic_decay_reshape_qp` 是式 (61) 在正密度、正壳权离散化下的精确解，但尚未切换到 DDEC6 主路径；切换前需要量化其对 Chargemol NAC 的影响。

## 9. 2022 勘误

2022 Part 1 勘误将 Eq. 25 修正为：

\[
\sum_{A,L}\delta\rho_{A,L}(\vec r_A)=\delta\rho(\vec r)=0.
\]

该式约束固定电子数扰动下原子密度变分之和为零。当前实现通过人口归一化和电荷守恒诊断间接近似该不变量，但尚未实现变分或导数测试，因此不能宣称已经验证 Eq. 25 的导数语义。

## 10. 测试 ID 索引

| 测试 ID | 覆盖内容 |
|---|---|
| `cube_reader_synthetic` | CUBE header、网格、原子和密度读取 |
| `cube_reader_rejects_short_density` | 密度长度不足时拒绝 |
| `geometry_inverse_roundtrip` | 矩阵求逆 |
| `geometry_singular_inverse` | 奇异晶胞拒绝 |
| `grid_integral` | 仿射网格积分 |
| `reference_loader_synthetic` | 参考文件解析和 profile 预处理 |
| `core_reconstruction_synthetic` | 核密度重建与人口 |
| `reference_charge_interpolation` | 整数参考离子构造 |
| `reference_fractional_charge_electron_count` | 分数电荷电子数 |
| `stockholder_single_atom` | 单原子人口和电荷 |
| `stockholder_two_identical_atoms` | 等价原子对称性 |
| `stockholder_rejects_inconsistent_reference_radial_grid` | stockholder 公共径向网格校验 |
| `stockholder_periodic_multiple_images` | 周期多像 |
| `stockholder_skew_cell_matches_brute_force_image_weights` | 非正交晶胞逐点暴力分区 |
| `geometry_periodic_images_match_brute_force_skew_cell` | 非正交晶胞周期图像枚举 |
| `geometry_partial_pbc_keeps_nonperiodic_axis_fixed` | 部分 PBC |
| `geometry_periodic_cutoff_is_strict` | cutoff 边界语义 |
| `stockholder_rejects_uncovered_density` | 未覆盖密度错误策略 |
| `stockholder_accepts_small_negative_density_integral` | 小幅负密度容差 |
| `stockholder_normalizes_uncovered_density` | 未覆盖密度归一化 |
| `stockholder_normalizes_to_target_electrons` | 目标电子数归一化 |
| `stockholder_localized_power_changes_partition` | localized 权重 |
| `monotonic_reshape_preserves_integral_and_decay` | 单调 reshape |
| `monotonic_qp_reshape_matches_active_set_oracle` | 加权 PAVA 与活动集 KKT oracle 对照 |
| `monotonic_qp_reshape_matches_oracle_across_deterministic_cases` | 多组确定性 QP/oracle 对照 |
| `monotonic_qp_reshape_rejects_nonpositive_inputs` | QP 输入域校验 |
| `chargemol_monotonic_reshape_is_feasible_against_qp_oracle` | 兼容路径可行性与 QP 最优值下界 |
| `tail_reshape_preserves_integral_and_bounds` | 尾部 reshape |
| `ddec6_single_atom_completes_seven_stages` | 七阶段完成 |
| `ddec6_rejects_too_few_iterations` | 迭代下限 |
| `ddec6_rejects_invalid_charge_tolerance` | 容差校验 |
| `ddec6_rejects_nonpositive_valence_count` | 价电子数校验 |
| `ddec6_rejects_zero_density` | 全零密度拒绝 |
| `ddec6_rejects_inconsistent_reference_radial_grid` | 公共径向网格校验 |
| `ddec6_charged_single_atom_conserves_charge_without_radial_output` | 电荷守恒和关闭径向输出 |
| `ddec6_kappa_cycle_preserves_nonnegative_valence_population` | κ 内循环 |
| `ddec6_clamps_negative_density_before_partition` | 负密度截断 |
| `official_cp2k_water` | Chargemol 官方 CP2K 水分子回归 |
| `synthetic_*` | HF、H3+、NaCl、Na2+ 合成回归 |

## 11. 完成标准

只有满足以下条件，才能把本文件状态改为“已冻结”：

1. [ ] 每个核心函数都有论文/ESI/勘误出处；
2. [x] 14 个 Lagrangian 与当前阶段/函数建立完整映射；
3. [x] 径向 QP/KKT oracle 通过；
4. [ ] 分子、离子、周期、非正交晶胞和 κ 分支均有回归；
5. [ ] 所有容差、边界和修正规则写入 [`exact_profile.md`](exact_profile.md)；
6. [ ] oracle 误差按输入域分类报告，而不是只给一个全局最大值。
