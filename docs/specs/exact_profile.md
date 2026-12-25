# DDEC6 候选数值 profile

更新日期：2026-12-24  
Profile 名称：`chargemol_3_5_exact_candidate`  
状态：**已实现并由有限案例对照；尚未冻结为严格 DDEC6-exact。**

本文记录当前 C++ 代码实际采用的数值语义。与论文或 ESI 尚未逐项核对的条目明确标为“待映射”，不能把 Chargemol 对照通过理解为所有边界条件已经证明。

## 1. 单位与输入

| 项目 | 当前语义 | 证据 |
|---|---|---|
| 长度 | bohr | `DensityGrid`、`System` 和 JSON provenance |
| 密度 | `e/bohr^3` | CUBE reader 与 JSON output |
| 电荷 | e | `PartitionResult` |
| 积分权重 | `abs(det(grid_vectors))` | `read_cube`、`DensityGrid::validate` |
| 网格点 | `origin + i*a + j*b + k*c` | `DensityGrid::point` |
| CUBE 原子坐标 | 直接按 bohr 读取 | Gaussian CUBE 约定 |
| 净电荷 | CLI `--net-charge`，默认 0 | `CubeReadOptions` |
| 周期边界 | CLI `--periodic` 开启三维 PBC，并由网格向量推晶胞 | `load_cube_with_core` |
| 部分 PBC | API 支持 `pbc[3]`，CLI 暂未暴露 | `System::pbc` |

CUBE reader 当前只处理单密度文件；`--valence` 时必须显式提供 `--core-electrons`。它不读取 CUBE 原子行中的 formal charge 来推断体系净电荷。

## 2. 参考原子密度

当前只支持 Chargemol 3.5 格式目录，不内置或再分发数据。

| 项目 | 当前值/行为 | 状态 |
|---|---|---|
| 默认截断半径 | 500 pm | 已对照 |
| 默认径向壳数 | 100 | 已对照 |
| 文件名筛选 | `c2_*.txt` 与 `core_*.txt`，仅接受 cutoff/nshell 匹配项 | 已实现 |
| 径向壳体积 | `4*pi/3 * (k^3-(k-1)^3) * dr^3` | 已实现，待论文映射 |
| 壳宽 | `cutoff_bohr / nshells` | 已实现 |
| profile 预处理 | 外层向内做单调包络，第一壳补足电子数，最后整体归一化 | 已实现，待 ESI 映射 |
| 电荷范围 | 使用库中实际整数电荷节点 | 已实现 |
| 整数电荷 | 通过 `oxidation_density` 构造 | 已实现，待映射 |
| 分数电荷 | 相邻整数电荷密度线性插值 | 已对照 |
| 超出电荷范围 | 取最近端点并按电子数比例缩放 | 已实现，待映射 |
| 参考库摘要 | 文件名和原始文本的 FNV-1a 64 | 已实现；不是加密认证 |

`ReferenceLibrary::weight` 与 `reference_density_for_charge` 是两条独立查询路径。当前 DDEC6 主路径使用后者；后续应增加交叉一致性测试，避免两者在边界电荷处漂移。

## 3. 几何与径向 bin

完整的网格、空壳、低密度和 PBC 规则见 [`grid_and_pbc.md`](grid_and_pbc.md)；参考库格式与预处理见 [`refdb_format.md`](refdb_format.md)。

| 项目 | 当前语义 | 状态 |
|---|---|---|
| 壳索引 | `ceil(radius / shell_width + 1e-10)`，内部转为 1-based shell | 已实现 |
| 截断 | 仅保留 `1 <= shell <= nshells` 的 incidence | 已实现 |
| 非周期 | 只枚举零位移 | 已测试 |
| 周期 | 枚举所有满足 `norm(delta-shift) < cutoff` 的晶胞像 | 已实现 |
| 非正交晶胞 | 用 `fractional = delta * inverse(cell)` 和逆矩阵列范数 bound | 已实现，暴力枚举回归通过 |
| 部分 PBC | 非周期轴固定图像索引为 0 | API 已实现，回归通过 |
| 空壳 | `sigma=0`、`tau=1`、weighted average=0 | 已按 Chargemol 源码核对 |
| 低密度 | 只按参考分母判断覆盖，不因低 rho 丢点 | 已按 Chargemol 源码核对 |
| 同一网格点多像 | 每个像作为独立 incidence 累加 | 已测试 |
| 空壳 | 保留 0 密度和 0 点数 | 已实现 |
| 未覆盖密度 | 记录积分和点数；DDEC6 路径随后按目标价电子数归一化 | 已实现，兼容性待审计 |

## 4. Stockholder 与 Stage 1–2

| 项目 | 当前语义 | 状态 |
|---|---|---|
| 权重 | `w_A(r)`；localized 使用 `w_A(r)^4` | 已对照 |
| 分母 | `W(r) = sum_A w_A(r)`，周期像分别累加 | 已测试 |
| 分区 | `rho_A = rho * w_A / W` | 已测试 |
| 分母阈值 | stockholder `1e-10`；DDEC6 Stage 1–2 `1e-10` | 已实现 |
| 局部化组合 | `q_ref = (2*q_localized + q_stockholder)/3` | 已对照 |
| Stage 1 输出 | `hirshfeld_charges`、`reference_charges_stage1` | 已对照 |
| Stage 2 输出 | `reference_charges_stage2`，之后参考电荷固定 | 已对照 |
| 归一化 | 将两类分区人口分别缩放到 `nvalence` | 已对照 |
| 价电子数 | `sum(Z) - sum(n_core) - total_charge` | 已测试 |

stockholder 与 DDEC6 主路径都要求所有原子参考 profile 使用相同的壳数和截断半径；不一致时显式报错。

## 5. Conditioning、reshaping 与 Stage 3

| 项目 | 当前语义 | 状态 |
|---|---|---|
| conditioning 输入 | Stage 2 参考离子 profile 的 stockholder 分区 | 已实现 |
| 壳平均 | `sum_density / sum_points` | 已实现，待公式映射 |
| 人口目标 | `(Z - n_core - q_ref)/conditioning_normalization + core_population` | 已实现，待公式映射 |
| Chargemol 兼容 monotonic reshape | 在单调非负约束下用一维根求解恢复积分 | 已对照；不是离散 QP 精确解 |
| 严格 monotonic QP reshape | 加权 PAVA 单调投影 + 电子数归一化；支持零权壳和零密度壳的确定性处理 | 已通过独立 KKT oracle；`--reshape qp` 可选，非默认 |
| reshape 容差 | `1e-10` | 已实现 |
| 最大括号/迭代 | 各 50 次 | 已实现 |
| tau | `sum(partial_density/sqrt(W)) / sum(sqrt(W))` | 已实现，待 Eq. 66 映射 |
| 埋藏尾部指数范围 | `1.75` 到 `2.5` | 已实现，待 Eq. 78+ 映射 |
| Stage 3 trace | `conditioning_normalization`、`reshaping_iterations` | 已实现 |

当前 `monotonic_decay_reshape` 是 Chargemol 兼容默认路径。它恢复积分并施加单调约束，但目标函数高于式 (61) 离散 QP 的最优值。`monotonic_decay_reshape_qp` 是严格 QP 可选路径：正密度/正壳权案例与活动集 KKT oracle 一致；零权壳取内侧活跃壳值、尾部置零，零密度正权壳强制为零。五案例 A/B 显示 QP 路径会在 `Na2+ κ` 案例中消除 κ 分支并偏移 NAC `2.35e-3 e`，因此默认不切换。详见 [`reshaping_ab_results.md`](reshaping_ab_results.md)。

## 6. Stage 4–7、尾部约束与 κ

| 项目 | 当前语义 | 状态 |
|---|---|---|
| weighted spherical average | `(sum_density - sum_weighted_density + 0.2*sum_weighted_points*spherical) / (sum_points - 0.8*sum_weighted_points)` | 已实现，待 Eq. 73–75 核对 |
| 普通球平均 | `sum_density / sum_points` | 已实现 |
| 人口积分 | `sum_density * volume_element` | 已实现 |
| 尾部 reshape | 先施加第一指数下界，再施加第二指数下界，最后恢复积分 | 已实现，待 ESI 映射 |
| 七阶段完成条件 | `completed_steps == 7` | 已对照 |
| κ 触发 | 任一价电子人口小于 `-charge_tolerance` | 已对照 |
| κ 保持 | 一旦触发，保持到 `max(max_change, old_change) < charge_tolerance` | 已对照 |
| κ 更新 | 按非重叠斜率做指数 renormalization | 已对照一个合成案例 |
| κ 非重叠容差 | `charge_tolerance / (10 * 10)` | 已实现 |
| 默认电荷容差 | `1e-5` | 已对照 |
| 默认最大迭代 | 500，且必须 `>= 7` | 已实现 |
| 未收敛 | 不伪装成成功；`converged=0`、保留 `completed_steps` | 已实现 |

Stage 5–7 的额外 κ cycles 意味着 trace 数可以大于 7。`cation_na2_kappa` 当前预期为 10 次 κ 更新和 17 条 trace。

## 7. 负密度与核密度重建

| 项目 | 当前语义 | 状态 |
|---|---|---|
| 负密度 | DDEC6 主路径在分区前截断为 0，并记录原积分和点数 | 已对照 |
| 记录字段 | `input_negative_density_integral`、`clamped_negative_density_points` | 已对照 |
| 价密度重建 | 用 `core_*` profile 构造空间核密度，再通过 stockholder-like 迭代分配 | 已对照 |
| 核密度 cap | 每网格点最多 30 e，即 `30 / volume_element` | 已实现，待原版映射 |
| 重建收敛 | 人口变化 `< 1e-5`，至少 6 轮，最多 200 轮 | 已实现 |
| 修正阶段 | 最多 40 轮，使每原子核人口逼近 `n_core` | 已实现 |
| 重建后表示 | `DensityKind::Reconstructed`、`reconstructed-all-electron` | 已实现 |

负密度截断是当前兼容 profile 的显式行为，不是对所有 QM 程序输出质量的通用修复。大幅负密度应在上游诊断，而不是静默接受。

## 8. 输出与诊断

DDEC6 JSON 当前包含：

- 原子电荷和价电子人口；
- Hirshfeld 电荷；
- Stage 1/2 参考电荷；
- 每次分区/κ 更新的 trace；
- `nvalence`、`core_electrons`、`integrated_electrons`；
- `completed_steps`、`converged`、`valence_iterations`、`kappa_updates`；
- `charge_sum`、`valence_population_sum`、`minimum_valence_population`；
- 负密度和未覆盖密度诊断；
- 参考库摘要、精度和 profile provenance。

当前 `final_profiles` 存在于 C++ result 中，但 CLI JSON 尚未导出。径向密度只有在 `compute_radial=true` 时写入 `PartitionResult`。

## 9. 冻结前必须完成

1. [x] 将 Stage 1–7 编组映射到 Part 4 的 14 个 Lagrangian，并记录 2022 勘误；Part 1 ESI 的逐式边界审计仍需完成。
2. [x] 用独立 QP/KKT oracle 验证严格 monotonic QP reshape 的最优性；兼容路径与 QP 最优解的差异已记录。
3. 审计未覆盖密度、低密度尾部、空壳和 `r=0` 的原版语义。
4. [x] 增加非正交晶胞、部分 PBC、小晶胞多像和截断边界测试；多晶胞复制不变性仍需补充。
5. 增加真实分子与周期案例的 κ 分支覆盖。
6. 确认参考数据、核电子元数据和修正规则的授权及可再分发边界。
7. 统一 `ReferenceLibrary::weight` 与 `reference_density_for_charge` 的边界行为。

完成以上项目后，才可将 profile 名称升级为严格 DDEC6-exact，并给出明确的输入域和容差声明。
