# 施工计划：小分子电荷模型的底座（第 4–5 步）

日期：2026-12-24　状态：B1–B6 及多模型迁移评估已完成（2026-12-25）
前置：[`2026-12-24_atom_centered_engine.md`](2026-12-24_atom_centered_engine.md)（已完成）、[`../specs/atom_centered_engine.md`](../specs/atom_centered_engine.md)
用户要求（2026-12-24 原话）："不要理解是现存的resp /resp2 就是未来的小分子电荷做基底"；"既然重构 就重构大的"；"esp 这种玩意儿……十分 内存算法不友好"；"以及 我们的可微"。

**目标**：从一次分区拿到电荷、多极、径向信息；用省内存的 ESP 评估定模型形式；最后用梯度训练分区参数，得到自己的电荷。

## 任务

### B1 多极与径向矩

已完成。实现位于 `python/densityforge/multipoles.py`；结果见 `results/multipoles.json` 与 `results/ozone_radial_moments.json`。

新文件 `python/densityforge/multipoles.py`。用 `Result.log_weight` 重建 p_A，在 A 自己的球面上积分（ρ_A = p_A ρ，d = r − R_A）：

    μ_A = −∫ d ρ_A        Q_A = −∫ (无迹二阶张量) ρ_A        <r^n>_A = ∫ |d|^n ρ_A , n = 2, 3, 4

接口：`multipoles(data, grid, table, ...) -> charges, dipoles (N,3), quadrupoles (N,5), radial_moments (N,3)`，对 ρ、R、params 可微。

验收：
1. **主判据，不依赖 Chargemol**：Σ_A (q_A R_A + μ_A) = QM 分子偶极（`mf.dip_moment`）。先量 100×302 与 400×590 的差，以这个差为容差。
2. Σ_A d(q_A R_A + μ_A)/dF = CPSCF 分子极化率。这同时检验 dq/dF 和 dμ/dF。
3. 对照 Chargemol：多极看 `experiments/2026-12-24_atom_centered/chargemol_runs/*/DDEC6_*.xyz`（分量顺序 Qxy, Qxz, Qyz, Q(x²−y²), Q(3z²−R²)，约定先用水核对）；径向矩看官方压缩包里 4 个臭氧的 `DDEC_atomic_R{squared,cubed,fourth}_moments.xyz`（我们自己跑的 12 个没有这项输出）。要用 `chargemol_compat=True` 比，差值照实报。

### B2 省内存 ESP

已完成。实现位于 `python/densityforge/esp.py` 与 `python/densityforge/pyscf_esp.py`；基准见 `results/esp_benchmark.md`。

不存“点 × AO × AO”。

1. 密度拟合：c = (P|Q)⁻¹ (Q|D)，辅助基用 def2-universal-jkfit。
2. 点 r_g 上的势：V(r_g) = Σ_A Z_A/|r_g − R_A| − Σ_P c_P ∫χ_P/|r_g − r'|（PySCF：`gto.intor_cross('int2c2e', auxmol, gto.fakemol_for_charges(...))`）。分块算，算完就丢。
3. 模型势对参数 x（每原子 1 个电荷 + 3 偶极 + 5 四极）是线性的：V_model = A x。只累加

       G = Σ_g a_g a_gᵀ    g = Σ_g a_g V_g    s = Σ_g V_g²

   之后任意 x 的误差是 xᵀG x − 2gᵀx + s，**再也不用回到格点**。50 个原子时 G 只有 450 × 450。
4. 电荷穿透（球对称部分）单独算：V_A(r) = (Z_A − N_A(<r))/r − 4π∫_r^∞ r'ρ_A(r')dr'，从 V_g 里先扣掉再累加，另存一套 G、g、s。

格点：1.4 / 1.6 / 1.8 / 2.0 倍 vdW 半径的球面（Merz–Kollman 常用取法），半径用 Bondi。

文件：`python/densityforge/pyscf_esp.py`（QM 侧，输出 G、g、s）、`python/densityforge/esp.py`（引擎侧，误差函数）。

验收：
1. 水、甲酰胺上，拟合势与 PySCF 精确积分（`int1e_grids`）逐点比，报误差；它必须明显小于 B3 里各级模型之间的差别，否则换更大的辅助基。
2. 二次型算出的误差与逐点直接算一致（FP64 舍入内）。
3. 报峰值内存和耗时。

### B3 模型阶梯（决定模型形式）

已完成。12 分子表见 `results/esp_model_ladder.md`。平均 RRMSE：L0 21.5%、L0* 15.2%、L1 14.8%、L2 11.9%、L2+P 4.7%。用户后续要求继续推进，B6 首版先训练点电荷分区参数。

12 个现有小分子，列出 ESP 相对均方根误差（RRMSE）：

| 级别 | 内容 |
|---|---|
| L0 | DDEC6 电荷 |
| L0* | 同一组格点上点电荷的最小二乘解（总电荷约束）——点电荷能达到的上限 |
| L1 / L2 | 电荷 + 偶极 / 再加四极 |
| L2+P | 再加电荷穿透 |

产出一张表给用户，**停下来等用户定模型形式**：只用点电荷、加离位点，还是上多极。

### B4 构象测试

已完成。乙二醇和 NMA 各 3 个二面角构象；联合拟合固定电荷 RRMSE 分别为 21.7% 和 26.3%。见 `results/conformations.md`。

柔性分子（如乙二醇、丙氨酸二肽、N-甲基乙酰胺）每个取一组构象，看每个原子电荷随构象的变化，以及“用平均电荷去描述所有构象”的 ESP 误差。这就是固定电荷力场的真实代价。

### B5 自己的参考离子库

已完成首版。`reference/generated_atomic_densities/` 包含 H/C/N/O/F/S/Cl 的 35 个 profile；B3LYP/aug-cc-pVTZ、266 点球平均、仅 q=-1 阴离子。12 分子换库电荷 MAE 平均 4.13e-3 e，L0 平均 RRMSE 21.34%。见 `results/reference_library_comparison.md`。

必须在 B6 之前做，否则换库后要重新训练。

- 用 PySCF 做球平均的自由原子/离子，格式与 `ReferenceTable` 一致，从生成脚本到数据全部可发布。
- 难点是阴离子：气相里二价阴离子不束缚电子，要选一种约束方式。先列方案给用户定。
- 验收：换库前后 12 个分子的电荷差、ESP 误差差各列一张表。

### B6 训练分区参数

已完成 v0。训练集 RRMSE `22.27% → 19.86%`，留出集 `28.21% → 27.04%`；L0* 为 `15.65% / 18.33%`。`spherical_weight` 到达上界 0.8，氯苯留出结果变差，详见 `results/training_params.md` 与 `docs/specs/learned_partition.md`。

实现位于 `experiments/2026-12-24_atom_centered/train_params.py`。训练集为 12 个基准分子中除水、氯苯、DMSO、硝基甲烷之外的 8 个，加乙二醇/NMA 构象集合；4 个基准分子留作测试。损失使用构象平均、等价原子平均后的电荷在所有构象 ESP 二次型上的归一化误差。默认 κ 分支固定用于求导，最终用新分支复算。

后续多模型迁移评估已完成：v0 的 L0 收益未均匀迁移到 L1/L2/L2+P，留出集 L1 变差；若选择 L2+P 作为力场接口，应直接用该目标重训。详见 `results/trained_model_ladder.md` 与 [`../specs/learned_partition.md`](../specs/learned_partition.md) §4.2。

- 参数：`Params` 的 5 个数（2/3、4、1/5、1.75、2.5）。
- 损失：对每个分子取构象平均电荷 q̄(θ)，等价原子再平均，用它在**所有构象**上的 ESP 二次型误差求和。精度和构象稳定性由同一个量体现，不需要人为配权重。
- 梯度：q̄ 经 `partition` 对 `Params` 反传，G、g、s 是常数。
- 必须留出没参与训练的分子；同时报 DDEC6 默认参数和 L0* 作两端对照。
- 改了参数就**不叫 DDEC6**，另起名字。

## 用户要定的事

| # | 事项 | 什么时候 |
|---|---|---|
| D1 | 训练用的 QM 级别和分子集（现有 B3LYP/def2-SVP 只为打通流程） | B6 前 |
| D2 | 模型形式 | B3 出表后 |
| D3 | 参考阴离子怎么约束 | B5 |

2026-12-25 用户要求继续推进，不再中间暂停。B6 首版采用现有 B3LYP/def2-SVP 分子集，模型形式先训练点电荷分区参数；B5 阴离子采用“仅 q=-1 + diffuse 基组”的明确约束。后续更换 QM 级别或模型形式需重新训练和评估。

B1 → B2 → B3 可以一口气做完，不需要用户介入。
