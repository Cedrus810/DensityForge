# 原子中心网格的可微 DDEC6 引擎

日期：2026-12-25
代码：`python/densityforge/`　计划：[`../plans/2026-12-24_atom_centered_engine.md`](../plans/2026-12-24_atom_centered_engine.md)　实验：`experiments/2026-12-24_atom_centered/`

定位：未来小分子电荷模型的底座（非周期、全电子）。现有 C++ 均匀网格代码未改动，继续作为 Chargemol 等价实现。

## 1. 做法

- DDEC6 用到的量都是以原子为中心的球平均，所以每个原子只用自己的球面网格（径向 r = rcut·x²，x 等距；角向 Lebedev），不需要 Becke 权重。默认 100×302，截断 500 pm。
- w_A(r) 在径向节点上做 log 三次 Hermite 插值，没有分壳跳变。
- 约束求解：∫min(Y + a√Y, 前一节点·衰减) 对 a 是凹的分段线性函数，从 a = 0 做牛顿迭代单调收敛；导数由隐函数定理给出。
- 尾部界 h(r) 在相邻节点间用梯形积分。只取端点会让第 4–7 阶段随径向间距一阶收敛（臭氧阳离子 100 点时差 6e-3 e）。
- 2/3、4、1/5、1.75、2.5 五个常数是可微参数 `Params`，默认即 DDEC6。
- QM 侧（`pyscf_adapter.py`，只用 PySCF/NumPy）输出球面网格上的密度和一阶响应密度；引擎侧（`response.py`，JAX）做分区和求导。两侧用 npz 交接，可以在不同环境里跑。

```python
# QM 环境
data = pyscf_adapter.sample(mf, make_grid(), field=True, nuclear=True); np.savez("mol.npz", **data)
# JAX 环境
table = load_reference(REFDB, data["Z"], grid)
result, schedule = response.charges(data, grid, table)
_, dq_dF = response.field_derivative(data, grid, table)     # (N, 3)
_, dq_dR = response.nuclear_derivative(data, grid, table)   # (N, N, 3)
```

## 2. 两种模式：论文式与 Chargemol 实际行为不同

论文第 3.4 节要求每个阶段依次施加尾部上界（式 80–84）和下界（式 85–92）。
Chargemol 3.5 等价的 C++ 实现（`src/reshaping.cpp`，上界缺口 < 1e-10 e 时提前返回）在**上界不起作用时跳过下界**。加入这条规则后，壳方案对臭氧阳离子从 0.4665 变为 0.4826，官方值 0.4827。

这是硬开关。甲铵、硝基甲烷里触发它的超界量只有约 1e-7 e，而对单个原子翻转一次，最终电荷最多变 0.047 e（硝基甲烷的 N，`switch_margin.py`）。

- `chargemol_compat=False`（默认）：按论文，两个界都做，电荷随几何连续。
- `chargemol_compat=True`：重现跳过规则，只用于对照。判据取 1e-5 e（DDEC6 自身的电荷容差），因为 1e-10 e 低于求积误差。

未查阅 Fortran 源码确认；依据是 C++ 与 Chargemol 的既有对照（3.8e-7 e）加上本次数值复现。

## 3. 结果

### 3.1 与 Chargemol 3.5 对照（同一波函数）

12 个小分子（B3LYP/def2-SVP，88 个原子；`results/*.json`，Chargemol 原始输出和 WFX 在 `chargemol_runs/`）：

| 模式 | 平均误差 / e | 最大误差 / e |
|---|---:|---:|
| compat | 1.3e-3 | 8.8e-3（咪唑） |
| paper（默认） | 3.9e-3 | 4.4e-2（硝基甲烷） |

4 个官方臭氧 WFX：compat 最大 5.2e-3，paper 最大 7.1e-3。

**计划 T4 的目标（最大 1e-3、平均 1e-4）没有达到。** 已查明的来源：
1. Chargemol 用 0.14 bohr 均匀网格。用同样的网格模拟（`mesh_emulation.py`），臭氧阳离子第 1–4 阶段与官方差 ≤ 6e-4，而精确积分差 ≤ 2.5e-3。
2. 上面的硬开关在个别原子上仍会判到另一边（咪唑未逐一核实）。

### 3.2 平滑性、网格、导数、速度

| 项目 | 结果 |
|---|---|
| 键长扫描 1.70–1.90 bohr 的电荷抖动（RMS） | 新引擎 1.3–2.0e-5 e；均匀网格 0.18 bohr 6.8e-4 e（单步最大 3.8e-3） |
| 100×302 对 400×590 | 臭氧阳离子 5.8e-4 e，单重态 6.4e-5 e |
| 随机取向的散布（100×302） | ≤ 4.1e-4 e |
| dq/dF、dq/dR（CPSCF + JVP）对重算 SCF 的中心差分 | 水、甲酰胺：相对误差 3e-7 – 1.3e-6（步长 3e-4） |
| 守恒 | Σ_A dq_A、平移不变性：≤ 2e-14 |
| RTX 2080 Ti，FP64，氯苯（12 原子） | 前向 36 ms，JVP 159 ms，VJP 215 ms；首次编译 12–32 s |

步长 1e-3 时响应的有限差分误差为 3–7e-4，缩小步长后消失。

## 4. B1–B3：多极与 ESP 底座（2026-12-25）

`multipoles.py` 从最终分区密度在各自原子球面上积分偶极、四极和 `<r^2>/<r^3>/<r^4>`。四极顺序为 Chargemol 的 `Qxy, Qxz, Qyz, Q(x²−y²), Q(3z²−R²)`；非对角分量不带因子 3，ESP 特征矩阵再乘 3。`pack_multipoles` 固定使用原子交错的 `[q, mu(3), Q(5)]` 布局。

| B1 判据 | 水 | 甲酰胺 |
|---|---:|---:|
| 总偶极相对 QM 最大残差 / a.u. | 1.71e-6 | 6.23e-5 |
| 100×302 对 400×590 偶极最大差 / a.u. | 2.22e-6 | 6.20e-5 |
| CPSCF 极化率最大分量误差 / a.u. | 3.95e-5 | 4.12e-4 |

12 个 B3LYP/def2-SVP 分子与 Chargemol 的多极最大绝对差为 `1.49e-2 a.u.`。四个官方臭氧的径向矩最大差分别为：`<r²>` 0.0474、`<r³>` 0.2113、`<r⁴>` 0.9360；高幂矩对截断和参考密度更敏感，不能把电荷吻合直接外推为径向矩严格等价。

`pyscf_esp.py` 用 def2-universal-jkfit 密度拟合，分块计算电子势并只保留 `G/g/s`；`esp.py` 提供原子交错多极特征、带总电荷约束的最小二乘与可微二次型。MK 球面剔除落入其他原子 Bondi 球内的点，避免近核势能尖峰主导拟合。水/甲酰胺的拟合 RMS 为 `1.58e-4 / 1.17e-4 a.u.`。

12 分子模型阶梯（加权 ESP RRMSE）：

| 模型 | 平均 | 中位 | 最大 |
|---|---:|---:|---:|
| L0 | 21.5% | 17.9% | 53.2% |
| L0* | 15.2% | 13.4% | 38.2% |
| L1 | 14.8% | 12.8% | 42.5% |
| L2 | 11.9% | 9.9% | 31.3% |
| L2+P | 4.7% | 4.2% | 11.9% |

L2+P 用球对称原子势替换点电荷单极项，不是 L2 的严格嵌套模型。完整逐分子表、QM 拟合误差和内存/耗时见 `experiments/2026-12-24_atom_centered/results/esp_model_ladder.md` 与 `esp_benchmark.md`。

## 5. 构象与独立参考库（2026-12-25）

### 5.1 B4 构象扫描

乙二醇与 N-甲基乙酰胺各取 3 个显式二面角构象，B3LYP/def2-SVP 重算密度和 MK ESP。每个构象单独分区，再比较构象平均电荷与所有构象联合约束拟合的共同电荷：

| 分子 | 最大原子电荷 RMS / e | 构象专用 RRMSE | 构象平均固定电荷 | 联合拟合固定电荷 |
|---|---:|---:|---:|---:|
| 乙二醇 | 0.00515 | 29.9% | 28.3% | 21.7% |
| NMA | 0.02268 | 32.1% | 32.9% | 26.3% |

构象平均不是最优固定电荷；联合拟合明显降低 ESP 误差，说明固定电荷模型应直接对构象集合拟合，而不是简单平均 DDEC6 电荷。

### 5.2 B5 独立参考离子库

`reference/generated_atomic_densities/` 由 PySCF B3LYP/aug-cc-pVTZ 生成，使用 266 点 Lebedev 球平均和 500 pm/100 壳网格。仅生成 q=-1 阴离子，避免二价阴离子的无束缚 diffuse SCF 解；壳积分残差在元数据中报告，loader 随后执行与兼容库相同的单调化和电子数归一化。

12 分子换库结果：电荷 MAE 平均 `4.13e-3 e`、最大 `7.61e-3 e`；单原子电荷最大差 `2.60e-2 e`。L0 平均 RRMSE 从 Chargemol 库的 `21.43%` 变为 `21.34%`。库文件、生成脚本和 `metadata.json` 均独立于 Chargemol 数据。

### 5.3 B6 参数训练方法

训练参数为 `Params(localized_fraction, localizing_power, spherical_weight, diffuse_exponent, contracted_exponent)`。每个分子先对构象电荷取平均，再对等价原子取平均；用这组共同电荷在该分子所有构象的 ESP 二次型上计算归一化误差，最后对训练分子取均值。梯度经固定 κ 分支的 `partition` 反向传播，并用方向中心差分检查。

水、氯苯、DMSO、硝基甲烷作为留出分子；其余 8 个基准分子加乙二醇/NMA 构象集合用于训练。最终默认参数和训练参数都用新 κ 分支重新评估。参数改变后的模型命名为 **DensityForge learned partition**，不称为 DDEC6。

v0 训练参数为 `[0.2441151067, 3.9940660484, 0.8, 2.0525758532, 2.5594944007]`。训练集 RRMSE 从 `22.27%` 降至 `19.86%`，留出集从 `28.21%` 降至 `27.04%`；对应 L0* 为 `15.65% / 18.33%`。固定分支梯度检查 AD 与中心差分分别为 `-3.83485668e-5 / -3.83485832e-5`。`spherical_weight` 到达上界 0.8，且氯苯留出结果变差，因此 v0 仍是原型。详见 [`learned_partition.md`](learned_partition.md)。

## 6. 已知限制

- 约束切换和 κ 分支处只是分段可微；求导按固定 κ 日程。
- CPSCF 响应只支持闭壳层；RKS 的核坐标响应不含 XC 网格响应，未测。
- 只支持全电子、非周期。
- 兼容对照仍使用 Chargemol 数据；B5 已提供独立生成库，但仅覆盖当前元素与 q=-1 阴离子。
- H 的参考电荷 > 0 时超出库范围，按电子数比例缩放中性原子。

## 7. 顺带发现，未改动

1. **`monotonic_decay_reshape_qp` 不是式 (61) 的解。** 式 (61) 分母是 √Y（正文写明 reshaping exponent 1/2），代码、VJP 和测试 oracle 用的都是 1/Y。`differentiable_ddec6_chain` 建立在它上面。
2. **C++ 的 WFX 路径参考电荷不守恒。** 臭氧阳离子 `reference_charges_stage1` 之和为 0.234，应为 1（Chargemol 日志 1.000）。原因是 n_core 取整为 6，而核密度人口是实数。其 2.9e-4 e 的误差属于抵消。

## 8. 环境与复现

- 引擎、引擎单测、GPU：`<jax-env>`（JAX CUDA 12，有 pytest），只读使用。本文的 CPU 对照结果是用 `<cpu-jax-env>`（CPU 版 JAX）跑的。
- QM：`<pyscf-env>`。该环境的 JAX 0.11.2 在部分主机上以 `JAX_PLATFORMS=cpu` 编译任何算子都会卡死，未在 GPU 上试；QM 侧不执行 JAX，不受影响。
- 兼容对照参考库：环境变量 `DENSITYFORGE_REFERENCE`，默认 `/tmp/ddec6_chargemol_3.5_oracle/...`（重启会丢，用 `scripts/prepare_chargemol_oracle.sh` 重建）。B5 独立库固定位于 `reference/generated_atomic_densities/`。

```bash
cd python
python -m pytest tests/test_radial.py tests/test_ddec6.py  # openmm_dev
python -m pytest tests/test_pyscf.py                      # pyscf-env
cd experiments/2026-12-24_atom_centered
python molecules_qm.py WORK water methanol               # QM 环境
python molecules_compare.py WORK water methanol          # JAX 环境，会调用 Chargemol
python conformations.py qm WORK                          # QM 环境，B4
python conformations.py engine WORK                      # JAX 环境，B4
python reference_library.py generate ../reference/generated_atomic_densities  # QM 环境，B5
python reference_library.py compare WORK                 # JAX 环境，B5
python train_params.py WORK                              # JAX 环境，B6
```
