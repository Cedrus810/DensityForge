# Reshaping 路径 A/B 结果与主路径决策

日期：2026-12-24  
状态：**P0 完成；默认继续使用 Chargemol 兼容路径，严格 QP 作为显式可选模式。**

## 1. 对比方式

对同一组输入分别运行：

```bash
densityforge ddec6 INPUT.cube --ref REFDB --reshape chargemol
densityforge ddec6 INPUT.cube --ref REFDB --reshape qp
```

`chargemol` 使用现有单调衰减根求解；`qp` 使用式 (61) 离散 QP 的加权 PAVA 解。两种模式共享 Stage 1–2、conditioning、weighted spherical average、尾部约束和 κ 逻辑，只有 Stage 3 的 monotonic reshape 不同。

案例：

1. 官方 CP2K 水分子价密度；
2. 中性 HF 合成密度；
3. `H3+` 合成密度；
4. 周期 NaCl 价电子合成密度；
5. 触发 κ 内循环的 `Na2+` 合成密度。

完整机器可读结果：`build/validation/reshaping_ab/summary.json`。

## 2. 结果

| 案例 | 兼容路径 oracle 误差 | QP 路径 oracle 误差 | 两路径 NAC 最大差 | qref1/qref2 最大差 | trace 数 兼容/QP | κ 更新 兼容/QP | final profile 最大差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `neutral_hf` | `3.7615e-7` | `3.7615e-7` | `1.11e-16` | `0` | `7/7` | `0/0` | `1.39e-16` |
| `cation_h3` | `3.4056e-7` | `3.4056e-7` | `2.22e-16` | `0` | `7/7` | `0/0` | `1.39e-16` |
| `periodic_nacl` | `3.4972e-7` | `5.6607e-7` | `2.1634e-7` | `0` | `7/7` | `0/0` | `2.2412e-5` |
| `cation_na2_kappa` | `1.7764e-15` | `2.3494e-3` | `2.3494e-3` | `0` | `17/7` | `10/0` | `0.590125` |
| `official_cp2k_water` | `4.8545e-7` | `7.8039e-7` | `1.2123e-6` | `0` | `7/7` | `0/0` | `1.2641e-7` |

所有案例中：

- 两种模式都完成七阶段；
- 电荷和均等于体系净电荷；
- `q_ref1` 和 `q_ref2` 完全一致；
- 输入积分完全一致；
- 差异全部来自 Stage 3 monotonic reshape 及其后续传播。

## 3. 关键观察

### 3.1 HF 与 H3+

两路径结果在 FP64 舍入误差内完全一致。说明在这些案例中，Chargemol 兼容 reshape 与式 (61) 离散 QP 解没有可测差异。

### 3.2 NaCl 与水分子

QP 路径的 NAC 变化很小：

- NaCl：`2.16e-7 e`；
- 水分子：`1.21e-6 e`。

但 QP 路径相对 Chargemol 六位小数输出的误差略增大，说明“数学上最小化式 (61)”不自动等于“复现 Chargemol 3.5”。

### 3.3 Na2+ κ 案例

这是决定性案例：

- 兼容路径：10 次 κ 更新、17 条 trace，NAC 与 Chargemol 差 `1.78e-15`；
- QP 路径：0 次 κ 更新、7 条 trace，NAC 与 Chargemol 差 `2.35e-3 e`；
- 两路径共同 trace 的最大电荷差：`1.58e-2 e`；
- final profile 最大差：`0.590125`。

QP 路径改变了后续价电子人口分布，使原 compat 路径中的 κ 分支不再触发。因此直接切换会破坏当前最重要的 Chargemol 兼容性证据。

## 4. 决策

### 默认路径

继续使用：

```text
MonotonicReshapeMode::ChargemolCompatible
```

CLI 默认值仍为 `--reshape chargemol`。

理由：

1. 当前项目阶段的首要目标是 R0：复现 Chargemol 3.5。
2. QP 路径在 κ 案例上明显偏离原版轨迹。
3. 式 (61) 的 QP 精确解不等于已经证明完整 DDEC6-exact；离散化、尾部约束和 κ 语义仍需审计。
4. 保留双路径可以继续用 QP 作为数学 oracle，而不会破坏既有回归。

### 可选路径

保留：

```text
MonotonicReshapeMode::ExactQp
```

用于：

- 径向 QP/KKT 交叉验证；
- 研究离散化差异；
- 未来 exact profile 的 A/B 评估。

CLI：

```bash
densityforge ddec6 INPUT.cube --ref REFDB --reshape qp
```

JSON provenance 记录：

```json
{
  "monotonic_reshape": "chargemol_compatible"
}
```

或：

```json
{
  "monotonic_reshape": "exact_qp"
}
```

## 5. 对 profile 名称的影响

两种模式都不应将当前 profile 直接改名为严格 `ddec6_exact`：

- `chargemol_compatible`：目标是复现 Chargemol 3.5；
- `exact_qp`：只保证 Stage 3 monotonic reshape 的离散 QP 精确性，不保证完整 DDEC6 所有边界语义。

当前 profile 继续使用：

```text
chargemol_3_5_exact_candidate
```

## 6. 复现

```bash
cmake -S . -B build/final -DCMAKE_BUILD_TYPE=Release
cmake --build build/final -j2

python3 scripts/compare_reshaping_paths.py \
  --densityforge build/final/densityforge \
  --output-dir build/validation/reshaping_ab
```

脚本成功条件：

- Chargemol oracle 已准备；
- 两种模式都完成七阶段；
- 电荷和正确；
- 输出 `summary.json`；
- 打印 `reshaping_ab_regression=PASS`。
