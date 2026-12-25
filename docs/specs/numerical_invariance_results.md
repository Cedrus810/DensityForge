# 周期与数值不变性回归结果

更新日期：2026-12-24  
状态：**P2 通过。**

脚本：`scripts/validate_numerical_invariance.py`  
报告：`build/validation/numerical_invariance/summary.json`

## 1. 周期晶胞复制

使用真正的周期基元密度：先在 8 bohr 晶胞上对 Gaussian 原子密度求和周期像，再平铺到 2×2×2 超胞。网格间距保持 0.5 bohr。

| 比较 | 最大 NAC 差 |
|---|---:|
| NaCl 1×1×1 vs 2×2×2 | `4.44e-15` |

结论：周期复制不变性在 FP64 舍入误差内成立。

## 2. 网格原点平移

NaCl 周期基元，网格原点平移 `(0.25, 0.25, 0.25) bohr`。

| 指标 | 值 |
|---|---:|
| 最大 NAC 差 | `1.05e-4 e` |

该差异来自离散网格采样变化，属于数值离散误差，不是拓扑或周期图像错误。

## 3. 网格加密

NaCl 周期基元，网格间距：

- `0.5 bohr`；
- `0.25 bohr`；
- `0.125 bohr`。

| 比较 | 最大 NAC 差 |
|---|---:|
| 0.5 → 0.25 | `1.73e-4 e` |
| 0.25 → 0.125 | `2.42e-5 e` |

差异随加密明显减小，符合预期收敛趋势。

## 4. 真空比例

HF 分子，真空盒边长：

- `16 bohr`；
- `24 bohr`；
- `32 bohr`。

| 比较 | 最大 NAC 差 |
|---|---:|
| 16 → 24 | `2.53e-7 e` |
| 24 → 32 | `0` |

结论：盒扩大到 24 bohr 后 NAC 稳定。

## 5. 低密度尾部

HF 分子，32 bohr 真空盒，Gaussian 衰减系数 `0.05`，形成明显弥散尾部。

结果：

- 七阶段完成；
- 电荷和为 0；
- 所有电荷有限；
- NAC 为 `[+6.8163, -6.8163] e`。

该案例用于验证低密度尾部不会导致非有限值、非收敛或电荷丢失；其 NAC 是人工弥散密度的分区结果，不作为化学准确性基准。

## 6. 复现

```bash
python3 scripts/validate_numerical_invariance.py \
  --densityforge build/final/densityforge \
  --reference /path/to/atomic_densities \
  --output-dir build/validation/numerical_invariance
```

成功输出：

```text
numerical_invariance_regression=PASS
```
