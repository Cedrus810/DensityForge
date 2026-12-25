# Exact profile 冻结门槛评估

更新日期：2026-12-24  
结论：**当前不通过严格 DDEC6-exact 冻结门槛；继续使用 `chargemol_3_5_exact_candidate`。**

## 1. 已满足

| 项目 | 证据 |
|---|---|
| 14 个 Lagrangian 编组映射 | `docs/specs/ddec6_equation_map.md` |
| Stage 3 QP/KKT oracle | `tests/reshaping_qp_oracle.hpp` 与 PAVA 精确路径 |
| Chargemol 兼容/QP 双路径 A/B | `docs/specs/reshaping_ab_results.md` |
| 参考库格式与预处理规格 | `docs/specs/refdb_format.md` |
| 网格、空壳、低密度、PBC 规格 | `docs/specs/grid_and_pbc.md` |
| 周期复制、原点、加密、真空回归 | `docs/specs/numerical_invariance_results.md` |
| CUBE Chargemol oracle | 水分子 + 4 个合成案例 |
| WFX 首版 | 两个官方 ozone 案例 |
| VASP/PAW 首版 | VASP4/VASP5 NaCl 案例 |
| 单元测试与 sanitizer | 48/48 |

## 2. 未满足

### 2.1 Part 1 ESI 逐式审计

已确认主要零值、cutoff、空壳和 reshaping 编组，但尚未逐式核对：

- 三个 reshaping 子问题的全部边界条件；
- 低密度尾部的原版积分/修正规则；
- `r=0` 与极端空壳的所有组合；
- Part 4 全部密度修正规程。

### 2.2 WFX occupancy correction

当前 WFX 使用解析核心电子归属和经验 cutoff，但未完整复现 Chargemol 的 11 项 occupancy correction。

结果：

- ozone+1 最大 NAC 误差 `2.90e-4 e`；
- ozone singlet 最大 NAC 误差 `3.17e-3 e`。

这足以证明首版可用，但不足以证明严格 DDEC6-exact。

### 2.3 VASP pseudodensity correction

当前 VASP 使用：

- AECCAR2 价密度；
- AECCAR0 核心密度；
- POTCAR 核心电子数；
- 逐原子核心密度校正。

但尚未实现 CHGCAR pseudodensity 与 AECCAR2 的 occupancy correction。

结果：

- VASP4/VASP5 NaCl 最大 NAC 误差 `3.07e-4 e`。

### 2.4 更广泛科学回归

当前真实案例仍有限：

- 1 个 CP2K 水分子；
- 2 个 ozone WFX；
- 2 个 NaCl VASP。

尚缺：

- 真实分子 κ 分支；
- 多晶胞/复杂斜晶胞真实案例；
- 过渡金属、磁性、ECP/PAW 多元素体系；
- 网格加密的真实 QM 密度收敛矩阵。

### 2.5 许可与数据授权

参考原子密度库、POTCAR 和部分测试数据的再分发边界仍需发布前确认。

## 3. 决策

保留：

```text
chargemol_3_5_exact_candidate
```

不升级为严格 `ddec6_exact`。

当前 profile 的准确定位是：

- Chargemol 3.5 兼容候选实现；
- 有限输入域内已通过 oracle 对照；
- 有明确文档化的近似和限制；
- 适合继续性能与后端研究，但不适合作为严格等价性声明。

## 4. 下一步

1. 实现 WFX occupancy correction；
2. 实现 VASP pseudodensity occupancy correction；
3. 完成 Part 1 ESI 剩余逐式审计；
4. 扩大真实 QM 回归矩阵；
5. 完成数据授权审计。

在上述项目完成前，P6 性能与 GPU 工作可以继续，但必须保持 candidate profile 名称。
