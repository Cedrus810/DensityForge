# Chargemol 参考密度库格式与处理规则

更新日期：2026-12-24  
状态：**当前 Chargemol 3.5 兼容 profile 的参考库规格；数据授权仍待发布前审计。**

2026-12-25 新增独立生成库 [`reference/generated_atomic_densities/`](../../reference/generated_atomic_densities/README.md)，文件格式与 loader 兼容，但不含 Chargemol 数据。其 profile 由 PySCF B3LYP/aug-cc-pVTZ 球平均生成，仅含 q=-1 阴离子；生成方法、壳积分残差和 SHA256 校验和在目录内记录。

## 1. 范围

DensityForge 当前读取 Chargemol 3.5 格式的原子参考密度目录：

- `c2_*.txt`：全电子/氧化态参考密度；
- `core_*.txt`：核电子参考密度。

参考库不随 DensityForge 仓库分发。用户通过 `--ref` 指定本地目录。

## 2. 文件命名

当前 loader 接受以下正则：

```text
c2_ZZZ_ZZZ_EEE_CCC_SSS.txt
core_ZZZ_ZZZ_EEE_CCC_SSS.txt
```

其中：

- `ZZZ`：原子序数；
- 第二个 `ZZZ`：中性原子序数/有效核电荷标识，当前校验与第一个一致；
- `EEE`：电子数；
- `CCC`：截断半径，单位 pm；
- `SSS`：径向壳数。

默认只接受：

```text
CCC = 500
SSS = 100
```

可通过 `ReferenceLoadOptions` 修改，但 DDEC6 主路径要求所有原子使用相同 cutoff 和壳数。

## 3. 文件头

参考文件为文本格式，必须包含：

```text
atomic number = ...
effective nuclear charge = ...
electron count = ...
net charge = ...
cutoff radius (picometer) = ...
number of shells = ...
density in atomic units:
```

随后恰好提供 `number of shells` 个密度值。

当前解析规则：

- header key 不区分大小写；
- 忽略前导/尾随空白；
- `atomic number`、`electron count` 必须与文件名一致；
- `charge = atomic_number - electron_count`；
- cutoff 从 pm 转为 bohr：
  `cutoff_bohr = cutoff_pm / 100 * 1.8897259886`。

## 4. 径向壳体积

设壳数为 \(n\)，cutoff 为 \(R\)，壳宽：

\[
\Delta r = R/n.
\]

第 \(k\) 个壳（内部 0-based）的体积：

\[
V_k = \frac{4\pi}{3}\left[(k+1)^3-k^3\right](\Delta r)^3.
\]

该体积用于参考密度归一化和氧化态构造。

## 5. `c2` profile 预处理

对每个整数参考电荷 profile，当前顺序为：

1. 将第 1 到第 \(n-1\) 壳密度下限截为 `1e-16`；
2. 用第 0 壳补足电子数：
   \[
   \rho_0 = \max\left(\frac{N_e-\sum_{k=1}^{n-1}V_k\rho_k}{V_0},10^{-16}\right);
   \]
3. 从最外层向内做单调包络；
4. 按壳体积整体归一化到 \(N_e\)；
5. 再次将密度下限截为 `1e-16`。

这对应 Chargemol `module_oxidation_density.f08` 的 cusp 修正、单调化和精确归一化顺序。

## 6. 氧化态与分数电荷

`oxidation_density` 从整数参考库构造指定整数电荷的参考密度，并使相邻氧化态的密度差满足单调约束。

`reference_density_for_charge`：

- 整数电荷且库中存在：返回对应氧化态密度；
- 库范围内分数电荷：相邻整数电荷密度线性插值；
- 超出库范围：取最近端点，并按电子数比例缩放；
- 端点电子数为 0：返回全零 profile。

`ReferenceLibrary::weight` 提供单点查询，并执行相同的整数/分数/端点规则。当前 DDEC6 主路径使用 `reference_density_for_charge`；两条路径仍需增加边界一致性测试。

## 7. `core` profile

核密度文件：

- 不执行 `c2` 的 cusp/单调化/归一化预处理；
- 以 `(atomic_number, electron_count)` 为 key；
- 供价密度重建使用；
- 重建时要求每个有核电子的原子都有对应 profile。

核密度重建当前规则：

- 重建前截断负价密度；
- 每网格点核密度上限为 `30 e / volume_element`；
- 人口收敛阈值 `1e-5 e`；
- 初始迭代至少 6 轮，最多 200 轮；
- 后续修正最多 40 轮。

## 8. 摘要与 provenance

loader 对参与解析的文件名和原始文本计算 FNV-1a 64：

```text
fnv1a64:<hex>
```

该摘要用于 provenance 和回归对比，不是加密认证，也不能替代授权审计。

## 9. 输入校验

当前显式拒绝：

- 参考目录不存在；
- 没有可用 `c2` profile；
- 文件缺少必要 header；
- 文件名与 header 不一致；
- 壳数非正；
- 密度值不足；
- 重复 `(Z, charge)` 或 `(Z, core)` profile；
- DDEC6/stockholder 主路径中不同原子使用不同壳数或 cutoff。

## 10. 待冻结项

1. 参考数据及核电子元数据的授权与再分发边界；
2. `ReferenceLibrary::weight` 与 `reference_density_for_charge` 在端点电荷处的一致性；
3. 非整数参考离子构造是否完全对应 Part 1 ESI；
4. 不同 Chargemol 数据版本之间的差异；
5. 是否支持用户提供的独立参考数据格式。
