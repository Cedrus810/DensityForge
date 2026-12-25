# VASP CHGCAR / AECCAR / POTCAR 输入规格

更新日期：2026-12-24  
状态：**首版周期 VASP/PAW 支持规格。**

## 1. 支持文件

当前首版支持目录输入：

- `AECCAR2`：价电子密度，首选；
- `AECCAR0`：核心电子密度，可选；
- `CHGCAR`：伪电荷密度，AECCAR2 缺失时作为价密度回退；
- `POTCAR`：元素类别、价电子数和 PAW 元数据。

优先级：

1. `AECCAR2 + AECCAR0 + POTCAR`：直接构造全电子密度；
2. `AECCAR2 + POTCAR`：价密度 + 参考库核心重建；
3. `CHGCAR + POTCAR`：伪价密度 + 参考库核心重建。

## 2. CHGCAR/AECCAR 格式

读取：

1. 注释行；
2. lattice vector scale factor；
3. 三条 lattice vectors，单位 Å；
4. 元素符号行；
5. 每类原子数；
6. `Direct` 或 `Cartesian`；
7. 原子坐标；
8. 网格维数 `NX, NY, NZ`；
9. 密度值。

转换：

- lattice vectors 乘 scale factor 和 `1.8897259886` 转为 bohr；
- Direct 坐标乘晶胞基矢；
- Cartesian 坐标乘 Å→bohr；
- 网格步向量为 `lattice_vector / N_axis`；
- 体积元为三个步向量行列式绝对值；
- VASP 原始密度值是网格电子数，密度为：
  `rho = raw / (volume_element * NX * NY * NZ)`。

CHGCAR 可能包含多个密度块；当前只读取第一块作为电荷密度。

## 3. POTCAR

按 `End of Dataset` 拆分 POTCAR，每个数据集读取：

- `VRHFIN =<Element>:` 或 `TITEL` 中的元素符号；
- `ZVAL = <value>` 价电子数。

核心电子数：

\[
N_{\mathrm{core}} = Z - \operatorname{nint}(\texttt{ZVAL}).
\]

POTCAR 类别顺序必须与 CHGCAR/AECCAR 元素行一致。

## 4. 密度修正

- 负密度截为 0，并记录积分和点数；
- 价密度单网格点积分超过 `0.03 e` 时截断；
- AECCAR0 核心密度单网格点超过 `30 e` 时截断；
- AECCAR0 与 AECCAR2 的晶胞、网格、原子位置不一致时拒绝；
- 核心密度缺失时使用 Chargemol 参考库重建；
- CHGCAR 伪密度与 AECCAR2 的 occupancy correction 首版暂不实现。

## 5. 输出语义

- `System.cell`：bohr 行晶胞基矢；
- `System.pbc = {true,true,true}`；
- `DensityGrid.origin = {0,0,0}`；
- `DensityGrid.grid_vectors`：bohr 步向量；
- `DensityKind`：
  - 使用 AECCAR0：`Reconstructed`；
  - 重建核心：`Reconstructed`；
  - 仅 CHGCAR 回退：`PseudoValence`，重建后转 `Reconstructed`；
- `n_core` 来自 POTCAR；
- `core_population` 来自 AECCAR0 积分或重建结果。

## 6. 已知限制

1. 暂不支持非共线自旋密度。
2. 暂不实现 CHGCAR pseudodensity occupancy correction。
3. 暂不支持 CHG/VASP4 旧格式差异。
4. 暂不支持 POTCAR 类别与 CHGCAR 元素顺序不一致的自动重排。
5. PAW 全电子重建优先依赖 AECCAR0；只有 POTCAR 时使用参考库近似。

## 7. 官方 NaCl 回归

脚本：`scripts/validate_vasp_nacl.py`

| 案例 | C++ NAC | Chargemol NAC | 最大误差 |
|---|---|---|---:|
| VASP4 NaCl | `[+0.843507, -0.843507]` | `[+0.843200, -0.843200]` | `3.07e-4 e` |
| VASP5 NaCl | `[+0.843507, -0.843507]` | `[+0.843200, -0.843200]` | `3.07e-4 e` |

两者积分均为 `28.0223 e`，差异来自 AECCAR2 原始网格积分与理论 28 e 的偏差；DDEC6 主路径按 8 个价电子归一化。

AECCAR0 原始积分约 `25.69 e`，当前先通过逐原子 `correct_core_density` 校正到 POTCAR 目标核心电子数（Na/Cl 各 10 e），再与价密度叠加。
