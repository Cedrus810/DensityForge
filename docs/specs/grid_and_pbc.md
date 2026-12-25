# 网格、径向壳与周期边界规格

更新日期：2026-12-24  
状态：**当前 Chargemol 3.5 兼容 profile 的网格与 PBC 语义。**

## 1. 单位与坐标

| 项目 | 单位 |
|---|---|
| 长度 | bohr |
| 密度 | `e/bohr^3` |
| 电荷 | e |
| 网格体积元 | `bohr^3` |
| 径向壳体积 | `bohr^3` |

仿射网格点：

\[
\mathbf r_{ijk}=\mathbf r_0+i\mathbf a+j\mathbf b+k\mathbf c.
\]

体积元：

\[
\Delta V = |\det(\mathbf a,\mathbf b,\mathbf c)|.
\]

电子数积分：

\[
N_e=\Delta V\sum_{ijk}\rho_{ijk}.
\]

## 2. CUBE 输入

当前 `read_cube` 支持 Gaussian CUBE：

- 前两行为标题；
- 第三行为原子数和原点；
- 随后三行为网格维数和步向量；
- 随后为原子行；
- 最后为密度值。

当前语义：

- 原子坐标和网格向量直接按 bohr 读取；
- 原子行中的 formal charge 不用于推断体系净电荷；
- 净电荷来自 `--net-charge`，默认 0；
- 密度值数量必须与网格 shape 完全一致；
- 多余或不足密度值均报错；
- `--periodic` 开启三维 PBC，并由网格向量推晶胞：
  `cell[axis] = grid_vectors[axis] * shape[axis]`；
- API 可通过 `CubeReadOptions.cell` 显式指定晶胞；
- 部分 PBC 仅在 API 层支持，CLI 暂未暴露。

## 3. 径向壳索引

设参考 profile 壳数为 \(n\)，cutoff 为 \(R\)：

\[
\Delta r = R/n.
\]

对距离 \(r\)：

\[
s = \left\lceil r/\Delta r + 10^{-10}\right\rceil.
\]

内部只保留：

\[
1 \le s \le n.
\]

边界规则：

- `r=0` 映射到第 1 壳；
- cutoff 端点不包含：周期图像要求 `norm(delta-shift) < cutoff`；
- 第 \(n\) 壳之外不建立 incidence；
- 空壳保留零密度和零点数，不从数组中删除。

## 4. 分母与零值阈值

| 路径 | 阈值 | 行为 |
|---|---:|---|
| Stage 1–2 stockholder | `1e-10` | `W <= threshold` 的点不计入分区 |
| Stage 3 conditioning | `1e-20` | `W <= threshold` 的点不计入 conditioning 壳统计 |
| Stage 4–7 iteration | `1e-10` | `W <= threshold` 的点不计入分区 |
| tau | 壳内 `sum_points > 0` | 有点时计算比值；空壳 `tau=1` |
| monotonic reshape | `1e-10` | 加权点数或积分低于阈值时原样返回 |
| tail reshape | `1e-10` | 加权点数或积分低于阈值时原样返回 |

Stage 1–2 和 conditioning 的阈值差异对应 Chargemol 源码中的 `zero_tolerance` 与 `zero_tolerance**2`。

## 5. 空壳与低密度

### 空壳

- `sum_points = 0` 时，conditioning 的 `sigma = 0`；
- 空壳的 `tau = 1`；
- weighted spherical average 在空壳上设为 0；
- 兼容 monotonic/tail reshape 在 `weight[k] == 0` 时不施加相邻单调/指数约束；
- 严格 QP 路径对零权壳采用确定性填充：取内侧活跃壳值，尾部置零；该规则只用于 QP 可选路径。

### 低密度

- 分区只检查参考分母 `W`，不因 `rho` 低而丢弃点；
- `W` 已覆盖但 `rho=0` 时，局部密度为 0；
- `W` 未覆盖且 `rho!=0` 时，记录：
  - `uncovered_density_points`；
  - `uncovered_density_integral`；
- DDEC6 主路径随后按目标价电子数归一化，不把未覆盖密度硬性分摊；
- stockholder 默认对未覆盖密度报错，可用 `NormalizeToIntegrated` 显式归一化。

### 负密度

- DDEC6 主路径在分区前截断为 0；
- 记录截断前积分和点数；
- stockholder 路径允许小幅负密度积分，默认容差 `1e-3 e`；
- 大幅负密度应视为上游输入质量问题。

## 6. 周期图像枚举

周期图像平移：

\[
\mathbf L=n_0\mathbf a+n_1\mathbf b+n_2\mathbf c.
\]

对非正交晶胞，先计算：

\[
\mathbf f = (\mathbf r-\mathbf R_A)\mathbf C^{-1},
\]

其中 \(\mathbf C\) 的行向量为晶胞基矢。每个周期轴的搜索范围由逆矩阵对应列范数给出：

\[
|f_i| \le R\left\|\mathbf C^{-1}_{:,i}\right\|.
\]

然后枚举范围内整数 \(n_i\)，只保留：

\[
\|\mathbf r-\mathbf R_A-\mathbf L\| < R.
\]

规则：

- 非周期体系只枚举零位移；
- 部分 PBC 的非周期轴固定 \(n_i=0\)；
- 同一网格点可以有同一原子的多个周期像；
- 每个像作为独立 incidence 累加，最终归并到主晶胞原子；
- 不使用简单 minimum image；
- 奇异晶胞在枚举时显式报错。

## 7. Weighted spherical average 累加器

每个原子、每个壳保存：

- `sum_density = sum(rho_A)`；
- `sum_weighted_density = sum(p_A * rho_A)`；
- `sum_weighted_points = sum(p_A)`；
- `sum_points`。

组合式：

\[
\rho_A^{\mathrm{wavg}}=
\frac{\sum \rho_A-\sum p_A\rho_A+\frac15(\sum p_A)\bar\rho_A}
{(\sum 1)-\frac45(\sum p_A)},
\qquad
\bar\rho_A=\frac{\sum\rho_A}{\sum1}.
\]

空壳直接设为 0，不执行除法。

## 8. 尾部约束

`tail_exponential_reshape` 顺序：

1. 施加过弥散上界：
   \[
   \rho_k \le \rho_{k-1}\,\texttt{first\_exp}[k];
   \]
2. 施加过收缩下界：
   \[
   \rho_k \ge \rho_{k-1}\,\texttt{second\_exp}[k];
   \]
3. 按壳权整体恢复积分。

`tau` 为空壳时取 1；`second_constraint_term <= 0.01` 时 `second_exp=0`。

## 9. 当前回归覆盖

- 非周期零位移；
- 周期多像；
- 非正交晶胞与暴力枚举对照；
- 部分 PBC 非周期轴不平移；
- cutoff 严格边界；
- 空壳和零权壳；
- 未覆盖密度错误/归一化；
- 小幅负密度；
- 网格积分和 CUBE 长度校验。

## 10. 待补回归

1. 1×1×1 与 2×2×2 晶胞复制不变性；
2. 网格原点移动和网格加密误差趋势；
3. 真空比例变化；
4. 低密度尾部与 cutoff 附近密度组合；
5. 更复杂的斜晶胞和极小晶胞；
6. CLI 层部分 PBC 输入。
