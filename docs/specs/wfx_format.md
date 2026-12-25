# WFX 输入支持规格

更新日期：2026-12-24  
状态：**首版 GTO 全电子分子 WFX 支持；非周期；Cartesian s/p/d/f。**

## 1. 支持范围

当前支持：

- `<Keywords>` 包含 `GTO`；
- 非周期分子；
- 全电子体系，`Number of Core Electrons = 0`；
- Cartesian primitive types 1–35（s/p/d/f）；
- Alpha、Beta、Alpha and Beta 三种 MO spin 类型；
- 未归一化 Cartesian Gaussian primitive 的 MO 展开系数；
- 通过 `--grid-spacing`、`--grid-padding` 控制密度网格。

显式拒绝：

- 非 GTO basis；
- 周期 WFX；
- ECP/有效核电荷；
- 高于 f 的 Cartesian primitive；
- 电子数、核电荷、MO 占据或系数长度不一致；
- `--net-charge` 与 WFX `Net Charge` 冲突；
- WFX 与 `--periodic` 或 `--valence` 同用。

## 2. 密度评估

对每个网格点：

\[
\phi_p(\mathbf r)=(x-A_x)^{l_x}(y-A_y)^{l_y}(z-A_z)^{l_z}
e^{-\alpha_p|\mathbf r-\mathbf A_p|^2}.
\]

\[
\psi_i(\mathbf r)=\sum_p C_{ip}\phi_p(\mathbf r),\qquad
\rho(\mathbf r)=\sum_i n_i\psi_i(\mathbf r)^2.
\]

WFX 规范规定：primitive coefficients 是未归一化 primitives 的展开系数，MO 本身归一化。

## 3. 紧芯积分

直接点采样会低估紧芯 1s Gaussians。当前对满足：

\[
\alpha_i+\alpha_j>20
\]

的 primitive pairs 使用 voxel 内解析 Gaussian 乘积积分，其余按点采样。该修正保证总电子数接近声明值。

## 4. 解析核心电子归属

对满足：

\[
\alpha_i+\alpha_j>\texttt{core\_alpha\_cutoff}
\]

的 primitive pairs，使用全空间 Gaussian overlap 计算解析电子贡献，并按：

\[
w_i=\frac{\alpha_i^{10}}{\alpha_i^{10}+\alpha_j^{10}}
\]

拆分到原子。结果写入：

- `System.core_population`：实数解析核心人口；
- `System.n_core`：四舍五入后的整数核心电子数。

默认 cutoff：

- closed-shell WFX：`8.0`；
- open-shell WFX：`5.0`。

可通过 `--wfx-core-cutoff` 覆盖。该规则是 Chargemol 兼容近似，不是完整 occupancy correction 的严格复现。

## 5. 默认网格

- `spacing = 0.1 bohr`；
- `padding = 6.0 bohr`；
- 网格相对原子包围盒居中，避免等价原子对称性破缺。

CLI：

```bash
densityforge ddec6 input.wfx --ref REFDB \
  --grid-spacing 0.1 --grid-padding 6 --threads 8 \
  --output result.json
```

高级覆盖：

```bash
densityforge ddec6 input.wfx --ref REFDB \
  --wfx-core-cutoff 5
```

## 6. 官方 ozone 回归

脚本：`scripts/validate_wfx_ozone.py`

| 案例 | C++ NAC | Chargemol NAC | 最大误差 |
|---|---|---|---:|
| ozone+1 | `[0.4824235, 0.2587882, 0.2587882]` | `[0.482714, 0.258643, 0.258643]` | `2.90e-4 e` |
| ozone singlet | `[0.3602060, -0.1801030, -0.1801030]` | `[0.357035, -0.178517, -0.178517]` | `3.17e-3 e` |

积分分别为 `22.99998 e` 和 `23.99985 e`。

## 7. 已知限制

1. 核心阈值规则是经验兼容设置，尚未完整复现 Chargemol 的 11 项 occupancy correction。
2. 只支持非周期全电子 GTO WFX。
3. 尚不支持 EDF primitives、GIAO、周期 WFX 和高角动量函数。
4. 0.1 bohr 网格对 ozone 约需数十秒；后续需稀疏/解析优化。
5. WFX 路径目前只接入 `ddec6`/`stockholder` CLI，尚无 Python API。

## 8. 线程与性能

`--threads N` 控制 WFX 网格点评估线程数，默认 1。紧芯 primitive-pair voxel 修正当前仍为串行。

ozone+1、0.1 bohr 网格、3 次中位数：

| 线程 | Wall time | Max RSS | DDEC6 合计 |
|---|---:|---:|---:|
| 1 | `23.76 s` | `197.1 MiB` | `1.40 s` |
| 8 | `8.77 s` | `194.8 MiB` | `1.35 s` |
| 16 | `5.20 s` | `194.8 MiB` | `1.03 s` |
| 32 | `3.62 s` | `194.5 MiB` | `1.06 s` |

32 线程相对 1 线程加速约 `6.6×`，各线程配置 NAC 与积分逐项一致。紧芯 primitive-pair voxel 修正已按网格 stripe 并行化。建议大网格 WFX 使用 16–32 线程；默认仍为 1。
