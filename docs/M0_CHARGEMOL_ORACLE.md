# M0 记录：Chargemol 3.5 oracle 基线

日期：2026-12-23  
状态：原版已下载、校验并实际运行；已使用 gfortran 16.2.1 从官方源码完成 serial/OpenMP 构建，并通过同一 smoke test。

## 1. 下载与完整性

- 来源：SourceForge 官方 `chargemol_09_26_2017.zip`
- 版本：Chargemol 3.5，2017-09-26
- 大小：103,242,428 bytes
- SHA256：`3aec3805536d8b1f4b5b2bbbab3a20a1eff3cfa830aca24ad3d39d03eae0a95b`
- `unzip -t`：通过，无损坏条目
- 压缩包共 4,384 个条目，解压后 362,880,863 bytes

本地位置：`reference/chargemol_3.5/chargemol_09_26_2017.zip`。

## 2. 包结构审计

- Linux Fortran 源码：59 个 `.f08` 文件，另有 2 个编译脚本。
- 预编译 Linux 二进制：serial / OpenMP parallel，均为 x86-64 ELF。
- 原子密度参考库：3,794 个文件，共 6,801,549 bytes。
- 示例目录：10 个，覆盖 CP2K、Gaussian WFX、GPAW、VASP、SIESTA 等。
- 安装与许可说明：`instructions_09_26_2017.pdf`，29 页。

工作目录在网络文件系统上，全量解压原子密度小文件异常缓慢并被终止。残留目录已重命名为 `atomic_densities.interrupted_partial/`，**不完整、禁止使用**。完整参考库由脚本解压到 `/tmp/ddec6_chargemol_3.5_oracle`。

## 3. 许可审计

许可位于说明 PDF 的 A4 节，确认以下约束：

- 衍生作品必须按相同条款分发。
- 修改后的源码不得以修改形式分发；允许 patch 文件在构建时应用。
- 使用计算结果发表论文必须引用 DDEC 原论文和 Chargemol 3.5。
- 未发现对原子密度表单独、明确的再分发授权。

结论：Chargemol 只作为独立测试 oracle；DENSITYFORGE 不 vendoring 原版二进制、源码或参考数据库，不逐行翻译原版实现。发布前需进一步确认参考数据授权。

## 4. 运行环境与源码构建

- OS：Linux x86_64
- Python：3.14.10
- GCC / gfortran：16.2.1
- 原版预编译 serial 二进制动态依赖均存在，可运行
- ZIP 中二进制没有执行权限；oracle 脚本复制到 `/tmp` 后显式 `chmod +x`
- 已从官方 59 个 `.f08` 源文件完成 serial 与 OpenMP 构建，编译警告为 0

构建时做了两项不改动 Fortran 源码的环境适配：

1. 官方 `compile_*.txt` 使用 CRLF 换行，先在 `/tmp` 构建副本中转换为 LF。
2. 当前环境缺少静态 `libgfortran.a`，因此移除 `-static-libgfortran`，改为动态链接 `libgfortran.so.5`；依赖解析正常。

官方编译脚本输出名仍为 `Chargemol_09_02_2017_linux_*`，虽然压缩包版本是 09_26_2017；这里按原样记录。

预编译二进制 SHA256：

```text
3b64d1ff59526caa6ceb924a5bce3b7817eb9cf6cdd209dd9a6d5264b9239e51  Chargemol_09_26_2017_linux_serial
4bfd7d1e24e393d79602cc4cc430e487c28ecf1e4163324f40c2c8716e7a932e  Chargemol_09_26_2017_linux_parallel
```

源码构建二进制 SHA256：

```text
51101adc6d346b0e2d1082ef042493eda097955d5936fa2fbaa93487d7c94abf  Chargemol_09_02_2017_linux_serial
db4f61e665c988ff4e8d3e632e5a0154c649f69e1023140bac16c460a33d1434  Chargemol_09_02_2017_linux_parallel
```

## 5. Smoke test

案例：发行包 CP2K 水分子示例，价密度 CUBE，160³ 网格，周期边界，显式核电子数 `O=2, H=0`。

复现预编译二进制 smoke test：

```bash
./scripts/prepare_chargemol_oracle.sh
```

复现源码构建与 smoke test：

```bash
./scripts/build_chargemol_oracle.sh
```

`prepare_chargemol_oracle.sh` 执行：

1. 校验官方 ZIP 的 SHA256。
2. 在 `/tmp/ddec6_chargemol_3.5_oracle` 解压完整参考库和案例。
3. 将 `valence_density.cube` 放入运行目录，并把 `job_control.txt` 的参考库路径改为本地绝对路径。
4. 运行 serial（`OMP_NUM_THREADS=1`）。
5. 运行 OpenMP parallel（`OMP_NUM_THREADS=2`）。
6. 解析 XYZ 电荷并断言两模式结果一致、总电荷为 0。

`build_chargemol_oracle.sh` 额外完成：

1. 从官方 ZIP 解压 59 个 Fortran 源文件到 `/tmp/ddec6_chargemol_build`。
2. 在构建副本中规范化编译脚本换行，并按当前环境选择静态/动态 gfortran 运行库。
3. 编译 serial 与 OpenMP 二进制，检查产物存在。
4. 在同一案例上运行源码构建的两个二进制。
5. 断言源码构建结果与发行包预期电荷逐项一致。

实际结果（预编译与源码构建均相同）：

```text
O  -0.757097
H  +0.378410
H  +0.378687
sum(q) = 0.000000
serial == parallel
source_build == precompiled
smoke_test=PASS
source_build_smoke_test=PASS
```

电荷与发行包附带结果逐项一致。证据保存在：

- `reference/chargemol_3.5/evidence/cp2k_water/serial/`
- `reference/chargemol_3.5/evidence/cp2k_water/parallel/`
- `reference/chargemol_3.5/evidence/cp2k_water/source_serial/`
- `reference/chargemol_3.5/evidence/cp2k_water/source_parallel/`
- `reference/chargemol_3.5/evidence/cp2k_water/job_control.txt`
- `reference/chargemol_3.5/source_build/`：本次源码构建的 serial/OpenMP 二进制

计时仅用于确认程序完成，不作为性能 benchmark。

## 6. 已确认的实现相关事实

- 默认径向壳数：100。
- 默认截断半径：500 pm。
- 默认电荷收敛容差：`1.0e-5`。
- 默认自旋收敛容差：`5.0e-5`。
- 局部化权重幂：4。
- 径向壳体积按 `4*pi*(k^3-(k-1)^3)/(3*scalefactor^3)` 计算。
- 参考密度文件为径向壳密度表；读取后会做 cusp 修正、单调化和电子数归一化。
- 非整数参考离子电荷通过相邻整数电荷参考密度线性插值；超出范围时有明确缩放分支。
- CUBE 输入由固定文件名 `total_density.cube` / `valence_density.cube` 自动识别，`job_control.txt` 的 `<input filename>` 不能替代 CUBE 文件识别。

这些事实来自原版源码与运行输出，仍需与 Part 1/Part 4 正文、ESI 和 2022 勘误逐项对照后冻结为 exact profile。

## 7. 下一步

C++ 主路径的当前实现、五个 oracle 对照案例和已知限制见 [`CPP_DDEC6_STATUS.md`](CPP_DDEC6_STATUS.md)。规格与施工入口见 [`README.md`](README.md) 和 [`specs/`](specs/)。

1. 完成 Part 1 ESI 中空壳、低密度尾部、`r=0` 和三个 reshaping 子问题的逐式审计。
2. 冻结 `refdb_format`、`grid_and_pbc`、`exact_profile` 三项数值语义。
3. 评估 exact profile 冻结门槛：WFX occupancy correction、VASP pseudodensity correction 和 Part 1 ESI 边界仍有限制。
4. 以源码构建的 oracle 为基线；预编译二进制保留为交叉检查。

严格 QP reshaping 的五案例 A/B 已完成，默认主路径决策见 [`specs/reshaping_ab_results.md`](specs/reshaping_ab_results.md)。

周期复制、网格原点/加密、真空比例和低密度尾部回归已完成，见 [`specs/numerical_invariance_results.md`](specs/numerical_invariance_results.md)。

WFX 首版与两个官方 ozone 案例已完成，见 [`specs/wfx_format.md`](specs/wfx_format.md)。

VASP4/VASP5 NaCl 首版与 PAW 核心校正已完成，见 [`specs/vasp_format.md`](specs/vasp_format.md)。
