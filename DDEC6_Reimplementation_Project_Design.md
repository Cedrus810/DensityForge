# DDEC6 重建工程：GPU 原生、可微的电子密度分区引擎

**工程代号（暂定）：DENSITYFORGE**  
**文档版本：v0.1 / 2026-12-23**  
**性质：独立立项与实施规格；不是 Chargemol 的移植版或官方续作。**

> **当前实现提示（2026-12-24）**：本文是长期设计文档。当前可运行能力、构建方法和限制请以 [`README.md`](README.md) 与 [`docs/CPP_DDEC6_STATUS.md`](docs/CPP_DDEC6_STATUS.md) 为准；文中的完整 Python/JAX、CUDA 默认后端、批处理和七阶段可微接口仍属于规划。固定几何 stockholder VJP、径向 QP/KKT 固定活动集 VJP、参考密度固定节点插值 VJP、CPU/CUDA 参考电荷 stockholder 链式 VJP、坐标/晶胞拓扑响应诊断、CUDA 固定几何 stockholder VJP、尾部指数 reshape 固定分支 VJP、Stage 3 conditioning 固定分支 VJP、Stage 4–7 weighted spherical average 固定拓扑 VJP、κ 固定更新分支 VJP、stockholder shell statistics 固定几何 VJP 和 Stage 3–7 固定分支链式 VJP 已实现，见 [`docs/specs/differentiable_core.md`](docs/specs/differentiable_core.md)、[`docs/specs/differentiable_reshaping.md`](docs/specs/differentiable_reshaping.md)、[`docs/specs/differentiable_reference.md`](docs/specs/differentiable_stockholder_reference.md)、[`docs/specs/differentiable_geometry_response.md`](docs/specs/differentiable_geometry_response.md)、[`docs/specs/cuda_vjp.md`](docs/specs/cuda_vjp.md)、[`docs/specs/differentiable_tail_reshape.md`](docs/specs/differentiable_tail_reshape.md)、[`docs/specs/differentiable_conditioning.md`](docs/specs/differentiable_conditioning.md)、[`docs/specs/differentiable_weighted_average.md`](docs/specs/differentiable_weighted_average.md)、[`docs/specs/differentiable_kappa.md`](docs/specs/differentiable_kappa.md)、[`docs/specs/differentiable_stockholder_statistics.md`](docs/specs/differentiable_stockholder_statistics.md) 和 [`docs/specs/differentiable_ddec6_chain.md`](docs/specs/differentiable_ddec6_chain.md)。

---

## 0. 一句话决策

从公开论文重新实现 DDEC6 的完整电荷分区数学语义，以原版 Chargemol 为独立参考实现；在等价性通过后，将其重构为可直接消费量子化学电子密度、GPU 常驻、稀疏分块、批量运行且提供电荷响应导数的基础设施。

**我们不是再写一个 Chargemol Python wrapper，也不是把 DDEC6 改成另一套经验电荷公式。**

```text
QM electron density (PySCF / ORCA / VASP / CP2K / ML density)
      │
      ▼
Density IR + effective all-electron reconstruction + Reference-ion database
      │
      ▼
DDEC6-exact: 7 partitioning stages / constrained radial reshaping
      │
      ├── NAC, atomic densities, multipoles, radial moments
      ├── DDEC spin / bond order (independent modules)
      ├── QDR / force-field export (independent modules)
      └── differentiable response / batched trajectories / electrostatics
```

核心方向分三层：

- **R0：复现**——固定输入、参考原子密度、网格及数值规则，验证与 Chargemol 的一致性。
- **R1：加速**——同一科学方法，不改变 DDEC6 定义；CPU/CUDA/JAX 多后端、GPU 数据流、批处理和低内存。
- **R2：创新**——可微分区、稀疏算子、密度学习与电荷响应、QM/MM 和长期静电模型。改变数学定义的实验方法必须另命名并独立评估。

优先完成 R0/R1 的电荷主路径，再做完整 Chargemol 功能覆盖；不让 bond order、spin 或文件解析器阻塞首个可用版本。

## 1. 原项目在哪里？为什么值得做？

### 1.1 原始实现与资料

| 项目 | 来源与定位 |
|---|---|
| Chargemol 官方主页 | https://ddec.sourceforge.net/ |
| 官方发布列表 | https://sourceforge.net/projects/ddec/files/ |
| 首选复现版本 | [chargemol_09_26_2017.zip](https://sourceforge.net/projects/ddec/files/chargemol_09_26_2017.zip/download)，约 103 MB；Chargemol 3.5 |
| GitHub 非官方镜像/构建改进 | https://github.com/berquist/chargemol |
| conda-forge 配方 | https://github.com/conda-forge/chargemol-feedstock |
| 论文 | Manz、Gabaldon Limas 等，DDEC6 Part 1–4；见文末 |
| 后续同生态工具 | 官方发布列表中另有 2025 年 QDR、PDOS、2024 年 InteractionModels 等，不代表核心 Chargemol 同步更新 |

官方文件列表仍列出 2017 年的核心发布包，原 Fortran 实现以 OpenMP 为主。论坛提及其他版本号，但公开可复现基准先选明确发布的 3.5；不声称方法或作者停止研究。

### 1.2 已有竞争与差异化

| 已有项目 | 已知能力 | 本项目如何避免重复 |
|---|---|---|
| Chargemol | 正宗 DDEC6 等方法、周期/非周期、OpenMP | 冻结参考；不用它作为生产执行后端 |
| [py-chargemol](https://github.com/LouieSlocombe/py-chargemol) | NumPy/Numba 实现、3.5 兼容方向、Python SDK，2026-12 已有 [1.4.0](https://pypi.org/project/py-chargemol/1.4.0/) | 加入第二参考与性能对照，不竞争简单 Python 化；审计其代码及数据授权，不复制 |
| [cclib](https://cclib.github.io/methods.html#ddec6) | 含基于网格与外部 proatom 数据的 DDEC6 实现 | 小体系独立对照；先验证数据和数值规则，不能假定严格等价 |
| [DensPart](https://github.com/theochem/denspart) / HORTON-PART | 多种 stockholder 概念的现代研究；DensPart 文档突出 MBIS | 对照 MBIS/ISA 类方法与现代网格技术，不将不同定义混作 DDEC6 |
| QTAIM/Bader、RESP、Hirshfeld、CM5、MBIS | 化学解释或 ESP/力场构建的不同取舍 | 用作跨方法科学对比，不追求数字一致 |

截至文档日期，以上是公开资料调查；未对全部实现运行代码或做完整查新，不能宣称首个 GPU/可微 DDEC6。M0 增加查新任务，优先检查 GPU、JAX、密度矩阵直接输入、自动微分和并行 stockholder 相关文献。

### 1.3 工程价值

- 不经繁琐 WFX/CUBE 中间文件，直接接 PySCF 的 density matrix、AO 评估器及 GPU 设备数组。
- 统一分子、离子、周期晶体的密度语义；支持磁性和 PAW/ECP 核电子补全。
- 大量构象、QM/MM 局部区域、训练数据生成共享几何缓存，实现真正 batch。
- 输出可作为电荷、原子多极矩和电荷穿透模型的共同起点。不是直接替代所有 RESP/力场参数。
- 可微响应让电子密度派生的电荷进入你已有的 JAXPBSA、OpenMM、ML/MM、密度模型工程。

## 2. 许可与独立实现（发布前的硬门槛）

conda-forge 所收录 Chargemol 许可文本对衍生作品许可及修改后源码再分发有特殊约束（允许以补丁形式分发修改）；原子密度表及 QDR 数据的授权也须单独核对。不是看到源码可下载就可以直接按 MIT 转译发布。

- 准确记录下载版本、原始压缩包 SHA256、来源、许可原文；审计压缩包自身、参考数据表、论文 ESI 中代码及附件条款。
- 以公开算法公式及自行撰写的数学规格为输入进行独立实现。不得直接逐行翻译 Fortran、复制 py-chargemol 实现或将其数据文件静默打包。
- 参考程序作为测试 oracle：由具有相应使用权的一方单独安装、运行；仓库不 vendoring 二进制或原始数据库。
- 可通过用户配置 reference library 路径运行严格对照；其载入、缓存和输出不得未经核实地再分发。
- 新核心暂定 Apache-2.0 或 MIT，待权利审计后确定；可另行生成来源清晰、允许再分发的原子参考数据包。**独立生成的参考数据不是自动等价于 Chargemol 数据。**
- 论文、测试报告及软件说明必须归功 DDEC6 方法作者；不使用官方项目商标造成混淆。
- 软件发布前审查来源记录、提交历史、依赖许可、数据许可；若不能确认可发布，保持该部分私有或与权利人确认。这里是工程风险控制，不是法律意见。

## 3. 数学规范：必须复现的东西

### 3.1 基础定义

以正的电子数密度 rho(r) 为输入，核电荷 Z_A、坐标 R_A、净体系电荷 Q_tot。对周期体系，以晶胞为积分域，A 为主晶胞原子、L 为周期像。

```math
W(\mathbf r)=\sum_{A,L}w_A(|\mathbf r-\mathbf R_A-\mathbf L|)\,,
\qquad
p_{A,L}(\mathbf r)=\frac{w_A(r_{A,L})}{W(\mathbf r)}.
```

```math
\rho_{A,L}(\mathbf r)=p_{A,L}(\mathbf r)\rho(\mathbf r),\quad
N_A=\sum_L\int_\Omega\rho_{A,L}(\mathbf r)d\mathbf r,\quad
q_A=Z_A-N_A.
```

非周期只保留单个像。数值上必须追踪：

```math
\sum_{A,L}p_{A,L}(\mathbf r)=1,\qquad
\sum_A N_A=N_e,\qquad
\sum_A q_A=Q_{\mathrm{tot}}.
```

这里的 DDEC6 不是从点电荷拟合 ESP 的 RESP；它根据电子密度定义原子分区，优化化学意义和对外部电势的表示。ESP 再现是检验维度之一，不是最终每个 q 的硬约束。

### 3.2 七步算法

权威规范是 Part 1 正文和 ESI（包括积分程序与三个流程图）、2022 勘误、Part 4 的 14 个 Lagrangian 及其计算参数。以下为实现分层，不替代原文中的精确定义。

| Stage | 计算内容 | 状态输出 |
|---|---|---|
| 1 | 基于中性参考原子做 stockholder 与局部化分区 | N_stock, N_loc, q_ref1；Hirshfeld 可选 |
| 2 | 用第一步参考电荷重新构造参考离子，重复两类分区 | 固定 q_ref2 |
| 3 | 对参考离子做环境 conditioning，再进行带单调性与归一化约束的 radial reshaping | rho_cond、tau |
| 4 | 由 rho_cond 做 stockholder；weighted spherical average；径向尾部约束 | 更新 w_A |
| 5 | 加权球平均、尾部约束，并施加非负价电子约束 | 更新 w_A；必要时 κ 内循环 |
| 6 | 同类阶段，继续固定顺序的 conditioning/reshaping 和 κ 处理 | 最终阶段之前的 w_A |
| 7 | 最终分区，保留非负价电子约束；输出 NAC/原子密度及派生量 | q_A、rho_A、diagnostics |

**关键：七个 partitioning stages ≠ 恰好七次全网格扫描。** Stage 5–7 的价电子约束可能引发额外 charge cycles。不能把七步的 Lagrangian 串联改成无穷自洽迭代，也不能靠硬截负电荷通过测试。

#### Stage 1–2：两类参考权重

Part 1 Eqs. (49–58)：普通 stockholder 权重使用参考密度，localized 采用参考密度的四次幂；参考电荷取局部化和 stockholder 的线性组合，局部化权重固定为 2/3。第二阶段后参考离子电荷固定，不随最终 q_A 继续更新。

计算区间须覆盖所需参考离子电荷；参考密度如何插值、平滑及对超出数据范围的电荷处理，按资料核实并固化到 compatibility profile。

#### Stage 3：带约束的径向变分问题

条件化得到 Y_A(r)。对 radial density 求满足单调衰减、参考电子数归一的最优投影；泛化到离散径向网格时，可用约束 QP 作为慢速数学 oracle。目标来自 Part 1 Eqs. (59–64)，不能以简单 cumulative minimum 或任意 rescale 代替（它们一般不是同一变分解）。

以该论文的严格离散化为基础：先设正密度、单调约束、积分权重与边界，再比较独立求解器的 KKT 残差。明确极小 Y、空壳层、r=0、截断端点的处理。tau 由条件化参考密度和环境总参考密度计算（Part 1 Eq. 66）。

#### Stage 4–7：加权球平均与尾部约束

对同一原子和径向 shell，保留普通球平均、p_A 的球平均、(1-p_A)rho_A 球平均以及人口积分的独立 accumulator。组合为论文的 weighted spherical average；**不可替换为简单算术平均**。

令 p=w_A/W，定义 shell 平均为 <...>_r，则式 (73–75) 可等价表示为：

```math
\omega_A(\mathbf r)=1-p_A(\mathbf r)+\frac15\langle p_A\rangle_r,\qquad
\rho_A^{\mathrm{wavg}}(r)=\frac{\langle\omega_A\rho_A\rangle_r}{\langle\omega_A\rangle_r}.
```

随后按 Part 1 Eqs. (78+) 依次解决过于弥散与过于收缩的尾部约束。其指数界依赖 tau；以 bohr 为单位，源文 Eq. (78) 可用作测试断言，离散形式必须与原积分方案相符。末端阶段不要再多做一次未定义的 reshape。

Stage 5 起显式求解 κ 所代表的非负价电子数约束：

```math
N_A-N_A^{\mathrm{core}}\ge 0.
```

其终止规则、更新顺序和原文中的人口阈值由兼容 profile 固定；记录每个阶段额外 cycles 及 residual，不用“最终电荷修正”掩盖问题。

### 3.3 需要冻结的数学/数值清单

- 参考离子构造、有效核电荷/ECP、核密度分区、网格密度修正。
- 截断半径、径向 bin 数和函数值插值，网格到 radial shell 的分配和权重（包含空 bin 处理）。
- Part 1 ESI 中 reshaping 三个子问题的径向求解与可行性判断；Part 4 ESI 中参数、密度修正及 14 Lagrangian 次序。
- 收敛容差、密度下限、负伪密度、有限真空、原子周期像重叠处理。
- 电子单位、核电子数、积分电荷和坐标单位。禁止默认猜测。
- M0 生成 docs/specs/ddec6_equation_map.md：每个函数对应论文公式/ESI、勘误、测试 ID、输入输出、容差和证据。
- **2022 Part 1 勘误明确修正 Eq. 25**，规格生成时必须纳入，不直接沿用最早预印本。

## 4. 统一数据模型

所有核心长度、密度和积分权重使用原子单位（bohr、e/bohr^3、bohr^3）；仅 I/O 转换。

```python
@dataclass
class System:
    Z: Array        # (N,), atomic numbers
    R: Array        # (N, 3), bohr
    cell: Array | None # (3, 3), row lattice vectors
    pbc: tuple[bool, bool, bool]
    total_charge: float
    n_core: Array  # (N,), metadata from specified ECP/PAW model
    density_kind: str # all_electron / pseudovalence / reconstructed
    provenance: dict

@dataclass
class DensityGrid:
    rho: Array | DensityProvider
    origin: Array
    grid_vectors: Array   # (3,3), step vectors for affine mesh
    shape: tuple[int, int, int]
    volume_element: float
    spin: Array | None    # collinear (G,) or noncollinear (G,3)
    representation: str   # all-electron or documented pseudo/augmentation
    expected_electrons: float
    metadata: dict

@dataclass
class ReferenceLibrary:
    elements: Array
    charge_nodes: Array
    r_nodes: Array
    radial_density: Array
    core_metadata: dict
    source_digest: str

@dataclass
class PartitionResult:
    charges: Array
    populations: Array
    radial_density: Array | None
    dipoles: Array | None
    quadrupoles: Array | None
    radial_moments: dict
    diagnostics: dict
    provenance: dict
```

还允许 ExplicitQuadrature（坐标、积分权重、密度）作为非均匀网格研究后端，单独校准与均匀兼容网格的偏差，不通过接口相同便声称数值等价。

DensityProvider 是真正的数据流接口，可按砖块返回密度和 spin，不强迫在主机形成全局三维数组。设备数组通过统一后端接口传递，后续按实际生态支持 DLPack 等零拷贝适配；禁止虚构已支持 GPU 互操作。

### 4.1 输入路径

| 优先 | 输入 | 工作内容 |
|---|---|---|
| P0 | NumPy array / 人工密度 / Gaussian CUBE | 明确 header、符号、单位、网格起点、电子数 |
| P0 | PySCF molecular DM | 自行实现 adapter，按 tile 评估 AO/DM 得 rho；保持密度矩阵和 overlap 的电子数一致性 |
| P1 | VASP CHGCAR / AECCAR 系列 | 解析体积约定、PAW 全电子重建和 spin；以官方/原版语义为准 |
| P1 | WFX | Gaussian、ORCA 等生成的波函数与占据，AO/primitive 密度评估、ECP 信息 |
| P1 | CP2K/ORCA cube | 使用相应密度与有效核信息；不要自动把价密度当全电子 |
| P2 | PySCF periodic、XSF、其他 QM 结果 | PBC/k-point/磁性数据、非正交晶胞 |
| P2 | learned density | 非负性、电子数、空间分辨率及 out-of-domain 诊断 |

对于分子 AO basis，通常 rho(r)=sum_mn P_mn phi_m(r)phi_n*(r)，自旋分辨注意 P_alpha/P_beta；周期需 k 权重与复数共轭。DM trace 不等于非正交基组电子数，检查 Tr(P S)。

### 4.2 核电子重建是独立模块，不是细节

划分 all-electron 密度、valence-only、PAW 增广/重建密度；禁止二次添加已有 core density，禁止通过简单补电荷取代空间重建。对非小负值、总电子数不匹配、未知 ECP -> 返回显式错误。低幅度数值噪声的允许处理与补偿必须可追溯。

## 5. 架构选择：稀疏网格算子，而非 Python 套壳

### 5.1 三后端

1. **oracle backend：NumPy FP64**。结构清晰、无性能幻想，全量中间值；小体系可以枚举原子-网格对。
2. **CPU backend：C++/OpenMP**（或先以 NumPy + 编译 kernel），为无 GPU 系统、原版对照和精度验证。
3. **GPU backend：CUDA C++ 实现关键 kernel，JAX backend 先提供与 oracle 一致的表达用于 AD**。Python API 保持统一，后续用正式 FFI/custom_vjp 包装 CUDA 算子；先做正确性，避免过早维护两套优化内核。

构建推荐 CMake、pyproject、scikit-build-core、pytest。记录 CUDA 版本与适配的 SM；首期 NVIDIA 3090/4090 等消费卡及 CPU。不能假设 FP64 与数据搬运成本免费。

### 5.2 稀疏几何 IR

```text
Grid tiles (e.g. 8×8×8 or 16×8×4)
    -> candidate atoms + periodic images
    -> within-cutoff atom/grid incidences
    -> radial interpolation + reduction
```

- spatial cell list / tile-AABB broad phase：只向 tile 分配可能覆盖它的原子周期像。
- tile atom CSR：tile_ptr[T+1], atom_id[M_t], image_shift[M_t,3]；距离、radial bins/weights 可按 tile 重算或预算。
- 可选 grid point CSR / atom-sorted edge list：根据实际度数、带宽、显存和排序成本决定，不预存全量 N×G。
- PBC 不能仅用 minimum image：当 cutoff 大于半盒长时，同一主晶胞原子的多个像可参与同一网格点的 W；正确生成非正交晶胞像，积分后归并主晶胞原子。
- 同几何不同密度或同轨迹可能复用 cell list、grid/tile 几何；坐标变化需更新距离，超过 skin 时重建邻域。动态缓存必须不改变结果。
- 远离所有原子的 tile 仍要统计残余电子数，不把真空域中的密度无条件丢掉；覆盖不足报错或按已验证数值修正规格解决。

### 5.3 每阶段计算 DAG

```text
interpolate radial weights
   -> reduce per-grid W
   -> normalized partition (streaming)
   -> segmented reduction: populations + radial accumulators
   -> solve constraints per atom/radial bin
   -> next fixed stage
   -> optional final observables
```

核心 GPU kernel 列表：

| Kernel | 输入 / 产出 | 实现重点 |
|---|---|---|
| build_tile_lists | geometry/cell/grid -> CSR | 周期像、斜晶胞、skin |
| evaluate_denominator | w_A table + candidate list -> W | 同一 tile 内缓存、稳健求和 |
| partition_reduce | W/rho/weights -> N_A、radial stats | 按 atom/shell 分段归约；尽量不保存 rho_A 全场 |
| radial_reshape | shell stats -> profiles | 每原子小问题；先确定精确离散约束，再选择算法 |
| kappa_cycles | residual/derivative -> updated weights | 受限子问题，复现原规则；记录迭代 |
| integrate_observables | final fractions -> multipoles/overlap | 局部位移、稀疏原子对 |
| diagnostics | sums/residual -> report | 减少 host sync；debug/prod 双模式 |

给定网格 G 个点、局部有效 atom-grid pairs E、原子 N、径向 bin B、实际 charge cycles C：流式 stockholder 主路径预期为 O(C E) 加径向求解和邻域构建；显存 O(G + NB + tile candidate list) 或相应稀疏索引规模。固定局部密度、截断与网格分辨率且远离病态小晶胞时 E 近似线性增长。**没有承诺任意网格、任意密度都是 O(N)**；真空和周期像会改变常数及内存。

### 5.4 优化次序

- profile 优先：统计 W 创建、radial deposition、reshaping、κ 内循环、AO 评估、IO、HtoD/DtoH。
- GPU 全程常驻，阶段间只交换小径向数组和状态；多轨迹分桶按 shape/候选数打包，stream 并发。
- Stockholder 归约可融合；稀疏 tile 效率低时允许 CPU 路径或计算重排。
- 权重跨度大时使用缩放/对数求和；四次幂务必防止 underflow。W 为零但 rho 非零应报警。
- FP64 为参考和严格模式；逐核试验 fp32 距离/权重、fp64 累积或补偿求和。确定性模式采用固定归约顺序，生产模式提供误差边界而非承诺逐位一致。
- 不为 Tensor Core 生造 GEMM。本问题主要是局部网格和分段归约；只有 AO 评估或规整 batched contraction 有合理矩阵化时才用 GEMM。
- CUDA Graph 捕获稳定 shape 的固定阶段；κ 内循环变化及拓扑变化由单独调度处理。

## 6. 可微路线：为什么比“再写 Python”更有价值？

### 6.1 先定义导数的数学含义

```math
\mathbf q=F_{\mathrm{DDEC6}}[\rho,\mathbf R,\text{cell};\mathcal D_{\mathrm{ref}}].
```

需要的不是对最终固定权重的一次积分求导，而是完整七阶段的响应：

```math
Dq[D\rho,D\mathbf R,D\mathrm{cell}]
\quad\text{及}\quad
\left(\frac{\partial q}{\partial\rho}\right)^\top\bar q.
```

固定几何/网格与参考数据库时，库存权重的局部变分为：

```math
\delta p_A=(\delta w_A-p_A\delta W)/W,\qquad
\delta\rho_A=p_A\delta\rho+\rho\delta p_A.
```

必须传播两次 reference charge、插值、conditioning、radial projections、尾部约束以及 κ 子问题的导数。如果只是 stop_gradient(w_A)，只能叫 frozen-partition derivative。

### 6.2 Exact AD 与 smooth research 分轨

**DDEC6-AD（原方法导数）**

- 普通算子交给 JAX AD / custom JVP-VJP。
- 固定 active set 时，将径向约束问题写作 KKT 系统 F(x,lambda;theta)=0，可求 d[x,lambda]/dtheta=-F_x^{-1}F_theta；反向只解转置线性系统，不形成完整 Jacobian。
- 七阶段链式传播；必要时使用 checkpoint / 重计算，避免将每次全网格迭代状态都存入显存。
- κ 子问题使用正确的约束响应及收敛诊断；若近退化则返回带条件数/活动集警告的结果。
- 硬半径、参考表节点插值、bin assignment、活动约束切换、拓扑变化都可能不可微。严格模式明确只保证规则区域/分段导数；使用单侧差分、换活动集测试和梯度标识。

**DDEC6-inspired smooth variant（另立名称）**

- 验证连续 radial interpolation、平滑 compact-support cutoff、平滑 bin splatting，或正则化约束求解。
- 确保分区归一、总电荷及密度重构约束。
- 检查与 exact 版 q/ESP/化学趋势的偏移，以及跨拓扑的梯度连续性和能量守恒。
- 平滑导致变更方法，不能对外称其为原版精确 DDEC6；与严格版并存。

### 6.3 PySCF、JAXPBSA、OpenMM 的接入点

1. **PySCF adapter**：密度矩阵直接到电子密度，再到电荷/多极矩，输出电子数检查、GPU 数据复用能力。先固定密度求分区导数，SCF 响应是独立工作。
2. **JAXPBSA**：用 DDEC6(-AD) charge / multipole 构建可微电荷输入，求溶剂能梯度。若 PB 的电荷模型或边界条件不同，明确 adapter。
3. **OpenMM / ML-MM**：离线参数或稀疏更新先行；再研究 on-the-fly 电荷派生。电荷更新不能随意替换相互作用而不考虑能量。
4. **ML density**：输出可微物理约束的监督电荷、密度分区、响应标签，训练具有电荷守恒的模型。
5. **ABFE/RBFE**：沿 lambda 或反应路径研究电荷响应，此为后续研究，特别检查净电荷、长程静电和热力学一致性；不将快速电荷重算直接等同可用的炼金哈密顿量。

如果 U=U(R,q(R))，完整经典力包含

```math
-\frac{dU}{dR}
=-\left.\frac{\partial U}{\partial R}\right|_q
-\frac{\partial U}{\partial q}\frac{dq}{dR}.
```

这里 dq/dR 又含电子密度响应与网格/周期边界变化；DDEC6 本身不是能量泛函最小化使所有响应项自动消失。要把它用于 MD，需要能量守恒/有限差分、MTS 误差以及分区与 SCF 响应的完整测试。

## 7. 派生功能与科学路径

| 功能 | 里程碑 | 关键约定 |
|---|---|---|
| NAC + radial populations | M1 | 电子数、符号、核价定义 |
| atomic dipole/quadrupole、radial moments | M2 | 以各原子为原点，电子负号；quadrupole 的 traceless/convention 与 Chargemol 对照 |
| Hirshfeld / CM5 | M2/M3 | 单独 API，CM5 参数来源/授权 |
| DDEC spin partition | M3 | 标量/矢量自旋，局部模长限制及总自旋守恒；不同于 charge stage |
| DDEC bond order | M3 | Part 3/4 定义、重叠稀疏原子对、周期像及双计数 |
| QDR | M4 | 按 2025 参考方法，验证输出点电荷与原多极矩的 ESP；不可与 DDEC6 NAC 混名 |
| charge penetration / multipolar electrostatics | M4+ | 利用 radial density，而非用原版电荷作为唯一输出；物理模型独立验证 |
| learned charge density + differentiable AIM | M5+ | 电荷守恒、响应度量、与 SCF/高水平密度的比较 |

不把 QDR、极化率或色散系数列为首版核心依赖；模块化逐项做完，比一次重写整个 Chargemol/QDR 生态更合理。

## 8. CLI 与用户 API

示意（计划接口，不是当前可运行命令）：

```bash
densityforge reference inspect --path /path/to/atomic_densities
densityforge analyze water.cube --ref /path/to/refdb --backend cpu --mode exact -o out/
densityforge analyze CHGCAR --core-source metadata.json --backend cuda --mode exact -o out/
densityforge validate --suite molecule --reference chargemol --manifest fixtures.toml
densityforge benchmark --cases cases.toml --backend cuda --report bench.json
```

```python
from densityforge import partition, from_pyscf

system, density = from_pyscf(mol, dm, grid_spec=grid)
result = partition(system, density, reference=refdb, backend="cuda", mode="exact")
print(result.charges, result.diagnostics)
```

输出：
- 默认 NPZ/HDF5 + JSON metadata（逐步状态 debug 可另存）。明示单位、版本、算法、参考数据库哈希、输入哈希。
- Chargemol-compatible XYZ 文本导出适配器；不要求用户为了分析去修改固定文件名。
- JSONL batch results、每案例诊断、异常错误码。
- C ABI/C++ SDK 后置，必要时给 OpenMM/其他引擎；Python/JAX API 先稳定。

## 9. 仓库目录

```text
densityforge/
  pyproject.toml
  CMakeLists.txt
  README.md
  CITATION.cff
  LICENSE                 # 待法务/来源审计后确定
  docs/
    design.md
    specs/
      ddec6_equation_map.md
      density_ir.md
      refdb_format.md
      grid_and_pbc.md
      exact_profile.md
      derivative_contract.md
    adr/
  src/densityforge/
    api.py
    density/
    reference/
    algorithms/
      ddec6.py
      conditioning.py
      reshaping.py
      spin.py
      bond_order.py
    backend/
      numpy_ref/
      cpu/
      jax/
      cuda/
    adapters/
      pyscf.py
      cube.py
      vasp.py
      wfx.py
    observables/
    validation/
    cli/
  native/
    include/
    cpu/
    cuda/
  tests/
    unit/
    property/
    regression/
    integration/
    gradcheck/
  fixtures/
    manifest.toml          # 资产来源、是否允许再分发、哈希
    synthetic/             # 自有数据
  bench/
  scripts/
  third_party/
    notices/               # 仅许可声明，不存未经授权数据
```

## 10. 验证矩阵：先科学正确，再谈速度

### 10.1 分层验收（拟定的工程门槛，不是实测）

| 级别 | 用例 | 验收目标 |
|---|---|---|
| T0 algebra | 单原子、两中心、人工高斯、已知相同权重、PBC 原子像 | 非负分区，Σp=1，局部电子密度重构；FP64 归约误差按规模设限 |
| T1 reference | 同一 reference DB、相同 mesh 的 Chargemol 小分子 | NAC MAE ≤ 1e-4 e、max ≤ 1e-3 e 初始目标；诊断 stage-by-stage 差异 |
| T2 numerical | 网格加密、移动原点、分子旋转、交换同类原子、扩大真空 | 离散误差随加密收敛；等价原子不出现不合理分裂 |
| T3 periodic/cores | NaCl、MgO、小/斜晶胞、PAW/ECP、金属 | 电子数守恒、晶胞复制/平移不变性；同定义输入的跨程序对照 |
| T4 implementation | NumPy vs. CPU/CUDA FP64，同离散输入 | 目标 max charge error ≤ 1e-6 e；原版差异单独统计 |
| T5 derivatives | 随机方向 density perturbation、坐标扰动、active-set 稳定条件 | 中心差分收敛趋势；初始相对误差 ≤ 1e-4，近零以绝对误差和尺度处理 |
| T6 chemistry | ESP RMS/MAE、形变/构象稳定性、核电子归属 | 与原版及不同分区方法对照；准确度变化需报告而非仅比 q |
| T7 MD research | 可微/更新电荷动力学 | 能量有限差分、NVE drift、更新频率/步长误差，完整能量定义 |

对总电荷误差区分 density integral 与 partition error：
- 分区守恒 ΣN_A 与实际网格积分应相符；FP64 小体系目标 1e-8 e 量级（大体系按归约尺度报告）。
- 仪器数据/离散网格积分与理论总电子数的误差另报，不能通过最后强制移动每个 q 抹去误差。
- 对输入电子数采取拒绝阈值/明确修正模式；以原版 density correction 的规格为准。
- Strict compatibility 的误差门槛在 M0/M1 依据原版输出精度与网格一致性确认；不同密度来源的差异不能算后端误差。

### 10.2 体系清单

- 单原子 C/O/Na；离子 Na+, Cl-；H2、H2O、NH3、CO2、CH4、苯、甲酸/乙酸根、甲酸铵、肽片段。
- 异构和构象：同一羧酸、酰胺、二肽、氢键二聚体的几何扫描。
- 磁性：triplet O3（py-chargemol 文档有可参考的公开示例）、O2 与一个含 d 电子系统；先验证真实输入与相同电子态。
- 固体：NaCl、MgO、Si、quartz、小晶胞和斜晶胞；加入含过渡金属的测试。
- 大体系：水团簇、蛋白口袋 QM 区域、较大晶体、不同真空比例；规模控制以密度网格成本为主。
- 参考来源：Part 2/其 ESI、合法生成的 PySCF/其他数据、原始程序自带测试经许可审计后作为本地 oracle。不要拿不同 functional/basis 的原子电荷直接作为实现等价的唯一判据。

### 10.3 性能矩阵

| 维度 | 建议设置 |
|---|---|
| CPU | Chargemol OpenMP 1/8/16/32 threads（关闭其他占用）、py-chargemol NumPy/Numba、我们的 CPU |
| GPU | 现有 RTX 3090/4090；若可用再测计算卡作为 FP64 对照 |
| 规模 | N 约 10/100/1000 atoms，G 约 1e5/1e6/1e7；真实体积/网格间距一同记录 |
| Batch | 1/8/32/128 条构象，按 VRAM 调整 |
| Precision | FP64、mixed，严格模式分别给误差 |
| 指标 | wall time、E/s、peak memory、I/O、编译与 warm-up、质子/原子电荷误差、完整端到端时间 |

报告三个边界：相同已加载密度的 partition only、密度构造加分区、文件输入端到端。冷启动/编译时间与 steady state 分开。原版输出字段较多时，需让比较双方计算同一组量；不能拿只算 NAC 的 GPU 与全功能原版直接宣布倍数。

初期目标：后端精度过关后，大网格 partition-only 尝试在消费级 GPU 上达到相对于合理多线程 CPU 的数倍加速，批处理更高吞吐；**10× 等仅是假设/优化目标，没有当前 benchmark 证据**。以测出的内存峰值、负载区间和正确性共同决定是否继续。

## 11. 实际施工计划

### M0 — 规格与 oracle（建议 1–3 个工作日）

- [ ] ADR-0001：选择独立实现、算法复现/扩展两条线；记录许可问题。
- [ ] 下载官方 3.5 压缩包并记录校验和，独立构建/运行；保留命令行、环境、输出与计时。
- [ ] 阅读 Part 1 + ESI、Part 4 + ESI、2022 correction，制作逐公式表。
- [ ] 审计 reference DB 格式、核电子数据、插值、charges range、径向参数。
- [ ] 查 py-chargemol、cclib 的版本、原版等价程度、公开验证集；作为对照而非代码来源。
- [ ] 生成 H2O/NaCl/小人工密度的 golden evidence（允许共享的资料与本地专用 oracle 分开）。
- [ ] 锁定 exact profile 的积分与数据语义。
- Gate：能用原版重跑同一案例；所有算法关键常量和输入单位有证据；许可未明的数据不入 Git。

### M1 — CPU 数学基线（建议 4–10 个工作日）

- [ ] Density IR、reference loader、CUBE、grid correction/core reconstruction policy。
- [ ] 实现普通 stockholder、reference-charge 两阶段、径向球平均、归一化，逐阶段 trace。
- [ ] 实现 constrained conditioning、两种 tail reshape、κ 子循环；独立小 QP/KKT oracle。
- [ ] 补全七阶段，做同输入 atom map 与 NAC 比较。
- [ ] 测试分子和离子、等价原子、PBC 基础（含多像）。
- Gate：T0/T1 达标；T2 的主要误差来源已厘清；严格模式不会自动 fallback 到经验电荷。

### M2 — GPU 与 PySCF（建议 1–3 周）

- [ ] tile adjacency / sparse kernel / deterministic reduction。
- [ ] 支持 batch 与 density provider；驻留设备、多 stream、显存预算。
- [ ] GPU 对照 CPU 每阶段和最终值；同 reference/grid。
- [ ] PySCF molecular adapter、dipole/quadrupole/radial moments。
- [ ] 用 profiler 找主要 bottleneck，发布可复现 benchmark。
- Gate：T4 达标，运行速度在实际大体系有意义；若加速不成立，检测 AO/IO 瓶颈并调架构，不虚报。

### M3 — 广泛输入与完整可用性

- [ ] PAW/ECP、VASP、WFX，斜晶胞、spin 和 bond order。
- [ ] HORTON/MBIS/RESP 等科学比较；分子与晶体交叉验证。
- [ ] 安装包、CI、完整诊断与文档。
- Gate：T3/T6 和完整测试通过；失败输入有清晰错误原因。

### M4 — 可微核心（建议 M1 之后并行验证数学，不阻塞 M2）

- [ ] JAX 参考表达，density-only JVP/VJP。
- [ ] 固定活动集 KKT solver 自定义反向与数值验证。
- [ ] 原子坐标、晶胞与密度响应；拓扑变化和不可微边界标识。
- [ ] PySCF/DM 与 JAXPBSA 双向数据接入；演示 electrostatic objective gradient。
- [ ] 独立 smooth variant；明确 exact vs smooth 的 benchmark。
- Gate：T5 达标；电荷守恒的一阶导数核对，扰动固定电子数时 sum(dq)=0；解释非零/不规则情况。

### M5 — 论文与应用（另行择优）

- [ ] QDR/force-field export，蛋白/配体或材料案例。
- [ ] charge-penetration/multipoles 与 PB/MM 静电耦合。
- [ ] 非平衡/炼金或 MD 中的电荷响应；能量守恒。
- [ ] 论文与 benchmark 数据归档。

时间区间是计划用的预估，实际取决于 reference 数据、ECP/PBC 兼容与数值差异；M0 验收后再调整。

## 12. 第一批提交（真的可以开工）

| PR | 标题 | 最小验收 |
|---|---|---|
| 0001 | repository/bootstrap + source audit | 许可证风险记录、reference version manifest、CI |
| 0002 | DensityGrid/System + units | 人工 Gaussian 密度积分、坐标转换、metadata 测试 |
| 0003 | reference DB abstraction + inspection | 用户提供 DB 的解析校验、密度积分/范围、哈希 |
| 0004 | brute-force stockholder NumPy oracle | 全局与逐点守恒、单原子、双中心 |
| 0005 | seven-step state machine, stage 1/2 | q_ref1/q_ref2、Hirshfeld、trace 与原版 |
| 0006 | radial accumulator + constrained conditioning | 合成径向 QP 的最优性与质量约束 |
| 0007 | tail reshape + kappa branches | 可行性与粒子数、阶段诊断 |
| 0008 | golden DDEC6 regression | 原版同输入的 H2O 等案例；原版合法独立运行 |
| 0009 | sparse tile CPU backend | 无 N×G 密集数组；PBC/多像正确性 |
| 0010 | GPU denominator / accumulate | 精度一致、profile 记录 |

**不要第一天就堆十个 backend、格式或论文功能。** 前四个 PR 目标是有单位、守恒、数据证据的 Stockholder 内核；第八个 PR 才能宣称我们已经有可验证的核心 DDEC6 路径。

## 13. 可能的论文拆分

### Paper A — 现代 DDEC6 数值基础设施

贡献：忠实复现的现代数据模型、GPU 流式/稀疏分区、统一 QM 输入、分子/周期可复现验证、真实性能曲线。单纯换语言对于方法学论文通常不足，加速要用算法/数据布局证明并展示实际科学任务。

候选定位：JCTC、JCIM、CPC 或软件类期刊；选择取决于创新和验证强度。

### Paper B — Differentiable Density Partitioning and Charge Response

贡献：分区的分段可微结构、约束 KKT 导数、可测试的 AD 算法、原子电荷/多极矩对密度与几何响应，展示可微电势或介电能优化。若完整导数的查新与数学证明达标，可独立于纯 GPU 工程论文。

### Paper C（条件性）— Density-to-Electrostatics Bridge

利用可微多中心电子密度模型、charge penetration、多极矩以及 JAXPBSA 或 ML/MM 耦合。只有补上能量一致性和真实应用贡献才另稿；否则并入 Paper B。项目本身不保证发表。

## 14. 风险及停止条件

| 风险 | 规避策略 |
|---|---|
| 数据表无法再分发 | 用户本地 DB；独立生成许可清晰的数据并独立 benchmark |
| 原版多个版本难等价 | 冻结 3.5；逐阶段 trace、同密度同网格；版本差异另记录 |
| 复现只做到 Hirshfeld/ISA | 严格遵循 14 Lagrangian 顺序及约束；不给未完成原型贴 DDEC6 标签 |
| CUDA 归约瓶颈/VRAM | tile-local reduce、稀疏布局、批处理、串流；正确性不因误差阈值放松被牺牲 |
| 可微性在约束切换处失效 | 识别活动集并报告；一致性研究用独立平滑变体 |
| 电子密度昂贵 | 分开 benchmark AO 与 partition；GPU AO provider，不能把两个成本混淆 |
| ECP/PAW 结果错误 | metadata 失败硬报错；核电子数与原版校验，拒绝猜测 |
| 现成实现抢先 | M0 持续查新；重点定在性能和数学响应，而非语言迁移 |
| 输出不能直接用于力场 | QDR/RESP/ESP 对照、重新参数化与能量一致性测试 |

## 15. 参考资料与施工入口

### 原始论文（优先阅读全文及 ESI）

1. T. A. Manz, N. Gabaldon Limas, *Introducing DDEC6 atomic population analysis: part 1. Charge partitioning theory and methodology*, RSC Adv. 2016, 6, 47771–47801. https://doi.org/10.1039/C6RA04656H 。包含七步、参考电荷、conditioning、weighted spherical average、尾部约束。
2. Part 1 Correction (2022), RSC Adv. 12, 14384. https://pmc.ncbi.nlm.nih.gov/articles/PMC9096813/ 。Eq. 25 勘误。
3. N. Gabaldon Limas, T. A. Manz, *Part 2. Computed results for a wide range of periodic and nonperiodic materials*, RSC Adv. 2016, 6, 45727–45747. https://doi.org/10.1039/C6RA05507A 。用于科学测试和跨方法对照。
4. T. A. Manz, *Part 3. Comprehensive method to compute bond orders*, 2017. https://doi.org/10.1039/C7RA07400J 。Bond order 模块。
5. *Part 4. Efficient parallel computation of net atomic charges, atomic spin moments, bond orders, and more*, 2018. https://doi.org/10.1039/C7RA11829E ; 开放全文 https://pmc.ncbi.nlm.nih.gov/articles/PMC9077577/ 。14 个 Lagrangian、并行策略、密度修正规程和补充子例程。
6. A. C. Escobosa, T. A. Manz, *How well do various QM-derived net atomic charges reproduce the electrostatic potential surrounding a material across multiple geometric conformations?*, 2025. https://doi.org/10.1039/D4RA07900K 。QDR 后续研究与 ESP 比较。
7. 方法早期预印本（仅辅助历史）：https://arxiv.org/abs/1512.08270 ；正式规格以期刊版及勘误为准。

### 软件与许可

- 官方文件：https://sourceforge.net/projects/ddec/files/
- Chargemol 3.5 发行包：https://sourceforge.net/projects/ddec/files/chargemol_09_26_2017.zip/download
- 非官方 GitHub 构建镜像：https://github.com/berquist/chargemol
- conda-forge 配方许可证（仅审计线索，需要查看官方包原文）：https://github.com/conda-forge/chargemol-feedstock/blob/main/recipe/LICENSE
- Python 复现：https://github.com/LouieSlocombe/py-chargemol ; https://pypi.org/project/py-chargemol/1.4.0/
- cclib DDEC6：https://cclib.github.io/methods.html
- DensPart：https://github.com/theochem/denspart

---

## 16. 最终项目边界（初稿冻结）

**第一个正式版本必须能在不调用 Chargemol 可执行文件的情况下，凭自身算法实现 DDEC6 电荷；保留原程序作为验证 oracle。**

**不是把七轮做成一次神经网络推理，也不是用另一个分区法近似而仍称 DDEC6。**  
**独立实现首先拿科学正确性，然后拿 GPU；真正有研究价值的部分是把电荷分区变成可嵌入并可求导的物理算子。**

当前已调查公开论文/软件与许可线索；尚未下载和运行原始压缩包、检查真实参考密度数据、做实现/数值对照或性能测试。所有工程指标与项目名均为拟定方案。
