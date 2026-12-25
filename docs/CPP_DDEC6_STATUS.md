# C++ DDEC6 主路径状态

日期：2026-12-24  
状态：可运行的独立 C++ 候选实现；通过单元测试、ASan/UBSan 和五个 Chargemol 3.5 对照案例。**尚未证明与 Chargemol 在所有输入上严格等价。**

## 1. 当前已实现

- CUBE 读取、仿射网格积分、周期图像枚举。
- Chargemol 格式参考原子密度加载、径向 profile 预处理、分数电荷插值与核密度重建。
- Hirshfeld/stockholder 分区及 localized-power 分区。
- DDEC6 七阶段候选主路径，输出 NAC、参考电荷、阶段 trace、径向密度和诊断。
- CLI：`version`、`reference inspect`、`stockholder`、`ddec6`、`analyze --mode exact`。
- 单元测试与独立 oracle 回归脚本。

主要入口：

- `include/densityforge/ddec6.hpp`
- `src/ddec6.cpp`
- `apps/densityforge.cpp`
- `scripts/validate_cpp_ddec6.sh`
- `scripts/validate_cpp_ddec6_cases.py`

## 2. 本轮修改

### 2.1 多案例真实 oracle 回归

新增 `scripts/validate_cpp_ddec6_cases.py`。脚本自行生成归一化 Gaussian CUBE 密度，在独立目录中分别运行 Chargemol serial 和 DensityForge，再比较 NAC。生成数据不复制 Chargemol 源码或参考数据库。

| 案例 | 输入类型 | C++ NAC | Chargemol NAC | 最大绝对误差 |
|---|---|---|---|---|
| `neutral_hf` | 中性、非周期、全电子 | `[-0.019169624, +0.019169624]` | `[-0.019170, +0.019170]` | `3.7615e-7` |
| `cation_h3` | 非周期、全电子、净电荷 `+1` | `[0.201404170, 0.201404170, 0.597191659]` | `[0.201404, 0.201404, 0.597192]` | `3.4056e-7` |
| `periodic_nacl` | 周期、价电子输入、显式核电子 `10,10` | `[-5.650279e-6, +5.650279e-6]` | `[-6e-6, +6e-6]` | `3.4972e-7` |
| `cation_na2_kappa` | 非周期、价电子输入、净电荷 `+1`、偏置密度 | `[1.67e-15, 1.0]` | `[0.0, 1.0]` | `1.7764e-15` |

四个案例均满足七阶段完成、电荷守恒和电子数归一化断言。`cation_na2_kappa` 还验证了 10 次 κ 更新和 17 条阶段 trace，与 Chargemol 的迭代轨迹一致。

### 2.2 输入校验修复

`src/ddec6.cpp` 现在提前拒绝：

- `max_iterations < 7`；
- 非有限或非正 `charge_tolerance`；
- 非正价电子数；
- 全零密度导致的非法归一化；
- 不同原子参考 profile 的壳层数或截断半径不一致。

最后一项修复了一个潜在的径向壳层越界风险：旧实现按最后一个原子的壳层数建立几何，却可能索引另一个原子更长 profile 的第 `nshells` 个元素。

### 2.3 单元测试

`tests/test_ddec6.cpp` 累计新增 8 个测试，覆盖上述失败模式、精确七阶段 trace、带电单原子电荷守恒、关闭径向输出、κ 内循环和负密度截断；`tests/test_reference.cpp` 扩展了核心重建测试。测试总数从 20 增至 28，周期几何回归增至 33，QP/KKT 回归增至 37，双模式与零壳处理增至 40，ESI 边界回归增至 45，WFX 回归增至 46，VASP 回归增至 48。

### 2.4 κ 内循环修复

`cation_na2_kappa` 轨迹对比发现：Chargemol 的 `update_kappa` 一旦置为真，会保持到电荷变化足够小时才关闭；旧 C++ 实现每轮强制重置，导致只有 4 次 κ 更新和 11 条 trace。修复 `src/ddec6.cpp` 后，该案例得到 10 次 κ 更新、17 条 trace，最终 NAC 误差降至 `1.78e-15`。

### 2.5 水分子误差根因

水分子 CUBE 含 115,544 个负密度点，负密度积分为 `-1.0093592054345519e-4`。Chargemol 先将负价密度截为 0，再补核心密度；旧 C++ 在核心重建后直接使用带负值的网格，造成 Stage 1 normalization 和后续电荷偏差。

现在 `src/core.cpp` 在核心重建前截断负密度并保存高精度诊断，`src/ddec6.cpp` 对直接输入的全电子网格也执行相同截断。水分子 NAC 最大误差从 `2.09e-5` 降至 `4.85e-7`，达到 Chargemol 六位小数输出的舍入精度。

### 2.6 文档与规格整理（2026-12-24）

新增 `README.md`、`docs/README.md`、`docs/specs/ddec6_equation_map.md` 和 `docs/specs/exact_profile.md`。文档明确区分：

- 当前可运行的 C++ 能力与长期 Python/JAX/CUDA 设计；
- Chargemol 对照结果与严格 DDEC6-exact 证明；
- 已实现、已对照、待映射和计划中的功能。

同时修正了 M0 文档中已经过时的 PR 0002–0004 待办，并在长期设计文档顶部加入当前实现入口。

### 2.7 周期几何与 stockholder 径向网格校验（2026-12-24）

新增 5 个回归测试：

- 非正交晶胞的周期图像与独立暴力枚举一致；
- 部分 PBC 的非周期轴不产生平移；
- 恰好位于 cutoff 的周期图像被排除；
- 非正交晶胞 stockholder 分区与逐点暴力 `rho*w_A/W` 一致；
- stockholder 拒绝不同截断半径或壳数的参考径向网格。

`src/stockholder.cpp` 现在与 DDEC6 主路径一致，要求所有原子使用公共参考径向网格，避免静默采用最后一个原子的 cutoff/壳数而产生错误几何。

### 2.8 径向 QP/KKT oracle 与 Lagrangian 映射（2026-12-24）

新增 `tests/reshaping_qp_oracle.hpp`：对 1–7 个正径向壳枚举活动集并直接解 KKT 系统，输出密度、拉格朗日乘子、目标函数、积分残差和 KKT 残差。

新增 `monotonic_decay_reshape_qp`：对式 (61) 的正密度、正壳权离散化，用加权 PAVA 求单调投影，再按标量恢复电子数。该路径与独立 oracle 在 3 个固定案例和 12 组确定性案例上一致。

同时确认：现有 Chargemol 兼容 `monotonic_decay_reshape` 满足积分、非负和单调约束，但并不最小化式 (61) 的离散 QP。主路径暂不切换，以保留已建立的 Chargemol 数值兼容性。

`docs/specs/ddec6_equation_map.md` 已补齐 Part 4 Table 2 的 14 个 Lagrangian 映射：`F1–F7`、`hI`、Stage 4–6 的 `hII/hIII`，并记录 2022 Eq. 25 勘误。

### 2.9 Reshaping 双模式与五案例 A/B（2026-12-24）

新增 `MonotonicReshapeMode` 和 CLI `--reshape chargemol|qp`：

- 默认 `chargemol`：保留既有 Chargemol 兼容根求解；
- 可选 `qp`：使用加权 PAVA 的严格离散 QP 解；
- JSON 新增 `final_profiles`、`radial_density` 和 `monotonic_reshape` provenance。

QP 路径泛化到真实 DDEC6 输入：支持零权壳和零密度壳。零权壳取内侧活跃壳值、尾部置零；零密度正权壳强制为零。

新增 `scripts/compare_reshaping_paths.py`，对官方水分子和 4 个合成案例运行 A/B。关键结果：

| 案例 | NAC 最大差 | trace 数 兼容/QP | κ 更新 兼容/QP |
|---|---:|---:|---:|
| HF | `1.11e-16` | `7/7` | `0/0` |
| H3+ | `2.22e-16` | `7/7` | `0/0` |
| NaCl | `2.16e-7` | `7/7` | `0/0` |
| Na2+ κ | `2.35e-3` | `17/7` | `10/0` |
| CP2K 水 | `1.21e-6` | `7/7` | `0/0` |

决策：默认继续使用 `chargemol`；QP 仅作为显式可选模式。详细证据见 [`specs/reshaping_ab_results.md`](specs/reshaping_ab_results.md)。

### 2.10 ESI 边界与 P2 数值回归（2026-12-24）

新增 `docs/specs/refdb_format.md` 和 `docs/specs/grid_and_pbc.md`，冻结当前参考库预处理、壳索引、零值阈值、空壳、低密度、cutoff 和 PBC 语义。

新增 5 个边界测试：`r=0`/cutoff、低密度未覆盖点、兼容 reshape 零权壳规则、tail reshape 零权壳规则、参考 profile 单调化与归一化。

新增 `scripts/validate_numerical_invariance.py`，P2 结果：

- NaCl 1×1×1 vs 2×2×2 最大 NAC 差 `4.44e-15`；
- 原点平移最大差 `1.05e-4 e`；
- 网格加密差 `1.73e-4 → 2.42e-5 e`；
- HF 真空比例最大差 `2.53e-7 e`；
- 低密度尾部案例完成七阶段且电荷守恒。

详细结果见 [`specs/numerical_invariance_results.md`](specs/numerical_invariance_results.md)。

### 2.11 WFX 首版与 ozone 回归（2026-12-24）

新增 `include/densityforge/wfx.hpp`、`src/wfx.cpp` 和 `tests/test_wfx.cpp`，支持非周期全电子 GTO WFX、Cartesian s/p/d/f、MO 密度评估、紧芯 voxel 解析积分和解析核心电子归属。

CLI 新增：

```bash
densityforge ddec6 input.wfx --ref REFDB \
  --grid-spacing 0.1 --grid-padding 6
```

默认核心 cutoff：closed-shell `8.0`，open-shell `5.0`，可用 `--wfx-core-cutoff` 覆盖。

新增 `scripts/validate_wfx_ozone.py`，官方案例结果：

| 案例 | 最大 NAC 误差 | 积分 |
|---|---:|---:|
| ozone+1 | `2.90e-4 e` | `22.99998 e` |
| ozone singlet | `3.17e-3 e` | `23.99985 e` |

详细支持范围与限制见 [`specs/wfx_format.md`](specs/wfx_format.md)。

### 2.12 VASP/PAW 首版与 NaCl 回归（2026-12-24）

新增 `include/densityforge/vasp.hpp`、`src/vasp.cpp` 和 `tests/test_vasp.cpp`，支持：

- VASP5 显式元素行与 VASP4 仅原子数 header；
- CHGCAR/AECCAR0/AECCAR2 网格与晶胞解析；
- POTCAR `ZVAL` 核心电子元数据；
- AECCAR0 逐原子核心密度校正；
- AECCAR0 缺失时参考库核心重建。

新增 `correct_core_density`，复用核心密度分配/修正迭代，将 AECCAR0 校正到 POTCAR 目标核心电子数。

新增 `scripts/validate_vasp_nacl.py`，官方案例结果：

| 案例 | 最大 NAC 误差 | 积分 |
|---|---:|---:|
| VASP4 NaCl | `3.07e-4 e` | `28.0223 e` |
| VASP5 NaCl | `3.07e-4 e` | `28.0223 e` |

详细支持范围与限制见 [`specs/vasp_format.md`](specs/vasp_format.md)。

### 2.13 Exact profile 门槛与 CPU 基线（2026-12-24）

P5 评估结论：当前不通过严格 DDEC6-exact 冻结门槛，继续保留 `chargemol_3_5_exact_candidate`。主要缺口是 WFX occupancy correction、VASP pseudodensity correction、Part 1 ESI 剩余逐式审计和更广泛真实 QM 回归。详见 [`specs/exact_profile_gate.md`](specs/exact_profile_gate.md)。

DDEC6 新增阶段计时 diagnostics：`geometry_seconds`、`stage1_2_seconds`、`conditioning_seconds`、`iteration_seconds`、`total_seconds`。

新增 `scripts/benchmark_cpu.py`，首轮中位数：

| 案例 | Wall | RSS | DDEC6 合计 |
|---|---:|---:|---:|
| CP2K 水分子 | `3.676 s` | `180.4 MiB` | `1.531 s` |
| HF CUBE | `1.304 s` | `67.9 MiB` | `0.351 s` |
| VASP5 NaCl | `1.962 s` | `108.9 MiB` | `0.696 s` |
| WFX ozone+1 | `25.594 s` | `196.1 MiB` | `1.500 s` |

结论：WFX 瓶颈在密度生成；水分子 DDEC6 瓶颈在 geometry。详见 [`specs/cpu_baseline.md`](specs/cpu_baseline.md)。

WFX 网格点评估和紧芯 pair-voxel 修正均已支持 `--threads N`。ozone+1 独立 3 次中位数：1 线程 `23.76 s`，8 线程 `8.77 s`，加速 `2.71×`，数值逐项一致。下一优化目标为 DDEC6 geometry 与输入/核心重建固定开销。

DDEC6 geometry 已改为周期像预计算 + 网格分数坐标 AABB 枚举。NaCl 上 1,072,786 条 incidence 与旧实现逐项一致；水分子 geometry 从 `0.965 s` 降至 `0.273 s`，DDEC6 合计从 `1.531 s` 降至 `0.909 s`，NAC/oracle 不变。下一瓶颈为输入解析与核心重建。

核心密度重建/校正的 contribution 构建也已 AABB 化。水分子 wall 从 `3.751 s` 降至 `3.422 s`，DDEC6 合计从 `0.909 s` 降至 `0.803 s`，水分子/VASP oracle 不变。下一候选为参考库加载与文件解析。

CUBE 密度读取已改为缓冲 + `from_chars`：水分子解析 `1.526 → 0.428 s`，端到端 `3.422 → 1.840 s`；HF 解析 `6.395 → 0.211 s`。参考库加载仅 `0.11–0.12 s`，保持串行。所有 oracle 数值不变。下一项为 VASP 密度解析优化。

VASP 密度读取已改为缓冲 + `from_chars`，CHGCAR/AECCAR2/AECCAR0 解析分别降至 `0.033/0.033/0.049 s`。geometry 增加 75% AABB 覆盖阈值回退：VASP geometry `0.167 s`，水分子 `0.236 s`，oracle 数值不变。

核心密度 contribution 也加入 75% AABB 覆盖回退：VASP wall `2.749 → 1.983 s`，水分子保持 `1.837 s`，oracle 数值不变。

`partition_profiles` 已合并重复全网格积分扫描，减少每次调用的额外遍历；水分子/VASP/WFX oracle 数值不变。

localized power=4 已改为乘法快速路径：水分子 Stage 1–2 `0.289 → 0.159 s`，VASP `0.324 → 0.079 s`，wall 分别降至 `1.646 s`/`1.617 s`，oracle 数值不变。

`partition_profiles` 已增加预验证路径，DDEC6/stockholder 跳过重复全网格 `validate()`：水分子 wall `1.474 s`，VASP `1.694 s`，公共 API 默认校验保持不变，oracle 数值不变。

WFX 线程扩展性复测：1/8/16/32 线程 wall 为 `23.76/8.77/5.20/3.62 s`，32 线程加速 `6.56×`，RSS 稳定且数值逐项一致。建议大网格 WFX 使用 16–32 线程，默认仍为 1。

### 2.14 CUDA CSR 后端原型（2026-12-24）

新增可选 CUDA backend：grid/atom-shell CSR 固定顺序归约，FP64、无 atomic。CPU 默认不变，CUDA 构建测试 `49/49`，CPU 构建 `48/48`。

数值对照：HF 最大 NAC 差 `7.55e-15`，水分子 `4.60e-13`，VASP NaCl `8.70e-12`。当前 CUDA 端到端慢于 CPU，瓶颈是重复 CSR 构建、device 分配和全网格传输；GPU kernel 合计约 `0.274 s`，DDEC6 主机阶段 `1.724 s`。

Nsight Compute 因 `ERR_NVGPUCTRPERM` 无法采集，未绕过权限。详见 [`specs/cuda_baseline.md`](specs/cuda_baseline.md) 与 `profiling/ddec6_cuda_csr_baseline/REPORT.md`。

CUDA workspace 复用后：HF wall `1.47 → 1.17 s`，水分子 `3.25 → 2.10 s`，VASP `3.56 → 2.48 s`，数值误差保持不变。剩余瓶颈为每 stage 的完整诊断数组回传。

DDEC6 改用轻量 CUDA 诊断后，水分子 5 次中位数 wall `1.94 s`，DDEC6 内部耗时 `0.913 s`；HF 内部耗时 `0.564 s`。公共 API 默认仍返回完整诊断，数值与 oracle 保持不变。

CUDA fraction/未覆盖诊断已融合进 denominator kernel。轻量模式进一步增加 `compute_fraction_sum` 开关，跳过第二次 CSR 遍历与 fraction 写入；完整诊断路径不变。5 次中位数复测：HF `1.16 s`、水 `1.96 s`、VASP `2.70 s`，同轮 CPU 为 `0.71/1.79/2.05 s`。该优化未带来稳定端到端收益，CUDA 仍为可选原型；CPU/CUDA NAC 差保持 HF `7.55e-15`、水 `4.60e-13`、VASP `8.70e-12`。CPU/CUDA/sanitizer 测试分别为 `48/48`、`49/49`、`48/48`。

### 2.15 可微核心首版（2026-12-24）

新增 `include/densityforge/stockholder.hpp` 中的 `partition_profiles_vjp` 与 `src/differentiable.cpp`。首版对固定几何、固定 incidence 拓扑的 stockholder 分区反向传播密度、原子壳 profile 和 localized power 梯度，返回前向 population、活动网格点数、活动 incidence 数和导数模式。

反向公式经过独立中心差分验证；另覆盖总 population 守恒、profile 缩放不变性、重复 incidence、零分母/未覆盖点、power=1 零 profile 单侧导数、部分未覆盖网格和非法输入。CPU/CUDA/sanitizer 测试分别为 `52/52`、`53/53`、`52/52`。

该首版不是完整七阶段 DDEC6-AD：不包含参考电荷插值、conditioning、radial QP/KKT、尾部 reshape、κ 子问题、坐标/晶胞响应、CUDA 或 Python/JAX 绑定。详细数学边界见 [`specs/differentiable_core.md`](specs/differentiable_core.md)。

### 2.16 径向 QP/KKT 固定活动集 VJP（2026-12-24）

新增 `include/densityforge/reshaping.hpp` 中的 `monotonic_decay_reshape_qp_vjp` 与 `src/reshaping_vjp.cpp`。首版仅支持严格正密度和严格正积分权重：由前向 QP 解识别活动单调约束，组装稠密 KKT 系统，复核前向密度后求解伴随系统，输出密度梯度、积分权重梯度、活动约束数和 KKT 残差。

12 组确定性案例与现有活动集 KKT oracle 的前向密度、目标函数和活动约束数一致，并通过每个密度/权重分量的中心差分。另覆盖无活动约束、电子数守恒梯度、弱活动约束拒绝和非法输入。CPU/CUDA/sanitizer 测试分别为 `58/58`、`59/59`、`58/58`。零值分支、弱活动约束和活动集切换不在首版导数域内。详见 [`specs/differentiable_reshaping.md`](specs/differentiable_reshaping.md)。

### 2.17 参考密度固定节点插值 VJP（2026-12-24）

新增 `include/densityforge/reference.hpp` 中的 `interpolate_reference_density_vjp`、`reference_density_for_charge_vjp` 与 `src/reference_vjp.cpp`。首版把相邻整数参考电荷的氧化态密度视为固定节点，支持参考电荷、下节点密度和上节点密度梯度；不反向传播 `oxidation_density` 内部的 cusp、单调包络、归一化和氧化态迭代。

原语全分量有限差分、ReferenceLibrary 包装前向对照和壳体积上游的电子数守恒均通过。整数节点、库端点、库外缩放、非相邻节点和非法输入明确拒绝。CPU/CUDA/sanitizer 测试分别为 `62/62`、`63/63`、`62/62`。详见 [`specs/differentiable_reference.md`](specs/differentiable_reference.md)。

### 2.18 参考电荷 stockholder 链式 VJP（2026-12-24）

新增 `include/densityforge/stockholder.hpp` 中的 `stockholder_reference_vjp` 与 `src/stockholder_reference_vjp.cpp`。该模块先按参考电荷构造固定相邻节点插值 profile，调用固定几何 stockholder VJP，再把 profile 梯度传播回参考电荷，返回密度、参考电荷、localized power 和 profile 梯度，以及每个原子的插值分数和相邻节点。

前向 population、插值元数据和直接 stockholder VJP 对照均通过；密度、每个参考电荷和 localized power 的全分量中心差分以及总 population 守恒通过。整数节点、库端点、库外电荷和尺寸不匹配明确拒绝。CPU/CUDA/sanitizer 测试分别为 `65/65`、`66/66`、`65/65`。详见 [`specs/differentiable_stockholder_reference.md`](specs/differentiable_stockholder_reference.md)。

### 2.19 坐标/晶胞拓扑响应诊断（2026-12-24）

新增 `include/densityforge/stockholder.hpp` 中的 `stockholder_geometry_response` 与 `src/stockholder_geometry_response.cpp`。该模块对原子坐标和晶胞分量做正负扰动并重建几何：incidence 拓扑不变时计算标量目标中心差分，拓扑变化或几何构建失败时返回 `NaN` 梯度并记录差异计数。

固定拓扑零梯度、坐标跨壳、周期晶胞跨壳、非周期晶胞忽略和非法输入回归均通过。CPU/CUDA/sanitizer 测试分别为 `70/70`、`71/71`、`70/70`。该模块是有限差分诊断，不是解析坐标/晶胞 VJP。详见 [`specs/differentiable_geometry_response.md`](specs/differentiable_geometry_response.md)。

### 2.20 CUDA 固定几何 stockholder VJP（2026-12-24）

新增 `partition_profiles_vjp_cuda` 与 `src/cuda_partition.cu` 中的 VJP kernel/workspace 缓冲。grid CSR、shell CSR 和 atom incidence 按固定顺序归约密度、profile、population 与 localized power 梯度；活动计数使用整数 atomic，主科学归约不使用 FP64 atomic。

CPU/CUDA 全分量对照、workspace 复用、power=1/4、零 profile、未覆盖点、重复 incidence、空几何和非法输入回归均通过。额外 120 组随机对照最大差：population `8.88e-16`、密度梯度 `1.11e-16`、profile 梯度 `2.66e-15`、power 梯度 `2.22e-16`。CPU/CUDA/sanitizer 测试分别为 `70/70`、`76/76`、`70/70`。详见 [`specs/cuda_vjp.md`](specs/cuda_vjp.md)。

### 2.21 CUDA 参考电荷 stockholder 链式 VJP（2026-12-24）

新增 `stockholder_reference_vjp_cuda` 的 workspace 与 stateless 两个入口。参考电荷到 profile 的固定节点插值及梯度传播仍在 host 端执行，profile 到 population 的固定几何 VJP 复用 CUDA partition VJP；返回字段与 CPU 链式 VJP 一致，`derivative_mode` 为 `fixed_geometry_reference_stockholder_vjp_cuda`。

CPU/CUDA 全分量对照、workspace 复用、stateless API 和非法输入回归均通过。额外 80 组随机链式对照最大差：population `4.44e-16`、密度梯度 `5.55e-17`、profile 梯度 `1.42e-14`、power 梯度 `6.11e-16`、参考电荷梯度 `2.22e-16`。CPU/CUDA/sanitizer 测试分别为 `70/70`、`78/78`、`70/70`。详见 [`specs/differentiable_stockholder_reference.md`](specs/differentiable_stockholder_reference.md)。

### 2.22 尾部指数 reshape 固定分支 VJP（2026-12-24）

新增 `include/densityforge/reshaping.hpp` 中的 `tail_exponential_reshape_vjp` 与 `src/reshaping_tail_vjp.cpp`。前向根求解与第一阶段钳制、第二阶段过收缩下界共享分支元数据；反向传播密度、积分权重、第一指数和第二指数梯度。恒等早退、括号失败、奇异根导数、弱活动钳制和归一化阈值分支明确拒绝。

规则分支、3 个上界与 3 个下界同时活动、电子数守恒和非法输入回归均通过。1,000 组确定性随机输入中 936 组进入固定分支导数域、64 组按规则拒绝；最大密度/第一指数/第二指数/权重有限差分误差分别为 `2.40e-9`、`2.74e-9`、`2.77e-9`、`3.12e-9`。CPU/CUDA/sanitizer 测试分别为 `74/74`、`82/82`、`74/74`。官方水分子 oracle 最大 NAC 误差保持 `4.85e-7`。详见 [`specs/differentiable_tail_reshape.md`](specs/differentiable_tail_reshape.md)。

### 2.23 Stage 3 conditioning 固定分支 VJP（2026-12-24）

新增 `include/densityforge/conditioning.hpp` 中的 `condition_reference_density` 与 `condition_reference_density_vjp`，以及 `src/conditioning_vjp.cpp`。该原语覆盖 stockholder shell statistics 到 conditioned reference density 的固定分支：population/价电子归一化、参考电荷目标、活动缩放和非负钳制；反向传播 shell density sum、参考电荷、核心人口和价电子数梯度。

活动/非活动混合有限差分、电子数守恒、严格钳制、弱活动/弱钳制和非法输入回归均通过。1,000 组确定性随机输入中 965 组进入固定分支导数域、35 组按规则拒绝；最大 shell sum/参考电荷/核心人口/价电子数误差分别为 `1.67e-8`、`1.28e-8`、`1.89e-8`、`9.36e-7`。CPU/CUDA/sanitizer 测试分别为 `78/78`、`86/86`、`78/78`。官方水分子 oracle 最大 NAC 误差保持 `4.85e-7`。详见 [`specs/differentiable_conditioning.md`](specs/differentiable_conditioning.md)。

### 2.24 Stage 4–7 weighted spherical average 固定拓扑 VJP（2026-12-24）

新增 `include/densityforge/weighted_average.hpp` 中的 `weighted_spherical_average` 与 `weighted_spherical_average_vjp`，以及 `src/weighted_average_vjp.cpp`。该原语覆盖 DDEC6 Stage 4–7 的 weighted spherical average 与 κ slope，反向传播密度和、加权密度和、加权点数和、体积元梯度；壳点数与 incidence 拓扑保持固定。

前向公式、slope、全分量有限差分和 `g=B` 解析恒等梯度均通过。1,000 组确定性随机输入全部进入固定拓扑导数域；最大密度/加权密度/加权点/体积元误差分别为 `4.06e-9`、`5.87e-9`、`2.75e-9`、`1.80e-9`。空壳、非法统计和上游回归通过。CPU/CUDA/sanitizer 测试分别为 `81/81`、`89/89`、`81/81`。官方水分子 oracle 最大 NAC 误差保持 `4.85e-7`。详见 [`specs/differentiable_weighted_average.md`](specs/differentiable_weighted_average.md)。

### 2.25 κ renormalization 固定更新分支 VJP（2026-12-24）

新增 `include/densityforge/kappa.hpp` 中的 `kappa_renormalization` 与 `kappa_renormalization_vjp`，以及 `src/kappa_vjp.cpp`。该原语覆盖 Stage 5–7 κ 内循环的指数活动、max floor 和 slope reset 三类固定分支，反向传播 profile、旧重标定系数、价电子人口和 slope 梯度，并接受新重标定系数上游。

三类分支前向公式和全分量有限差分均通过。1,000 组确定性随机输入全部进入固定分支导数域；最大相对 profile/旧重标定/人口/slope 误差分别为 `2.71e-9`、`2.59e-8`、`2.09e-9`、`1.19e-8`。弱活动、指数溢出和非法输入回归通过。CPU/CUDA/sanitizer 测试分别为 `83/83`、`91/91`、`83/83`。官方水分子 oracle 最大 NAC 误差保持 `4.85e-7`。详见 [`specs/differentiable_kappa.md`](specs/differentiable_kappa.md)。

### 2.26 Stockholder shell statistics 固定几何 VJP（2026-12-24）

新增 `include/densityforge/stockholder.hpp` 中的 `partition_profiles_statistics_vjp` 与 `src/stockholder_statistics_vjp.cpp`。该原语在固定几何上同时接受 population、壳密度和、加权密度和与加权点数上游，返回前向统计及密度、profile、localized power 梯度，为 Stage 3–7 链式反传提供连接件。

population-only 上游与现有 stockholder VJP 逐项一致；随机统计上游全分量有限差分、population 守恒、重复 incidence 和非法输入回归通过。1,000 组确定性随机案例最大密度/profile/power 误差分别为 `1.30e-9`、`1.65e-9`、`1.11e-9`。CPU/CUDA/sanitizer 测试分别为 `87/87`、`95/95`、`87/87`。官方水分子 oracle 最大 NAC 误差保持 `4.85e-7`。详见 [`specs/differentiable_stockholder_statistics.md`](specs/differentiable_stockholder_statistics.md)。

### 2.27 Stage 3–7 固定分支链式 VJP（2026-12-24）

新增 `include/densityforge/ddec6_vjp.hpp` 中的 `ddec6_stage3_7_vjp` 与 `src/ddec6_vjp.cpp`。该原语从 Stage 2 后的初始 profile 和参考电荷出发，组合 stockholder shell statistics、conditioning、严格径向 QP、weighted spherical average、尾部 reshape 和 κ VJP，覆盖固定几何、固定 incidence、固定壳点数、固定 reshape 活动集和固定 κ 日程下的 Stage 3–7 前向与反向传播。

无 κ 与两次 κ 日程的前向电荷、最终 profile 和径向密度均与独立组装路径逐项一致；密度、初始 profile、参考电荷、核心人口、价电子数、两类尾部指数的全分量中心差分通过。最终电荷守恒上游、profile 缩放不变性、日程错误、零密度、零 profile、空壳和非法上游回归通过。CPU/CUDA/sanitizer 测试分别为 `92/92`、`100/100`、`92/92`。官方水分子 oracle 最大 NAC 误差保持 `4.85e-7`。详见 [`specs/differentiable_ddec6_chain.md`](specs/differentiable_ddec6_chain.md)。

### 2.28 原子中心网格引擎（2026-12-24，Python/JAX，独立于 C++）

面向小分子电荷模型的新引擎在 `python/densityforge/`，C++ 代码未改动。结果、与 Chargemol 的差异，以及对本 C++ 实现的两处发现（QP 目标函数、WFX 参考电荷不守恒）见 [`specs/atom_centered_engine.md`](specs/atom_centered_engine.md)。

## 3. 验证结果

### 干净 Release 构建

```bash
cmake -S . -B build/clean -DCMAKE_BUILD_TYPE=Release
cmake --build build/clean -j2
ctest --test-dir build/clean --output-on-failure
```

结果：构建成功；CTest `1/1` 通过；单元测试 `92/92` 通过。

### ASan/UBSan

```bash
cmake -S . -B build/sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
cmake --build build/sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ./build/sanitize/tests/densityforge_tests
```

结果：构建成功；`92/92` 通过；未报告 AddressSanitizer 或 UndefinedBehaviorSanitizer 错误。

### 官方 CP2K 水分子回归

```bash
DENSITYFORGE_BIN="$PWD/build/final/densityforge" ./scripts/validate_cpp_ddec6.sh
```

结果：

```text
cpp_charges = [-0.7570965145, 0.3784099884, 0.3786865261]
chargemol    = [-0.757097,     0.378410,     0.378687]
max_abs_nac_error   = 4.8545130e-7
max_abs_qref1_error = 3.4736519e-7
max_abs_qref2_error = 4.0912994e-7
negative_density_integral = -0.00010093592054345519
clamped_negative_density_points = 115544
stage1_normalization = 0.9999915249410642
ddec6_regression=PASS
```

### 合成多案例回归

```bash
python3 scripts/validate_cpp_ddec6_cases.py \
  --densityforge build/final/densityforge \
  --output-dir build/validation/ddec6_cases_final
```

结果：四个案例全部通过；`synthetic_ddec6_regression=PASS`。五个 Python 脚本通过 `py_compile`，三个 oracle shell 脚本通过 `bash -n`，11 个 Markdown 文件的相对链接检查通过。

### Reshaping A/B 回归

```bash
python3 scripts/compare_reshaping_paths.py \
  --densityforge build/final/densityforge \
  --output-dir build/validation/reshaping_ab
```

结果：五个案例全部完成七阶段；两种模式电荷和正确；`reshaping_ab_regression=PASS`。报告位于 `build/validation/reshaping_ab/summary.json`。

### 数值不变性回归

```bash
python3 scripts/validate_numerical_invariance.py \
  --densityforge build/final/densityforge \
  --reference /path/to/atomic_densities \
  --output-dir build/validation/numerical_invariance
```

结果：`numerical_invariance_regression=PASS`。

### WFX ozone 回归

```bash
python3 scripts/validate_wfx_ozone.py \
  --densityforge build/final/densityforge \
  --reference /path/to/atomic_densities \
  --output-dir build/validation/wfx_ozone
```

结果：两个案例全部通过；`wfx_ozone_regression=PASS`。

### VASP NaCl 回归

```bash
python3 scripts/validate_vasp_nacl.py \
  --densityforge build/final/densityforge \
  --reference /path/to/atomic_densities \
  --output-dir build/validation/vasp_nacl
```

结果：VASP4/VASP5 两个案例全部通过；`vasp_nacl_regression=PASS`。

### 格式检查说明

仓库没有 `.clang-format`。新增的 `src/ddec6_vjp.cpp`、`tests/test_ddec6_vjp.cpp` 和 `include/densityforge/ddec6_vjp.hpp` 已按环境中的 clang-format 23.1.7 格式化并通过 `--dry-run --Werror`。对未修改的 `src/types.cpp` 执行同样检查仍会失败，说明既有代码缺少统一格式基线；为避免大规模重排无关代码，未格式化其他文件。

## 4. 已知限制与下一步

1. 水分子误差已降至 `4.85e-7`，达到 oracle 六位小数输出的舍入精度；但只覆盖一个真实 QM 密度案例。
2. WFX 与 VASP 首版已实现；SIESTA 解析器、WFX occupancy correction 和 VASP pseudodensity correction 仍未完成。
3. 当前实现仍是 Chargemol 兼容候选 profile；14 个 Lagrangian、QP/KKT oracle、双路径 A/B 和 Part 1 ESI 边界规格已完成，但更广泛的逐式真实案例审计仍未完成。
4. κ 内循环已由一个合成价电子案例触发并匹配 Chargemol 轨迹；还需要真实分子和周期案例覆盖该分支。
5. 非正交晶胞和部分 PBC 已有单元回归；周期截断、低密度尾部和多晶胞复制不变性仍需要更广泛案例。
6. P7 已完成固定几何 stockholder VJP、径向 QP/KKT 固定活动集 VJP、参考密度固定节点插值 VJP、参考电荷 stockholder 链式 VJP、坐标/晶胞拓扑响应诊断、CUDA stockholder VJP、尾部 reshape 固定分支 VJP、Stage 3 conditioning 固定分支 VJP、Stage 4–7 weighted spherical average 固定拓扑 VJP、κ 固定更新分支 VJP、stockholder shell statistics 固定几何 VJP 和 Stage 3–7 固定分支链式 VJP；下一阶段为 Stage 1–2/参考插值到 Stage 3–7 的完整链、解析坐标/晶胞响应或 Python/JAX 参考表达。WFX occupancy correction 与 VASP pseudodensity correction 仍是独立缺口。
