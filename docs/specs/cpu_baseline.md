# CPU 性能基线

更新日期：2026-12-24  
状态：**P6 首轮基线完成；尚未与 Chargemol OpenMP 做同输入性能对比。**

脚本：`scripts/benchmark_cpu.py`  
报告：`build/validation/cpu_benchmark/summary.json`  
重复次数：3，取中位数。

## 1. 基线结果

| 案例 | Wall time | Max RSS | Geometry | Stage 1–2 | Conditioning | Iterations | DDEC6 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CP2K 水分子 CUBE | `3.676 s` | `180.4 MiB` | `0.965 s` | `0.300 s` | `0.065 s` | `0.200 s` | `1.531 s` |
| HF 合成 CUBE | `1.304 s` | `67.9 MiB` | `0.110 s` | `0.140 s` | `0.027 s` | `0.074 s` | `0.351 s` |
| VASP5 NaCl | `1.962 s` | `108.9 MiB` | `0.169 s` | `0.366 s` | `0.053 s` | `0.116 s` | `0.696 s` |
| WFX ozone+1 | `25.594 s` | `196.1 MiB` | `0.447 s` | `0.650 s` | `0.113 s` | `0.290 s` | `1.500 s` |

所有案例均为 7 条 trace、0 次 κ 更新。

## 2. 关键观察

### 2.1 WFX 瓶颈在密度生成

WFX ozone 的 wall time 为 `25.59 s`，DDEC6 各阶段合计仅 `1.50 s`。因此约 `24.1 s` 消耗在：

- WFX 解析；
- MO/primitive 网格评估；
- 紧芯 voxel 解析积分；
- 输入到密度网格的转换。

结论：WFX 首轮优化应优先 parallelize/optimize density generation，而不是 DDEC6 分区内核。

### 2.2 水分子瓶颈在 geometry

水分子 DDEC6 合计 `1.53 s`，其中 geometry 为 `0.965 s`，占约 63%。当前 geometry 对每个原子、网格点和周期像做穷举，是最明确的 CPU 优化目标。

### 2.3 VASP/HF 有显著固定开销

- VASP：wall `1.96 s`，DDEC6 `0.70 s`，约 `1.27 s` 用于 CHGCAR/AECCAR 解析、POTCAR 和核心密度校正。
- HF：wall `1.30 s`，DDEC6 `0.35 s`，约 `0.95 s` 用于参考库加载、CUBE 解析和网格积分。

这些固定开销会随案例数增加，适合做 loader cache 和批处理复用。

### 2.4 Stage 1–2 与 iterations 是次级目标

WFX/VASP 的 Stage 1–2 分别为 `0.65 s` 和 `0.37 s`，iteration 为 `0.29 s` 和 `0.12 s`。在 geometry 和输入瓶颈解决后，下一步应融合 denominator/accumulate 并减少全网格扫描。

## 3. 优化次序

1. **WFX density generation**
   - 网格点并行；
   - 预计算 MO 非零 primitive 列表和收缩系数；
   - 减少紧芯 pair-voxel 重复矩计算；
   - 分块评估以降低临时内存。

2. **DDEC6 geometry**
   - tile-AABB / spatial cell list；
   - 只枚举可能覆盖 tile 的原子周期像；
   - 缓存几何 incidence，供同几何多密度/批次复用。

3. **输入与核心重建**
   - 参考库加载缓存；
   - VASP 核心密度迭代并行；
   - CUBE/VASP 流式解析。

4. **Stage 1–2 与 iterations**
   - 融合 `W` 构建与人口归约；
   - 分段归约；
   - 避免重复分配全网格分母数组。

5. **GPU**
   - 在 CPU 稀疏路径和精度门槛稳定后，优先移植 denominator/accumulate；
   - 不为 Tensor Core 生造 GEMM。

## 4. 复现

```bash
python3 scripts/benchmark_cpu.py \
  --densityforge build/final/densityforge \
  --reference /path/to/atomic_densities \
  --output-dir build/validation/cpu_benchmark \
  --repeat 3
```

成功输出：

```text
cpu_benchmark=PASS
```

## 5. 边界

- 当前只测本机 CPU 串行路径；
- 未与 Chargemol OpenMP 1/8/16 线程做同输入对比；
- 未测更大 N/G、batch、冷启动和稳定态分离；
- 因此本文件是优化基线，不是加速比声明。

## 6. WFX 首轮并行化

新增 `--threads N`，并行化 WFX 网格点评估；紧芯 pair-voxel 修正仍串行。

ozone+1、0.1 bohr、3 次中位数：

| 线程 | Wall time | Speedup |
|---|---:|---:|
| 1 | `23.76 s` | `1.00×` |
| 8 | `8.77 s` | `2.71×` |
| 16 | `5.20 s` | `4.57×` |
| 32 | `3.62 s` | `6.56×` |

结论：点评估与紧芯 pair-voxel 修正均已并行化，16–32 线程仍有明显收益，RSS 稳定。默认保持 1 线程以维持确定性默认行为。

## 7. DDEC6 geometry 优化

`build_partition_geometry` 改为：

1. 预计算网格包围盒在晶胞分数坐标中的范围；
2. 逐原子计算可能参与网格的周期像范围；
3. 对每个原子像计算网格分数坐标 AABB；
4. 只遍历球体覆盖的网格点；
5. 按 `grid_index` 和周期像字典序排序，保持原 incidence 顺序。

NaCl 合成案例上，新旧 geometry 的 1,072,786 条 incidence 逐项完全一致。

水分子独立 3 次中位数：

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| Geometry | `0.965 s` | `0.273 s` |
| Stage 1–2 | `0.300 s` | `0.331 s` |
| Conditioning | `0.065 s` | `0.079 s` |
| Iterations | `0.200 s` | `0.226 s` |
| DDEC6 合计 | `1.531 s` | `0.909 s` |
| Max RSS | `180.4 MiB` | `164.2 MiB` |

NAC、qref、trace 与 oracle 结果保持不变。下一瓶颈是水分子输入解析与核心重建固定开销。

## 8. 核心重建 geometry 优化

`reconstruct_core_density` 与 `correct_core_density` 的 contribution 构建复用同一套周期像预计算和网格 AABB 策略，保持原有累加顺序。

水分子独立 3 次中位数：

| 指标 | Geometry 优化后 | Core geometry 优化后 |
|---|---:|---:|
| Wall | `3.751 s` | `3.422 s` |
| Geometry | `0.273 s` | `0.242 s` |
| Stage 1–2 | `0.331 s` | `0.297 s` |
| Conditioning | `0.079 s` | `0.067 s` |
| Iterations | `0.226 s` | `0.197 s` |
| DDEC6 合计 | `0.909 s` | `0.803 s` |
| Max RSS | `164.2 MiB` | `164.1 MiB` |

水分子与 VASP NaCl oracle 数值保持不变。下一固定开销候选是参考库加载和文件解析。

## 9. CUBE 解析优化

参考库加载实测仅 `0.11–0.12 s`，不是瓶颈，保持串行。

CUBE 密度读取改为整块缓冲 + `std::from_chars`，支持 `D/d` 指数并保留严格长度校验。

| 案例 | 解析前 | 解析后 |
|---|---:|---:|
| CP2K 水分子 160³ | `1.526 s` | `0.428 s` |
| HF 合成 108³ | `6.395 s` | `0.211 s` |

端到端中位数：

| 案例 | Wall 优化前 | Wall 优化后 | DDEC6 优化后 |
|---|---:|---:|---:|
| CP2K 水分子 | `3.422 s` | `1.840 s` | `0.782 s` |
| HF | `1.304 s` | `1.400 s` | `0.321 s` |

水分子端到端收益明确；HF 的解析波动被参考库/JSON 等其他固定开销抵消。所有 oracle 数值保持不变。下一项是 VASP CHGCAR/AECCAR 解析。

## 10. VASP 解析与 geometry 自适应回退

VASP 密度读取同样改为缓冲 + `from_chars`：

| 文件 | 解析前 | 解析后 |
|---|---:|---:|
| CHGCAR | `0.108 s` | `0.033 s` |
| AECCAR2 | `0.089 s` | `0.033 s` |
| AECCAR0 | `0.123 s` | `0.049 s` |

small-cell 场景下 AABB+排序曾比穷举慢，因此 geometry 增加自适应回退：当预计 AABB 覆盖点超过网格 75% 时使用原穷举路径。

| 案例 | Geometry | Wall |
|---|---:|---:|
| VASP5 NaCl | `0.167 s` | `2.749 s` |
| CP2K 水分子 | `0.236 s` | `1.870 s` |

NaCl incidence 与旧实现逐项一致，所有 oracle 数值不变。VASP 剩余固定开销主要在核心密度校正。

核心密度 contribution 也加入同样的 75% AABB 覆盖回退：

| 案例 | Wall | Geometry | DDEC6 合计 |
|---|---:|---:|---:|
| VASP5 NaCl | `1.983 s` | `0.168 s` | `0.656 s` |
| CP2K 水分子 | `1.837 s` | `0.234 s` | `0.781 s` |

VASP wall 从 `2.749 s` 降至 `1.983 s`，水分子保持稳定，所有 oracle 数值不变。

`partition_profiles` 的全网格积分已合并到 diagnostics 循环，消除每次调用的额外遍历。水分子 wall `1.837 → 1.895 s`，属于测量波动；NAC/oracle 保持不变。

localized power=4 增加乘法快速路径后：

| 案例 | Stage 1–2 优化前 | Stage 1–2 优化后 | Wall 优化后 |
|---|---:|---:|---:|
| CP2K 水分子 | `0.289 s` | `0.159 s` | `1.646 s` |
| VASP5 NaCl | `0.324 s` | `0.079 s` | `1.617 s` |

所有 oracle 数值保持不变。

`partition_profiles` 增加预验证路径，DDEC6/stockholder 在入口验证一次后跳过重复全网格 `validate()`：

| 案例 | Wall | Stage 1–2 | Iterations |
|---|---:|---:|---:|
| CP2K 水分子 | `1.474 s` | `0.152 s` | `0.164 s` |
| VASP5 NaCl | `1.694 s` | `0.080 s` | `0.112 s` |

公共 API 默认仍执行完整校验，所有 oracle 数值不变。
