# DDEC6 CUDA CSR kernel 基线

日期：2026-12-24  
硬件：NVIDIA GeForce RTX 2080 Ti（SM 7.5，11 GiB）  
工具：CUDA 13.5，Nsight Compute 2026.4.1

## 1. 结论

- CUDA CSR kernel 与 CPU FP64 数值一致：水分子最大 NAC 差 `4.60e-13`，VASP `8.70e-12`，HF `7.55e-15`。
- 当前 CUDA 端到端比 CPU 慢，主因不是 GPU kernel，而是每次 stage 都重建 CSR、分配 device buffer 并传输完整网格。
- GPU kernel 总耗时只占 DDEC6 主机耗时的一小部分；下一步应做 device-resident workspace、几何/CSR 复用和批处理。
- Nsight Compute 无法采集：系统返回 `ERR_NVGPUCTRPERM`，未绕过权限。

## 2. 实现

- 可选 CMake 后端：`-DDENSITYFORGE_USE_CUDA=ON`
- CLI：`--backend cpu|cuda`，默认 `cpu`
- 两个主要归约 kernel：
  - `build_denominator_kernel`：每个网格点按 grid CSR 固定顺序求和；
  - `accumulate_shell_kernel`：每个 atom-shell 按 shell CSR 固定顺序累加；
- 辅助 kernel：
  - `fraction_sum_kernel`；
  - `population_kernel`。
- 不使用 FP64 atomic，避免累加顺序不确定。

## 3. 数值对照

| 案例 | CPU NAC | CUDA NAC | 最大差 |
|---|---|---|---:|
| HF | `[-0.01916962384954246, +0.019169623849542794]` | `[-0.019169623849549566, +0.019169623849550343]` | `7.55e-15` |
| CP2K 水 | `[-0.7570965145487021, 0.37840998843343887, 0.3786865261152633]` | `[-0.7570965145484818, 0.37840998843367846, 0.3786865261148038]` | `4.60e-13` |
| VASP5 NaCl | `[+0.8435074799526694, -0.8435074799526694]` | 见 benchmark JSON | `8.70e-12` |

CUDA 构建测试：`49/49`；CPU 构建测试：`48/48`。

## 4. 性能基线

3 次中位数：

| 案例 | CPU wall | CUDA wall | CUDA RSS |
|---|---:|---:|---:|
| HF | `1.40 s` | `1.47 s` | `289 MiB` |
| CP2K 水 | `1.47 s` | `3.25 s` | `460 MiB` |
| VASP5 NaCl | `1.69 s` | `3.56 s` | `383 MiB` |

水分子 CUDA 阶段诊断：

```text
geometry_seconds                 = 0.232
stage1_2_seconds                 = 0.748
conditioning_seconds             = 0.158
iteration_seconds                = 0.586
total_seconds                    = 1.724
cuda_partition_calls             = 9
cuda_denominator_seconds_total   = 0.00255
cuda_accumulate_seconds_total    = 0.26681
cuda_fraction_sum_seconds_total  = 0.00206
cuda_population_seconds_total    = 0.00304
```

GPU kernel 合计约 `0.274 s`，其余主要为 host/device 传输、CSR 构建、分配和同步。

## 5. Nsight Compute 状态

尝试命令：

```bash
ncu --metrics gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second \
  -k 'regex:build_denominator_kernel' -c 1 \
  -o profiling/ddec6_cuda_csr_baseline/reports/survey_denominator.ncu-rep \
  profiling/ddec6_cuda_csr_baseline/harness/run.sh
```

结果：

```text
ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU
Performance Counters on the target device 0.
```

因此没有 `.ncu-rep` 报告，也没有对 kernel 内部 stalls、occupancy 或 memory throughput 做推断。

## 6. 下一步

1. 复用 device-resident `rho`、profiles、CSR offsets/indices；
2. 同几何多 stage 避免重复 CSR 构建；
3. 使用 pinned memory 和异步拷贝；
4. 将 denominator/fraction/population 融合或减少 kernel 启动；
5. 在权限允许时重新采集 Nsight Compute 报告；
6. 只有端到端加速成立后才将 CUDA 设为默认。

## 7. Workspace 复用结果

新增显式 `CudaPartitionWorkspace`，复用 device buffer、rho、CSR 和 events：

| 案例 | Workspace 前 | Workspace 后 |
|---|---:|---:|
| HF | `1.47 s` | `1.17 s` |
| CP2K 水 | `3.25 s` | `2.10 s` |
| VASP5 NaCl | `3.56 s` | `2.48 s` |

数值误差保持不变。下一瓶颈是每 stage 的完整诊断数组回传。

## 8. 轻量诊断

DDEC6 改用标量未覆盖密度诊断后，水分子 5 次中位数 wall 为 `1.94 s`，DDEC6 内部耗时 `0.913 s`。公共 CUDA API 默认仍返回完整诊断。

## 9. Kernel 融合

fraction sum 与未覆盖诊断融合进 denominator kernel 后，水分子 wall `1.89 s`、HF `1.16 s`、VASP `2.63 s`。数值误差不变。融合减少一次 launch，但轻量模式仍多做了 fraction 循环，下一步跳过。

## 10. 轻量模式跳过 fraction 循环

`build_denominator_kernel` 新增 `compute_fraction_sum` 参数；DDEC6 轻量诊断传 `false`，跳过第二次 grid CSR 遍历和 fraction 数组写入，未覆盖密度标量诊断保持不变。公共完整诊断仍执行原路径。

5 次中位数复测见 `build/validation/cuda_skipfraction/summary.json`：

| 案例 | 融合阶段 wall | 跳过后 wall | 同轮 CPU wall |
|---|---:|---:|---:|
| HF | `1.16 s` | `1.16 s` | `0.71 s` |
| CP2K 水 | `1.89 s` | `1.96 s` | `1.79 s` |
| VASP5 NaCl | `2.63 s` | `2.70 s` | `2.05 s` |

本轮没有稳定端到端收益，水/VASP 存在计时波动；CUDA 仍慢于 CPU。CPU/CUDA 最大 NAC 差仍为 HF `7.55e-15`、水 `4.60e-13`、VASP `8.70e-12`。CPU、CUDA、ASan/UBSan 测试均通过。
