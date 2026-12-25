# CUDA 后端基线

更新日期：2026-12-24  
状态：**可选原型；CPU 仍为默认。**

## 1. 构建与启用

```bash
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release \
  -DDENSITYFORGE_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/cuda -j2

./build/cuda/densityforge ddec6 INPUT.cube --ref REFDB \
  --backend cuda --output result.json
```

未启用 CUDA 的构建会在选择 `--backend cuda` 时给出明确错误。

## 2. 实现

- grid CSR：每个网格点固定顺序归约 denominator；
- atom-shell CSR：每个径向壳固定顺序归加；
- fraction sum 与未覆盖诊断融合进 denominator kernel；轻量模式跳过 fraction CSR 遍历；
- FP64，主归约不使用 atomic，避免非确定累加；未覆盖诊断标量使用 atomic；
- CUDA Events 输出各 kernel GPU 时间。

## 3. 数值与性能

| 案例 | CPU/CUDA 最大 NAC 差 | CPU wall | CUDA wall |
|---|---:|---:|---:|
| HF | `7.55e-15` | `1.40 s` | `1.47 s` |
| CP2K 水 | `4.60e-13` | `1.47 s` | `3.25 s` |
| VASP5 NaCl | `8.70e-12` | `1.69 s` | `2.48 s` |

CUDA 构建测试 `49/49`，CPU 构建测试 `48/48`。

引入 device-resident workspace 后，rho、CSR、输出 buffer 和 events 在 DDEC6 开始时创建一次，9 次 partition 复用：

| 案例 | Workspace 前 CUDA wall | Workspace 后 CUDA wall |
|---|---:|---:|
| HF | `1.47 s` | `1.17 s` |
| CP2K 水 | `3.25 s` | `2.10 s` |
| VASP5 NaCl | `3.56 s` | `2.48 s` |

水分子 GPU kernel 合计仍约 `0.275 s`，DDEC6 主机阶段降至 `1.095 s`。剩余瓶颈是每次 stage 回传完整 denominator/fraction 数组、profile 拷贝和同步。

DDEC6 改用轻量诊断后，只回传未覆盖密度标量，不再复制完整 denominator/fraction 数组。5 次中位数：

| 案例 | Workspace + 完整诊断 | Workspace + 轻量诊断 |
|---|---:|---:|
| CP2K 水 | `2.10 s` | `1.94 s` |

HF DDEC6 内部耗时 `0.646 → 0.564 s`，水分子 `1.095 → 0.913 s`，数值误差保持不变。

fraction/未覆盖诊断融合进 denominator kernel 后：

| 案例 | 融合前 wall | 融合后 wall |
|---|---:|---:|
| HF | `1.17 s` | `1.16 s` |
| CP2K 水 | `1.94 s` | `1.89 s` |
| VASP5 NaCl | `2.73 s` | `2.63 s` |

轻量模式增加 `compute_fraction_sum` 开关后，跳过 fraction CSR 循环和写入；完整诊断路径保持不变。5 次中位数复测（`build/validation/cuda_skipfraction/summary.json`）：

| 案例 | 融合阶段 wall | 跳过 fraction 后 wall | 同轮 CPU wall |
|---|---:|---:|---:|
| HF | `1.16 s` | `1.16 s` | `0.71 s` |
| CP2K 水 | `1.89 s` | `1.96 s` | `1.79 s` |
| VASP5 NaCl | `2.63 s` | `2.70 s` | `2.05 s` |

该轮水/VASP 计时存在运行波动，未观察到稳定端到端收益；但轻量 kernel 的冗余 CSR 遍历已消除，完整/轻量测试仍一致。CPU/CUDA 最大 NAC 差保持 HF `7.55e-15`、水 `4.60e-13`、VASP `8.70e-12`。

- 每次 stage 重建 CSR；
- 分配/释放 device buffer；
- 重复传输完整 `rho`；
- host/device 同步。

## 4. Profiling 状态

Nsight Compute 2026.4.1 返回 `ERR_NVGPUCTRPERM`，无法读取 GPU performance counters。没有 `.ncu-rep` 报告，因此不对 kernel 内部 stalls 或 memory throughput 做猜测。

详细记录：`profiling/ddec6_cuda_csr_baseline/REPORT.md`。

## 5. 下一步

1. pinned memory + 异步 profile/rho 拷贝；
2. 减少 host/device 同步和 shell 诊断回传；
3. 权限允许后补 Nsight Compute；
4. 端到端加速成立后再考虑默认启用 CUDA。
