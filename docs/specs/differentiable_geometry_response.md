# 坐标/晶胞拓扑响应诊断

日期：2026-12-24  
状态：**坐标/晶胞有限差分拓扑响应诊断已实现并通过回归。**

## 1. 目的

当前 stockholder 分区在固定 `PartitionGeometry` 下不直接依赖原子坐标或晶胞。坐标/晶胞通过径向壳赋值、cutoff 和周期图像改变几何拓扑。因此首版不宣称解析坐标 VJP，而是提供有限差分拓扑诊断：

- 扰动前后 incidence 列表完全相同时，计算标量目标的中心差分；
- incidence 列表发生变化时，将该分量标记为不可微，并返回 `NaN` 梯度；
- 记录拓扑差异数量和基线 incidence 数。

这明确区分“固定拓扑内的导数”和“跨壳/跨 cutoff/周期图像切换”。

## 2. 拓扑定义

拓扑是每个原子的有序 `(grid_index, shell)` incidence 列表。比较时同时检查：

- 每个原子的 incidence 数量；
- 每个位置的 `grid_index` 与 `shell`；
- 列表顺序，因为 FP64 归约顺序固定。

差异计数为 `|n_plus-n_base| + 位置不匹配数`，对正负扰动取最大值。

## 3. API 语义

API：

```cpp
auto result = densityforge::stockholder_geometry_response(
    system, grid, reference, reference_charges,
    localized_power, denominator_tolerance, upstream_populations,
    cutoff_bohr, nshells, step);
```

输入 profile 由参考电荷构造并在所有扰动中保持不变。目标为：

```math
L=\sum_A g_A N_A.
```

结果包含基线目标、坐标梯度 `3N`、晶胞梯度 `9`、拓扑变化标志、incidence 差异计数、基线 incidence 数和步长。无晶胞时晶胞梯度/标志为空。

## 4. 边界

- `step` 必须为正且有限。
- 扰动导致几何构建失败时，按拓扑变化处理，不返回任意梯度。
- 固定拓扑内当前离散 stockholder 目标对坐标/晶胞的导数通常为零；非零值只可能来自未来坐标相关 profile 或目标扩展。
- 该诊断不是解析 VJP，不替代活动集/壳边界的单侧导数分析。
- 参考电荷整数/端点允许使用，因为这里只调用前向分区，不调用参考插值 VJP。

## 5. 验证结果

- `stockholder_geometry_response_fixed_topology`：固定拓扑内的小扰动梯度为零，拓扑标志为 false。
- `stockholder_geometry_response_coordinate_shell_crossing`：坐标扰动跨越径向壳边界时梯度为 `NaN`、拓扑标志为 true、差异计数大于 0。
- `stockholder_geometry_response_periodic_cell_shell_crossing`：晶胞扰动改变周期图像距离并跨壳时梯度为 `NaN`、拓扑标志为 true。
- `stockholder_geometry_response_nonperiodic_cell`：非周期晶胞存在但不参与几何时，晶胞分量为零且拓扑不变。
- `stockholder_geometry_response_rejects_invalid_inputs`：非法步长、尺寸不匹配和 profile 壳数不匹配均被拒绝。

CPU、CUDA 和 ASan/UBSan 构建分别通过 `70/70`、`71/71`、`70/70` 个测试。
