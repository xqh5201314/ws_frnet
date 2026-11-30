# FRNet 压力测试与 Nsight 推理分析

2026 年 11 月 24 日在重启后的 RTX 4060 Laptop GPU 上完成压力测试、4 份 Nsight Systems 时间线和 6 份 Nsight Compute 硬件计数器采样。**10 万点使用交付引擎，总耗时 P50 为 32.46 ms。100 万点使用临时扩容引擎，总耗时 P50 为 298.97 ms。**

主要耗时来自 TensorRT 内部的点特征拼接、索引融合和点级矩阵乘。在同一临时引擎上，Myelin 融合与 MatMul/Gemm 合计占 10 万点 kernel 时间的 **66.1%**、100 万点的 **79.0%**。最大的拼接 kernel 在百万点下单次 P50 为 **19.70 ms**，Nsight Compute 测得 **221 GB/s** 的 DRAM 吞吐，达到工具给出的可持续峰值的 **87.5%**。[时间线汇总](../build/frnet_nsight/timeline_summary.txt) · [百万点拼接计数器](../build/frnet_nsight/1m/point_concat.csv)

## 1. 实验条件

| 项目 | 条件 |
| --- | --- |
| GPU 与驱动 | NVIDIA GeForce RTX 4060 Laptop GPU，驱动 580.126.09，CUDA 可见显存 7,780 MiB |
| 环境 | `/home/xqh/env/cuda12_trt10.sh`，CUDA 12.8，TensorRT 10.10.0.31 |
| 采集工具 | Nsight Systems 2024.6.2，Nsight Compute 2025.1.0 |
| 交付引擎 | `frnet_frustum_max.onnx.fp16.engine`，SHA-256 前缀 `c5fd6a5ca157` |
| 临时引擎 | `expanded_w4g.onnx.fp16.engine`，SHA-256 前缀 `715a3f29a4d7` |
| 模型与点云处理 | 同一 17 类 FRNet ONNX、FP16 引擎、`480 × 32` 模型网格、`1920 × 32` 完整 CUDA 补点、步长 1 |
| 提交方式 | 普通 `enqueueV3`，单推理上下文。交付引擎的时间线含辅助 stream，临时引擎构建时设 `--maxAuxStreams=0` |

重启后 `cuInit` 返回 0，CUDA 枚举到一块 GPU。使用 nuScenes `scene-0916` 的 `/nuscenes/lidar_top` 中相邻帧的原始 XYZI 顺序拼接两档压力输入，百万点用到 29 帧。这个构造用于覆盖大点数负载。普通单帧对照采用 bag 中索引为 200 的一帧。[CUDA 探针](../build/frnet_stress_points/probe_cuda.py) · [样例配置](../samples/nuscenes_scene_0916/frnet_nuscenes.yaml) · [压力代码](../build/frnet_stress_points/stress.cpp)

| 工作负载 | 原始点数 | 完整补点后的网络点数 N | 占用网格数 U |
| --- | ---: | ---: | ---: |
| nuScenes 单帧 | — | 52,560 | 12,374 |
| 10 万点 | 100,000 | 105,477 | 14,022 |
| 100 万点 | 1,000,000 | 1,000,254 | 14,692 |

网络形状由现有 CUDA 预处理实测。两档压力输入的原始点均通过有效性检查。采集使用实测导出的四路张量 `points[N,4]`、`coors[N,3]`、`voxel_coors[U,3]` 和 `inverse_map[N]`。[形状记录](../build/frnet_stress_points/profile_shapes.tsv) · [采集参数与输入绑定](../build/frnet_nsight/profile_inference.sh)

## 2. 压力测试

通过现有 `LidarFRNet::process` 执行 H2D、预处理、推理同步和后处理。构造分割与可视化点云，计时截止于输出构造完成。每档先跑 5 次预热并单独保留首帧，再取 30 次稳态样本。表中各单元格为 **P50 / P95**，单位 ms。P95 对排序后的 30 个值做线性插值。总计取每帧实测值的分位数。[计时实现](../src/lidar_frnet_ros1/lib/lidar_frnet.cpp) · [交付引擎逐帧数据](../build/frnet_stress_points/current.tsv) · [扩容引擎逐帧数据](../build/frnet_stress_points/expanded_w4g.tsv)

| 引擎与原始点数 | 预处理 | 推理 | 后处理 | 总计 | 总计最大值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 交付引擎 · 10 万 | 0.51 / 1.00 | 30.68 / 32.95 | 1.19 / 1.75 | **32.46 / 34.69** | 34.91 |
| 临时引擎 · 10 万 | 0.91 / 2.80 | 33.69 / 36.07 | 1.24 / 1.97 | **36.10 / 39.40** | 42.22 |
| 临时引擎 · 100 万 | 3.61 / 5.17 | 288.54 / 318.25 | 6.17 / 7.90 | **298.97 / 330.71** | 347.17 |

交付引擎配置的原始点数上限为 120,000。输入 100 万点时，程序在约 0.056 ms 内触发输入检查并退出该帧。用同一 ONNX 构建了临时引擎，点数 min/opt/max 为 `105477 / 105477 / 1000254`，占用网格数为 `13958 / 14022 / 15360`。在同一临时引擎上，网络点数增加 **9.48 倍**，占用网格数增加 **4.78%**，推理 P50 增加 **8.56 倍**，总耗时 P50 增加 **8.28 倍**。[输入检查日志](../build/frnet_stress_points/current.log) · [临时配置](../build/frnet_stress_points/expanded_w4g.yaml) · [扩容运行日志](../build/frnet_stress_points/expanded_w4g_infer.log)

首次以 1 GiB workspace 构建时，数个 tactic 因所需内存超过上限被跳过，动态和固定百万点 profile 都构建失败。改用与节点默认值一致的 4 GiB workspace，并设 `--maxAuxStreams=0 --avgTiming=4`，构建在约 105 秒后成功。TensorRT 报告引擎激活内存为 **4.02 GiB**。进程加载引擎和分配缓冲区后，`cudaMemGetInfo` 报告设备可用空间由 5,425 MiB 降至 946 MiB。这两个数字分别来自引擎构建统计和设备共享显存快照。[1 GiB 构建日志](../build/frnet_stress_points/expanded_build.log) · [4 GiB 构建日志](../build/frnet_stress_points/expanded_w4g_build.log) · [节点默认 workspace](../src/lidar_frnet_ros1/include/lidar_frnet_ros1/tensorrt_wrapper.hpp)

三组均通过 30 帧输出布局、时间戳与点数检查。首帧及第一帧稳态样本逐点检查了类 ID 和概率范围。三组首帧总耗时依次为 87.56、81.74 和 315.11 ms。拼接输入验证的是压力条件下输出是否完整有效，语义精度需用带标注的真实单帧数据评估。[输出校验代码](../build/frnet_stress_points/stress.cpp) · [逐帧结果](../build/frnet_stress_points/expanded_w4g.tsv)

## 3. Nsight Systems 时间线

### 采集过程

将四路张量直接加载到 `trtexec`。采用 `--noDataTransfers` 关闭每次迭代的主机输入输出传输，保留推理内的 GPU 算子、格式转换和设备拷贝。使用 `--trace=cuda,nvtx --capture-range=cudaProfilerApi`，分别采集单帧、交付引擎 10 万点、临时引擎 10 万点各 50 次，临时引擎 100 万点 10 次。通过 CUDA correlation ID 将 GPU kernel 和同一线程内的最内层 NVTX 范围关联，并在统计时去掉每组首轮提交。[时间线脚本](../build/frnet_nsight/run_timelines.sh) · [SQLite 分析脚本](../build/frnet_nsight/summarize_timelines.py) · [NVIDIA TensorRT 测量文档](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/measurement-techniques.html)

### CPU 提交与 GPU 活动

关闭 profiler 单独预热 350 ms 后运行 60 次。交付引擎的普通单帧 CPU enqueue P50 为 **1.02 ms**，GPU 完成 P50 / P95 为 **20.59 / 24.59 ms**。10 万点的独立 `trtexec` 分别测得 **1.13 ms** 和 **38.24 / 43.97 ms**。压力表使用现有点云处理函数，`trtexec` 使用固定输入与持续提交，两者保留各自测量口径。[单帧基线](../build/frnet_nsight/sample/baseline.log) · [10 万点基线](../build/frnet_nsight/100k/baseline.log)

| Nsight Systems 稳态 | 样本数 | Kernel / 帧 | 设备拷贝 / 帧 | GPU 内部空隙 P50 | GPU 活动占比 P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单帧 · 交付 | 49 | 193 | 8 | 0.141 ms | 99.24% |
| 10 万点 · 交付 | 49 | 193 | 8 | 0.144 ms | 99.58% |
| 10 万点 · 临时 | 49 | 193 | 8 | 0.143 ms | 99.54% |
| 100 万点 · 临时 | 9 | 193 | 8 | 0.131 ms | 99.96% |

每帧活动占比用所有 kernel 和设备拷贝区间的并集除以首尾 GPU 活动的跨度，表示该帧在 GPU 上有工作执行的时间比例。10 万点交付引擎的 CPU `cudaEventSynchronize` 中位数为 **35.09 ms**，大部分与 GPU 活动重叠。提交 API 压缩的空间主要体现在 CPU 侧。11 月 23 日固定单帧的 CUDA Graph 对照也将 enqueue 从 1.31–1.36 ms 降至 0.019 ms，GPU 完成时间仍约 20 ms。[时间线汇总](../build/frnet_nsight/timeline_summary.txt) · [10 万点 CUDA API 汇总](../build/frnet_nsight/100k/frnet_inference_stats.txt) · [历史 CUDA Graph 对照](../build/frnet_nsight/same_frame_B_graph.log)

### GPU 时间落在哪些算子

表中是稳态帧 **各组 kernel 平均累计时间**，括号内为占全部 kernel 累计时长的比例。并行 stream 上的 kernel 可重叠，因而这些数值适合核对工作分布，整帧延迟使用独立测量结果。[完整归因表与 Grid/Block](../build/frnet_nsight/timeline_summary.txt)

| Kernel | 单帧 · 交付 | 10 万点 · 交付 | 10 万点 · 临时 | 100 万点 · 临时 |
| --- | ---: | ---: | ---: | ---: |
| MatMul / Gemm | 3.52 ms (18.5%) | 8.54 ms (23.8%) | 7.74 ms (24.7%) | **85.74 ms (27.6%)** |
| Myelin Gather / Concat 融合 | 3.80 ms (19.9%) | 7.31 ms (20.3%) | 6.88 ms (21.9%) | **79.29 ms (25.5%)** |
| 其余 Myelin 融合（逐元素、重排等） | 2.83 ms (14.8%) | 7.26 ms (20.2%) | 6.12 ms (19.5%) | **80.17 ms (25.8%)** |
| 六次 `poolFrustumMax` | 2.47 ms (12.9%) | 4.11 ms (11.5%) | 3.58 ms (11.4%) | 35.54 ms (11.4%) |
| 张量格式转换 kernel | 1.46 ms (7.7%) | 3.47 ms (9.7%) | 2.50 ms (8.0%) | 23.60 ms (7.6%) |
| 网格卷积 | 4.79 ms (25.1%) | 4.90 ms (13.7%) | 4.28 ms (13.6%) | 4.93 ms (1.6%) |
| 其余 kernel | 0.20 ms (1.1%) | 0.31 ms (0.9%) | 0.27 ms (0.8%) | 1.13 ms (0.4%) |

同一临时引擎下，以下是关键单次调用的时间线 P50。点级张量随 N 扩大，网格卷积仍在相同的 `480 × 32` 模型网格上运行。FRNet 通过点级和网格级双分支交换特征，点级矩阵和反复索引可以随 N 增长，即使网格大小固定。[完整时间线统计](../build/frnet_nsight/timeline_summary.txt) · [FRNet 论文](https://arxiv.org/abs/2312.04484)

| TensorRT 层 / kernel | 10 万点 · 临时 | 100 万点 · 临时 |
| --- | ---: | ---: |
| 第一处点融合前的特征拼接 `__myl_Conc_myl140_1` | 1.68 ms | **19.70 ms** |
| 融合算术、索引与拼接 `__myl_…ReshGathConc_myl98_1` | 1.10 ms | **15.18 ms** |
| 切片、转换、索引与拼接 `__myl_…GathConc_myl35_2` | 0.87 ms | **14.40 ms** |
| `/backbone/point_fuse_layer1/point_fuse_layer1_0/MatMul` | 0.94 ms | **12.27 ms** |

原始 Nsight Systems 报告可在 GUI 中打开，沿 `CUDA API → ExecutionContext::enqueue → GPU stream` 查看同一轮提交、设备活动与 NVTX 对应关系。[单帧](../build/frnet_nsight/sample/frnet_inference.nsys-rep) · [10 万点交付](../build/frnet_nsight/100k/frnet_inference.nsys-rep) · [10 万点临时](../build/frnet_nsight/100k-wide/frnet_inference.nsys-rep) · [100 万点临时](../build/frnet_nsight/1m/frnet_inference.nsys-rep)

## 4. Nsight Compute 硬件计数器

普通用户首次采集返回 `ERR_NVGPUCTRPERM`，驱动设置为 `RmProfilingAdminOnly=1`。通过系统管理员授权后完成六个 kernel 样本，每个样本 14 次 replay pass。采集包含 `SpeedOfLight`、`MemoryWorkloadAnalysis`、`Occupancy`、`SchedulerStats` 和 `WarpStateStats`。启用 kernel replay 并使用动态 GPU 时钟，百万点两个样本使用系统内存备份 replay 状态。这里使用计数器判断资源限制，kernel 延迟采用 Systems 的观测值。[首次权限日志](../build/frnet_nsight/100k/ncu_permission_probe.log) · [百万点 replay 日志](../build/frnet_nsight/1m/point_concat.log) · [NVIDIA 权限说明](https://developer.nvidia.com/ERR_NVGPUCTRPERM) · [Nsight Compute 指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

| 采样 kernel | DRAM 吞吐 | DRAM 峰值占比 | Tensor Core 活动 | 实测占用率 | L2 命中率 | 每周期可发射 warp / 调度器 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 特征 Concat · 10 万交付 | 218.0 GB/s | **86.3%** | 0% | 79.5% | 49.0% | 0.068 |
| 特征 Concat · 100 万临时 | 221.0 GB/s | **87.5%** | 0% | 79.1% | 50.3% | 0.065 |
| 第一处点融合 MatMul · 10 万交付 | 235.2 GB/s | **93.2%** | 59.2% | 16.7% | 84.8% | 0.145 |
| `/voxel_encoder/ScatterElements_2` · 10 万交付 | 156.0 GB/s | 61.8% | 0% | 89.3% | 59.8% | 0.433 |
| `/voxel_encoder/ScatterElements_2` · 100 万临时 | 153.2 GB/s | 60.7% | 0% | 88.3% | 58.2% | 0.542 |
| 网格 3×3 小卷积 · 10 万交付 | 116.5 GB/s | 46.3% | 32.8% | 8.3% | 87.2% | 0.179 |

最后一行是 `1 × 15` grid 的网格卷积，用于硬件资源对照。交付引擎中第一处卷积融合层的 kernel grid 是 `2 × 240`，该层的时间来自 Systems。同名卷积 kernel 会被不同层复用，选中实例可用 NVTX 的 launch 顺序和 Grid/Block 核实。[Concat CSV](../build/frnet_nsight/100k/point_concat.csv) · [MatMul CSV](../build/frnet_nsight/100k/point_matmul.csv) · [归约 CSV](../build/frnet_nsight/100k/pool.csv) · [网格卷积 CSV](../build/frnet_nsight/100k/grid_conv.csv) · [百万点 Concat CSV](../build/frnet_nsight/1m/point_concat.csv) · [百万点归约 CSV](../build/frnet_nsight/1m/pool.csv)

- **点特征拼接受显存带宽和访存依赖限制。** 百万点样本即使有 79.1% 的 warp 占用率，每个调度器平均每周期也只有 0.065 个 warp 可发射。Long Scoreboard 约为每条已发射指令 156 个 warp 等待周期。用该样本的 DRAM 吞吐乘以计数器采样时长，估算单次拼接产生约 **2.60 GB** 的 DRAM 流量。对应 `[N,640]` FP16 连续中间张量本身约 **1.19 GiB**。[百万点 Concat 原始报告](../build/frnet_nsight/1m/point_concat.ncu-rep) · [指标定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- **点级 MatMul 同时消耗大量读写和 Tensor Core 算力。** `point_fuse_layer1` 的权重为 `[640,256]`，以每个乘加 2 FLOP 计，10 万点和百万点实际网络形状分别约为 34.56 和 327.76 GFLOP。10 万点采样中 DRAM 达峰值的 93.2%，Tensor Core 活动为 59.2%。该 tactic 使用 158 个寄存器/线程，寄存器与共享内存各自将并行 block 数限制为 1 block/SM。这个采样结果对应交付引擎的具体 tactic，百万点换用了另一种 MatMul kernel。[优化 ONNX](../samples/nuscenes_scene_0916/frnet_frustum_max.onnx) · [10 万点 MatMul 原始报告](../build/frnet_nsight/100k/point_matmul.ncu-rep)
- **最大值归约随点数增长，但耗时占比大致稳定。** 同一扩容引擎从 3.58 ms 增到 35.54 ms，占 kernel 时间约 11.4%。所采 `half2` 归约的 DRAM 峰值占比约 61%，仍存在访存等待。代码通过 `inverse_map` 找网格并更新原子最大值，热点网格上的原子竞争程度需要额外的计数或同数据分段归约对照来量化。[插件实现](../src/lidar_frnet_ros1/lib/frustum_plugins.cu) · [百万点归约原始报告](../build/frnet_nsight/1m/pool.ncu-rep)

后续若继续优化推理，优先处理 **Gather/Concat 到点级 MatMul 之间的大张量物化和格式转换**。验证时以同一输入和同一引擎 profile 对比 TensorRT 推理 P50/P95、DRAM 字节数和输出一致性。对百万点的当前负载，GPU 帧内空隙约 0.13 ms，适合将 CUDA Graph 的收益目标定位为降低 CPU 提交开销。

## 5. 复现命令

以下命令使用工作区中已生成的离线压测工具、真实 CUDA 输入导出工具和脚本。原始数据与报告路径见上各节。

### 5.1 重跑压力测试

```bash
cd /home/xqh/perception/ws_frnet
source /home/xqh/env/cuda12_trt10.sh
source devel/setup.bash
/usr/bin/python3 build/frnet_stress_points/probe_cuda.py

build/frnet_stress_points/stress \
  samples/nuscenes_scene_0916/nuscenes_scene_0916.bag \
  samples/nuscenes_scene_0916/frnet_nuscenes.yaml \
  samples/nuscenes_scene_0916/frnet_frustum_max.onnx both \
  build/frnet_stress_points/current_rerun.tsv 30

bash build/frnet_stress_points/retry_large.sh
```

`retry_large.sh` 使用已生成的 `expanded.yaml` 和同一优化 ONNX 重建 4 GiB workspace 的临时引擎，随后跑同一引擎的两档点数。构建完成后也可用 `stress` 直接读取缓存，参数改为该目录下的 `expanded_w4g.yaml` 和 `expanded_w4g.onnx` 引擎文件前缀。[构建与压测脚本](../build/frnet_stress_points/retry_large.sh)

### 5.2 重采 Systems 与 Compute

```bash
bash build/frnet_nsight/run_timelines.sh
/usr/bin/python3 build/frnet_nsight/summarize_timelines.py \
  > build/frnet_nsight/timeline_summary.txt

# 当前驱动设置下由系统管理员授权读取 GPU 硬件计数器
sudo /usr/bin/bash build/frnet_nsight/run_kernel_profiles.sh
```

Systems 产物为 `.nsys-rep`、SQLite 和汇总文本，Compute 产物为每个 kernel 的 `.ncu-rep`、CSV 和采集日志。单个 kernel 可使用 `FRNET_PROFILE_CASE=100k bash build/frnet_nsight/profile_inference.sh kernel poolFrustumMax pool_rerun 6` 在拥有计数器权限的 shell 中重采。这个调用跳过前六次匹配，从下一帧采集第一处归约。[Systems 采集入口](../build/frnet_nsight/run_timelines.sh) · [Compute 采集入口](../build/frnet_nsight/run_kernel_profiles.sh) · [Nsight Compute CLI 文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
