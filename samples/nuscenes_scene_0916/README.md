# nuScenes scene-0916 回放

这个 ROS1 bag 包含 nuScenes `scene-0916` 的 399 帧车顶雷达点云和 41 帧同时间戳的逐点标注。场景时长 19.9 秒，文件大小约 194 MiB。

| 话题 | 帧数 | 内容 |
| --- | ---: | --- |
| `/nuscenes/lidar_top` | 399 | `LIDAR_TOP` 坐标系下的 XYZI 点云，使用原始强度数值 |
| `/nuscenes/lidarseg/ground_truth` | 41 | 同坐标系下的 `class_id` 和 `rgb` |

`frnet.onnx` 指向工作区已有的 17 类原始 ONNX。`frnet_frustum_max.onnx` 为第一阶段按格原子最大值归约版。`frnet_fused.onnx` 使用相同权重和四路输入，在此基础上进一步融合了 BN 折叠、网格-点线性拆解（`FrnetGatherAddReluPool`）、`mlps.0` 网格前移（`FrnetGatherAdd`）和零拷贝/残差 Tensor Core GEMM（`FrnetConcatGemmRelu` / `FrnetGemmReluAdd`），399 帧推理 P50 降至 9.69 ms。`frnet_nuscenes.yaml` 使用旧版 Autoware FRNet 的类别顺序和投影参数。逐点标注映射到同一类别顺序，预测和标注使用相同配色。[nuScenes 类别映射](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/lidarseg/README.md)

## 启动节点

```bash
cd /home/xqh/perception/ws_frnet
source /home/xqh/env/cuda12_trt10.sh
source devel/setup.bash

sample="$PWD/samples/nuscenes_scene_0916"
roslaunch lidar_frnet_ros1 lidar_frnet.launch \
  onnx_path:="$sample/frnet_fused.onnx" \
  config_file:="$sample/frnet_nuscenes.yaml" \
  input_pointcloud:=/nuscenes/lidar_top \
  use_voxel_grid:=false
```

另开终端循环播放。

```bash
cd /home/xqh/perception/ws_frnet
source /home/xqh/env/cuda12_trt10.sh
source devel/setup.bash
rosbag play --loop --rate 0.5 samples/nuscenes_scene_0916/nuscenes_scene_0916.bag
```

桌面终端运行 launch 时会自动打开 RViz，固定坐标系为 `LIDAR_TOP`，两层点云均已配置 `RGB8`。启动时显示 FRNet 预测，在标注关键帧暂停回放并切换 `FRNet Segmentation` 和 `nuScenes Ground Truth` 即可对照。终端会按输入点云时间戳打印每帧的预处理、推理、后处理和总耗时。

| 内容 | 话题 |
| --- | --- |
| FRNet 预测 | `/lidar_frnet/output/pointcloud/visualization` |
| 数据集标注 | `/nuscenes/lidarseg/ground_truth` |

## 完整补点和 CUDA Graph

样例使用 `interpolation_stride: 1` 完整补点。把 `onnx_path` 指向 `frnet.onnx` 即可用原始引擎做同点数对照。

`use_cuda_graph:=true` 已支持**无损 Shape Bucketing（1024 点 / 512 格步长）与共享显存多桶 CUDA Graph 缓存**。本场景 399 帧虽有 399 组不同的点数与网格数，但仅需捕获 5 个桶即可实现 **97.5% Graph 命中率**，41 帧 mIoU 完全无损（`66.94%`），端到端 P50 再降约 `0.4 ms`。

如需进一步压缩延迟与引擎体积，可使用本目录的 40 帧标定表 `calib_scales.json` 导出 42 层敏感保护显式 INT8 模型，并以 `trt_precision:=int8 use_cuda_graph:=true` 启动（相对 FP16 推理/总耗时再降约 8%，41 帧 mIoU `66.84%`，仅 −0.10 pp）：

```bash
python3 src/lidar_frnet_ros1/scripts/quantize_frnet_onnx.py \
  "$sample/frnet_fused.onnx" "$sample/calib_scales.json" "$sample/frnet_fused_int8_sens.onnx"

roslaunch lidar_frnet_ros1 lidar_frnet.launch \
  onnx_path:="$sample/frnet_fused_int8_sens.onnx" \
  config_file:="$sample/frnet_nuscenes.yaml" \
  input_pointcloud:=/nuscenes/lidar_top \
  use_voxel_grid:=false trt_precision:=int8 use_cuda_graph:=true
```

更新原始 ONNX 后，可用安装了 `onnx` 和 `numpy` 的 Python 重新生成优化版。节点会按新模型自动构建缓存。

```bash
python3 src/lidar_frnet_ros1/scripts/optimize_frnet_onnx.py \
  "$sample/frnet.onnx" "$sample/frnet_fused.onnx"
```

## 逐点验证

完整补点基线使用工作区的 ONNX 和 TensorRT FP16。在 0.5 倍速回放中收到全部 399 帧分割输出，时间戳与输入一致。在 41 帧标注中，按时间戳和 XYZ 坐标匹配原始点，统计下表。`unknown` 标注和模型插值生成的点未计入。工作区权重的 SHA-256 与 Autoware v1 发布记录不同，结果对应当前文件。[Autoware v1 模型记录](https://github.com/autowarefoundation/autoware/blob/1.6.0/ansible/roles/artifacts/tasks/main.yaml)

| 标注类别 | 正确分类点数 / 标注点数 |
| --- | ---: |
| 自行车 | 0 / 45 |
| 公交车 | 8,516 / 8,815 |
| 汽车 | 74,659 / 77,538 |
| 摩托车 | 2,497 / 3,640 |
| 行人 | 5,680 / 6,636 |
| 卡车 | 16,237 / 17,166 |
| 可行驶路面 | 408,047 / 415,468 |
| 其他平面 | 0 / 4 |
| 人行道 | 23,605 / 61,120 |
| 地形 | 111,434 / 123,217 |
| 人造物 | 127,007 / 143,661 |
| 植被 | 209,335 / 217,116 |

点云和标注来自 Motional 的 nuScenes v1.0-mini 和 nuScenes-lidarseg mini。原始数据按 CC BY-NC-SA 4.0 及 nuScenes 数据条款提供。[官方数据教程](https://www.nuscenes.org/tutorials/nuscenes_lidarseg_panoptic_tutorial.html) · [nuScenes 论文](https://openaccess.thecvf.com/content_CVPR_2020/papers/Caesar_nuScenes_A_Multimodal_Dataset_for_Autonomous_Driving_CVPR_2020_paper.pdf)
