// Licensed under the Apache License, Version 2.0.

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

namespace lidar_frnet_ros1
{
using namespace nvinfer1;
constexpr int threads_per_block = 128;
constexpr PluginFieldCollection no_fields{0, nullptr};

// ============================================================================
// Atomic Max Helpers (with non-atomic fast-path pre-check)
// ============================================================================

__device__ __forceinline__ void accumulateMax(float * target, float value)
{
  if (isnan(value) || *target >= value) return;
  const int bits = __float_as_int(value);
  // Float bits are ordered as signed integers for positives. For negatives unsigned
  // order is reversed, with every positive bit pattern below the negative range.
  if (bits >= 0) {
    atomicMax(reinterpret_cast<int *>(target), bits);
  } else {
    atomicMin(reinterpret_cast<unsigned *>(target), static_cast<unsigned>(bits));
  }
}

__device__ __forceinline__ void accumulateMax(__half2 * target, __half2 value)
{
  auto * bits = reinterpret_cast<unsigned *>(target);
  unsigned previous = *bits;
  for (;;) {
    const __half2_raw current{
      static_cast<uint16_t>(previous), static_cast<uint16_t>(previous >> 16U)};
    const __half2_raw maximum = __hmax2(__half2(current), value);
    const unsigned result =
      static_cast<unsigned>(maximum.x) | (static_cast<unsigned>(maximum.y) << 16U);
    if (result == previous) return;
    const unsigned observed = atomicCAS(bits, previous, result);
    if (observed == previous) return;
    previous = observed;
  }
}

// Fast-path for non-negative post-ReLU values into zero-initialized output.
// Both half lanes are >= +0.0 (sign bit 0), so skipping 0 avoids most atomics.
__device__ __forceinline__ void accumulateMaxNonNeg(__half2 * target, __half2 value)
{
  const unsigned val_bits = *reinterpret_cast<const unsigned *>(&value);
  if (val_bits == 0U) return;
  auto * bits = reinterpret_cast<unsigned *>(target);
  unsigned previous = *bits;
  const uint16_t vx = static_cast<uint16_t>(val_bits);
  const uint16_t vy = static_cast<uint16_t>(val_bits >> 16U);
  for (;;) {
    const uint16_t px = static_cast<uint16_t>(previous);
    const uint16_t py = static_cast<uint16_t>(previous >> 16U);
    const uint16_t rx = vx > px ? vx : px;
    const uint16_t ry = vy > py ? vy : py;
    const unsigned result = static_cast<unsigned>(rx) | (static_cast<unsigned>(ry) << 16U);
    if (result == previous) return;
    const unsigned observed = atomicCAS(bits, previous, result);
    if (observed == previous) return;
    previous = observed;
  }
}

__device__ __forceinline__ void accumulateMaxNonNeg(float * target, float value)
{
  if (!(value > 0.0f) || *target >= value) return;
  atomicMax(reinterpret_cast<int *>(target), __float_as_int(value));
}

// ============================================================================
// Plugin 1: FrnetFrustumAtomicMax (v1 — warp-per-point, zero 64-bit div/mod)
// ============================================================================

template <typename T>
__global__ void poolFrustumMaxWarp(
  const int64_t * __restrict__ inverse_map, const T * __restrict__ updates, int64_t points,
  int64_t voxels, int64_t units_per_point, T * __restrict__ output)
{
  constexpr int warps_per_block = threads_per_block / 32;
  const int warp_local = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t point = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_local;
  if (point >= points) return;

  int64_t voxel = 0;
  if (lane == 0) {
    voxel = inverse_map[point];
  }
  const uint32_t v_lo = __shfl_sync(0xffffffffU, static_cast<uint32_t>(voxel), 0);
  const uint32_t v_hi = __shfl_sync(0xffffffffU, static_cast<uint32_t>(voxel >> 32), 0);
  voxel = (static_cast<int64_t>(v_hi) << 32) | v_lo;
  if (voxel < 0 || voxel >= voxels) return;

  const T * src = updates + point * units_per_point;
  T * dst = output + voxel * units_per_point;
  for (int64_t u = lane; u < units_per_point; u += 32) {
    accumulateMax(dst + u, src[u]);
  }
}

class FrustumMaxPlugin final
  : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
  IPluginCapability * getCapabilityInterface(PluginCapabilityType type) noexcept override
  {
    switch (type) {
      case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore *>(this);
      case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild *>(this);
      case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime *>(this);
    }
    return nullptr;
  }
  IPluginV3 * clone() noexcept override { return new (std::nothrow) FrustumMaxPlugin(); }
  const char * getPluginName() const noexcept override { return "FrnetFrustumAtomicMax"; }
  const char * getPluginVersion() const noexcept override { return "1"; }
  const char * getPluginNamespace() const noexcept override { return ""; }
  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t getOutputDataTypes(
    DataType * output, int32_t nb_outputs, const DataType * input,
    int32_t nb_inputs) const noexcept override
  {
    if (nb_inputs != 3 || nb_outputs != 1) return -1;
    output[0] = input[0];
    return 0;
  }

  int32_t getOutputShapes(
    const DimsExprs * in, int32_t nb_inputs, const DimsExprs *, int32_t nb_shape_inputs,
    DimsExprs * out, int32_t nb_outputs, IExprBuilder &) noexcept override
  {
    if (nb_inputs != 3 || nb_outputs != 1 || nb_shape_inputs != 0 ||
        in[0].nbDims != 2 || in[1].nbDims != 1 || in[2].nbDims != 2) return -1;
    out[0] = in[0];
    return 0;
  }

  bool supportsFormatCombination(
    int32_t pos, const DynamicPluginTensorDesc * tensors, int32_t nb_inputs,
    int32_t nb_outputs) noexcept override
  {
    if (nb_inputs != 3 || nb_outputs != 1 || pos < 0 || pos >= 4 ||
        tensors[pos].desc.format != TensorFormat::kLINEAR) return false;
    const auto type = tensors[pos].desc.type;
    if (pos == 0) return type == DataType::kFLOAT || type == DataType::kHALF;
    return type == (pos == 1 ? DataType::kINT64 : tensors[0].desc.type);
  }

  int32_t configurePlugin(
    const DynamicPluginTensorDesc *, int32_t, const DynamicPluginTensorDesc *,
    int32_t) noexcept override { return 0; }

  int32_t onShapeChange(
    const PluginTensorDesc * in, int32_t nb_inputs, const PluginTensorDesc *,
    int32_t nb_outputs) noexcept override
  {
    if (nb_inputs != 3 || nb_outputs != 1) return -1;
    const auto voxels = in[0].dims.d[0];
    const auto channels = in[0].dims.d[1];
    const auto points = in[1].dims.d[0];
    if (voxels <= 0 || points <= 0 || channels <= 0 ||
        in[2].dims.d[0] != points || in[2].dims.d[1] != channels ||
        (in[0].type == DataType::kHALF && channels % 2 != 0)) return -1;
    return 0;
  }

  int32_t enqueue(
    const PluginTensorDesc * in, const PluginTensorDesc *, const void * const * input,
    void * const * output, void *, cudaStream_t stream) noexcept override
  {
    const auto voxels = in[0].dims.d[0];
    const auto channels = in[0].dims.d[1];
    const auto points = in[1].dims.d[0];
    const bool half = in[0].type == DataType::kHALF;
    const auto bytes = static_cast<size_t>(voxels) * channels * (half ? sizeof(__half) : sizeof(float));
    if (cudaMemcpyAsync(output[0], input[0], bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return -1;
    }
    const auto * inverse_map = static_cast<const int64_t *>(input[1]);
    const auto units_per_point = half ? channels / 2 : channels;
    constexpr int warps_per_block = threads_per_block / 32;
    const auto blocks = static_cast<unsigned int>((points + warps_per_block - 1) / warps_per_block);
    if (half) {
      poolFrustumMaxWarp<<<blocks, threads_per_block, 0, stream>>>(
        inverse_map, static_cast<const __half2 *>(input[2]), points, voxels, units_per_point,
        static_cast<__half2 *>(output[0]));
    } else {
      poolFrustumMaxWarp<<<blocks, threads_per_block, 0, stream>>>(
        inverse_map, static_cast<const float *>(input[2]), points, voxels, units_per_point,
        static_cast<float *>(output[0]));
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
  }

  IPluginV3 * attachToContext(IPluginResourceContext *) noexcept override { return clone(); }
  const PluginFieldCollection * getFieldsToSerialize() noexcept override { return &no_fields; }
};

class FrustumMaxCreator final : public IPluginCreatorV3One
{
public:
  const char * getPluginName() const noexcept override { return "FrnetFrustumAtomicMax"; }
  const char * getPluginVersion() const noexcept override { return "1"; }
  const char * getPluginNamespace() const noexcept override { return ""; }
  const PluginFieldCollection * getFieldNames() noexcept override { return &no_fields; }
  IPluginV3 * createPlugin(
    const char *, const PluginFieldCollection *, TensorRTPhase) noexcept override
  {
    return new (std::nothrow) FrustumMaxPlugin();
  }
};

// ============================================================================
// Plugin 2: FrnetGatherAddReluPool
//   Fuses: grid index (coors / stride) + Gather(grid_nhwc) + Add(point_proj)
//          + ReLU + FrustumMaxPool(inverse_map -> voxel_out)
// ============================================================================

__device__ __forceinline__ __half2 reluHalf2Clean(__half2 v)
{
  const __half2 zero2 = __float2half2_rn(0.0f);
  __half2 r = __hmax2(v, zero2);
  // Mask sign bits so -0.0 becomes +0.0 (0x0000) for exact non-neg uint16 ordering.
  unsigned bits = *reinterpret_cast<const unsigned *>(&r) & 0x7fff7fffU;
  return *reinterpret_cast<const __half2 *>(&bits);
}

// Fast vectorized FP16 path: C % 8 == 0, 16 threads per point (8 points/block for 128 threads)
// For C=128, each of the 16 threads handles exactly 1 x uint4 (8 halfs = 4 half2).
__global__ void gatherAddReluPoolHalfVec(
  const __half * __restrict__ point_proj,
  const __half * __restrict__ grid_proj,
  const int64_t * __restrict__ coors,
  const int64_t * __restrict__ inverse_map,
  __half * __restrict__ point_out,
  __half * __restrict__ voxel_out,
  int64_t points, int64_t voxels, int32_t B, int32_t H, int32_t W, int32_t C, int32_t stride)
{
  constexpr int threads_per_pt = 16;
  constexpr int pts_per_block = threads_per_block / threads_per_pt;  // 8
  const int local_pt = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int64_t pt = static_cast<int64_t>(blockIdx.x) * pts_per_block + local_pt;
  if (pt >= points) return;

  const int32_t b = static_cast<int32_t>(coors[pt * 3 + 0]);
  const int32_t y = static_cast<int32_t>(coors[pt * 3 + 1]) / stride;
  const int32_t x = static_cast<int32_t>(coors[pt * 3 + 2]) / stride;
  const int64_t voxel = inverse_map[pt];

  const int64_t grid_row = (static_cast<int64_t>(b) * H + y) * W + x;
  const bool valid_grid = (b >= 0 && b < B && y >= 0 && y < H && x >= 0 && x < W);
  const bool valid_voxel = (voxel >= 0 && voxel < voxels);

  const int vecs_per_pt = C >> 3;  // C / 8
  const uint4 * p_in = reinterpret_cast<const uint4 *>(point_proj + pt * C);
  const uint4 * g_in = reinterpret_cast<const uint4 *>(grid_proj + grid_row * C);
  uint4 * p_out = reinterpret_cast<uint4 *>(point_out + pt * C);
  __half2 * v_out = reinterpret_cast<__half2 *>(voxel_out + voxel * C);

  for (int v = lane; v < vecs_per_pt; v += threads_per_pt) {
    uint4 pv = p_in[v];
    uint4 gv = valid_grid ? g_in[v] : make_uint4(0U, 0U, 0U, 0U);
    __half2 * ph = reinterpret_cast<__half2 *>(&pv);
    const __half2 * gh = reinterpret_cast<const __half2 *>(&gv);
    ph[0] = reluHalf2Clean(__hadd2(ph[0], gh[0]));
    ph[1] = reluHalf2Clean(__hadd2(ph[1], gh[1]));
    ph[2] = reluHalf2Clean(__hadd2(ph[2], gh[2]));
    ph[3] = reluHalf2Clean(__hadd2(ph[3], gh[3]));
    p_out[v] = pv;

    if (valid_voxel) {
      const int h2_base = v << 2;
      accumulateMaxNonNeg(v_out + h2_base + 0, ph[0]);
      accumulateMaxNonNeg(v_out + h2_base + 1, ph[1]);
      accumulateMaxNonNeg(v_out + h2_base + 2, ph[2]);
      accumulateMaxNonNeg(v_out + h2_base + 3, ph[3]);
    }
  }
}

__global__ void gatherAddReluPoolFloat(
  const float * __restrict__ point_proj,
  const float * __restrict__ grid_proj,
  const int64_t * __restrict__ coors,
  const int64_t * __restrict__ inverse_map,
  float * __restrict__ point_out,
  float * __restrict__ voxel_out,
  int64_t points, int64_t voxels, int32_t B, int32_t H, int32_t W, int32_t C, int32_t stride)
{
  constexpr int warps_per_block = threads_per_block / 32;
  const int warp_local = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t pt = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_local;
  if (pt >= points) return;

  const int32_t b = static_cast<int32_t>(coors[pt * 3 + 0]);
  const int32_t y = static_cast<int32_t>(coors[pt * 3 + 1]) / stride;
  const int32_t x = static_cast<int32_t>(coors[pt * 3 + 2]) / stride;
  const int64_t voxel = inverse_map[pt];

  const int64_t grid_row = (static_cast<int64_t>(b) * H + y) * W + x;
  const bool valid_grid = (b >= 0 && b < B && y >= 0 && y < H && x >= 0 && x < W);
  const bool valid_voxel = (voxel >= 0 && voxel < voxels);

  const float * p_in = point_proj + pt * C;
  const float * g_in = grid_proj + grid_row * C;
  float * p_out = point_out + pt * C;
  float * v_out = voxel_out + voxel * C;

  for (int c = lane; c < C; c += 32) {
    const float val = fmaxf(p_in[c] + (valid_grid ? g_in[c] : 0.0f), 0.0f);
    p_out[c] = val;
    if (valid_voxel) {
      accumulateMaxNonNeg(v_out + c, val);
    }
  }
}

static int32_t parseStrideField(const PluginFieldCollection * fc) noexcept
{
  int32_t stride = 1;
  if (!fc || !fc->fields) return stride;
  for (int32_t i = 0; i < fc->nbFields; ++i) {
    const auto & f = fc->fields[i];
    if (f.name && std::strcmp(f.name, "stride") == 0 && f.data && f.length >= 1) {
      if (f.type == PluginFieldType::kINT32) {
        stride = *static_cast<const int32_t *>(f.data);
      } else if (f.type == PluginFieldType::kINT64) {
        stride = static_cast<int32_t>(*static_cast<const int64_t *>(f.data));
      }
    }
  }
  return stride > 0 ? stride : 1;
}

class GatherAddReluPoolPlugin final
  : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
  explicit GatherAddReluPoolPlugin(int32_t stride) noexcept : stride_(stride)
  {
    field_ = PluginField{"stride", &stride_, PluginFieldType::kINT32, 1};
    fc_ = PluginFieldCollection{1, &field_};
  }

  IPluginCapability * getCapabilityInterface(PluginCapabilityType type) noexcept override
  {
    switch (type) {
      case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore *>(this);
      case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild *>(this);
      case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime *>(this);
    }
    return nullptr;
  }
  IPluginV3 * clone() noexcept override { return new (std::nothrow) GatherAddReluPoolPlugin(stride_); }
  const char * getPluginName() const noexcept override { return "FrnetGatherAddReluPool"; }
  const char * getPluginVersion() const noexcept override { return "1"; }
  const char * getPluginNamespace() const noexcept override { return ""; }
  int32_t getNbOutputs() const noexcept override { return 2; }

  int32_t getOutputDataTypes(
    DataType * output, int32_t nb_outputs, const DataType * input,
    int32_t nb_inputs) const noexcept override
  {
    if (nb_inputs != 5 || nb_outputs != 2) return -1;
    output[0] = input[0];
    output[1] = input[0];
    return 0;
  }

  int32_t getOutputShapes(
    const DimsExprs * in, int32_t nb_inputs, const DimsExprs *, int32_t nb_shape_inputs,
    DimsExprs * out, int32_t nb_outputs, IExprBuilder &) noexcept override
  {
    if (nb_inputs != 5 || nb_outputs != 2 || nb_shape_inputs != 0 ||
        in[0].nbDims != 2 || in[1].nbDims != 4 || in[2].nbDims != 2 ||
        in[3].nbDims != 1 || in[4].nbDims != 2) return -1;
    out[0] = in[0];
    out[1].nbDims = 2;
    out[1].d[0] = in[4].d[0];
    out[1].d[1] = in[0].d[1];
    return 0;
  }

  bool supportsFormatCombination(
    int32_t pos, const DynamicPluginTensorDesc * tensors, int32_t nb_inputs,
    int32_t nb_outputs) noexcept override
  {
    if (nb_inputs != 5 || nb_outputs != 2 || pos < 0 || pos >= 7 ||
        tensors[pos].desc.format != TensorFormat::kLINEAR) return false;
    const auto type = tensors[pos].desc.type;
    if (pos == 0) return type == DataType::kFLOAT || type == DataType::kHALF;
    if (pos == 2 || pos == 3 || pos == 4) return type == DataType::kINT64;
    return type == tensors[0].desc.type;
  }

  int32_t configurePlugin(
    const DynamicPluginTensorDesc *, int32_t, const DynamicPluginTensorDesc *,
    int32_t) noexcept override { return 0; }

  int32_t onShapeChange(
    const PluginTensorDesc * in, int32_t nb_inputs, const PluginTensorDesc *,
    int32_t nb_outputs) noexcept override
  {
    if (nb_inputs != 5 || nb_outputs != 2) return -1;
    const auto N = in[0].dims.d[0];
    const auto C = in[0].dims.d[1];
    const auto U = in[4].dims.d[0];
    if (N <= 0 || C <= 0 || U <= 0 || in[1].dims.d[3] != C ||
        in[2].dims.d[0] != N || in[2].dims.d[1] != 3 || in[3].dims.d[0] != N ||
        (in[0].type == DataType::kHALF && (C % 8 != 0))) return -1;
    return 0;
  }

  int32_t enqueue(
    const PluginTensorDesc * in, const PluginTensorDesc *, const void * const * input,
    void * const * output, void *, cudaStream_t stream) noexcept override
  {
    const auto N = in[0].dims.d[0];
    const auto C = static_cast<int32_t>(in[0].dims.d[1]);
    const auto B = static_cast<int32_t>(in[1].dims.d[0]);
    const auto H = static_cast<int32_t>(in[1].dims.d[1]);
    const auto W = static_cast<int32_t>(in[1].dims.d[2]);
    const auto U = in[4].dims.d[0];
    const bool half = in[0].type == DataType::kHALF;
    const size_t voxel_bytes = static_cast<size_t>(U) * C * (half ? sizeof(__half) : sizeof(float));
    if (cudaMemsetAsync(output[1], 0, voxel_bytes, stream) != cudaSuccess) return -1;

    const auto * coors = static_cast<const int64_t *>(input[2]);
    const auto * inverse_map = static_cast<const int64_t *>(input[3]);
    if (half) {
      constexpr int pts_per_block = threads_per_block / 16;
      const auto blocks = static_cast<unsigned int>((N + pts_per_block - 1) / pts_per_block);
      gatherAddReluPoolHalfVec<<<blocks, threads_per_block, 0, stream>>>(
        static_cast<const __half *>(input[0]), static_cast<const __half *>(input[1]),
        coors, inverse_map,
        static_cast<__half *>(output[0]), static_cast<__half *>(output[1]),
        N, U, B, H, W, C, stride_);
    } else {
      constexpr int warps_per_block = threads_per_block / 32;
      const auto blocks = static_cast<unsigned int>((N + warps_per_block - 1) / warps_per_block);
      gatherAddReluPoolFloat<<<blocks, threads_per_block, 0, stream>>>(
        static_cast<const float *>(input[0]), static_cast<const float *>(input[1]),
        coors, inverse_map,
        static_cast<float *>(output[0]), static_cast<float *>(output[1]),
        N, U, B, H, W, C, stride_);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
  }

  IPluginV3 * attachToContext(IPluginResourceContext *) noexcept override { return clone(); }
  const PluginFieldCollection * getFieldsToSerialize() noexcept override { return &fc_; }

private:
  int32_t stride_;
  PluginField field_{};
  PluginFieldCollection fc_{};
};

class GatherAddReluPoolCreator final : public IPluginCreatorV3One
{
public:
  GatherAddReluPoolCreator() noexcept
  {
    field_ = PluginField{"stride", nullptr, PluginFieldType::kINT32, 1};
    fc_ = PluginFieldCollection{1, &field_};
  }
  const char * getPluginName() const noexcept override { return "FrnetGatherAddReluPool"; }
  const char * getPluginVersion() const noexcept override { return "1"; }
  const char * getPluginNamespace() const noexcept override { return ""; }
  const PluginFieldCollection * getFieldNames() noexcept override { return &fc_; }
  IPluginV3 * createPlugin(
    const char *, const PluginFieldCollection * fc, TensorRTPhase) noexcept override
  {
    return new (std::nothrow) GatherAddReluPoolPlugin(parseStrideField(fc));
  }

private:
  PluginField field_{};
  PluginFieldCollection fc_{};
};

// ============================================================================
// Plugin 3: FrnetGatherAdd
//   Fuses: grid index (coors / stride) + Gather(grid_nhwc) + Add(point_feat)
// ============================================================================

__global__ void gatherAddHalfVec(
  const __half * __restrict__ point_feat,
  const __half * __restrict__ grid_feat,
  const int64_t * __restrict__ coors,
  __half * __restrict__ point_out,
  int64_t points, int32_t B, int32_t H, int32_t W, int32_t C, int32_t stride)
{
  constexpr int threads_per_pt = 16;
  constexpr int pts_per_block = threads_per_block / threads_per_pt;
  const int local_pt = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int64_t pt = static_cast<int64_t>(blockIdx.x) * pts_per_block + local_pt;
  if (pt >= points) return;

  const int32_t b = static_cast<int32_t>(coors[pt * 3 + 0]);
  const int32_t y = static_cast<int32_t>(coors[pt * 3 + 1]) / stride;
  const int32_t x = static_cast<int32_t>(coors[pt * 3 + 2]) / stride;
  const int64_t grid_row = (static_cast<int64_t>(b) * H + y) * W + x;
  const bool valid_grid = (b >= 0 && b < B && y >= 0 && y < H && x >= 0 && x < W);

  const int vecs_per_pt = C >> 3;
  const uint4 * p_in = reinterpret_cast<const uint4 *>(point_feat + pt * C);
  const uint4 * g_in = reinterpret_cast<const uint4 *>(grid_feat + grid_row * C);
  uint4 * p_out = reinterpret_cast<uint4 *>(point_out + pt * C);

  for (int v = lane; v < vecs_per_pt; v += threads_per_pt) {
    uint4 pv = p_in[v];
    uint4 gv = valid_grid ? g_in[v] : make_uint4(0U, 0U, 0U, 0U);
    __half2 * ph = reinterpret_cast<__half2 *>(&pv);
    const __half2 * gh = reinterpret_cast<const __half2 *>(&gv);
    ph[0] = __hadd2(ph[0], gh[0]);
    ph[1] = __hadd2(ph[1], gh[1]);
    ph[2] = __hadd2(ph[2], gh[2]);
    ph[3] = __hadd2(ph[3], gh[3]);
    p_out[v] = pv;
  }
}

__global__ void gatherAddFloat(
  const float * __restrict__ point_feat,
  const float * __restrict__ grid_feat,
  const int64_t * __restrict__ coors,
  float * __restrict__ point_out,
  int64_t points, int32_t B, int32_t H, int32_t W, int32_t C, int32_t stride)
{
  constexpr int warps_per_block = threads_per_block / 32;
  const int warp_local = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t pt = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_local;
  if (pt >= points) return;

  const int32_t b = static_cast<int32_t>(coors[pt * 3 + 0]);
  const int32_t y = static_cast<int32_t>(coors[pt * 3 + 1]) / stride;
  const int32_t x = static_cast<int32_t>(coors[pt * 3 + 2]) / stride;
  const int64_t grid_row = (static_cast<int64_t>(b) * H + y) * W + x;
  const bool valid_grid = (b >= 0 && b < B && y >= 0 && y < H && x >= 0 && x < W);

  const float * p_in = point_feat + pt * C;
  const float * g_in = grid_feat + grid_row * C;
  float * p_out = point_out + pt * C;
  for (int c = lane; c < C; c += 32) {
    p_out[c] = p_in[c] + (valid_grid ? g_in[c] : 0.0f);
  }
}

class GatherAddPlugin final
  : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
  explicit GatherAddPlugin(int32_t stride) noexcept : stride_(stride)
  {
    field_ = PluginField{"stride", &stride_, PluginFieldType::kINT32, 1};
    fc_ = PluginFieldCollection{1, &field_};
  }

  IPluginCapability * getCapabilityInterface(PluginCapabilityType type) noexcept override
  {
    switch (type) {
      case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore *>(this);
      case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild *>(this);
      case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime *>(this);
    }
    return nullptr;
  }
  IPluginV3 * clone() noexcept override { return new (std::nothrow) GatherAddPlugin(stride_); }
  const char * getPluginName() const noexcept override { return "FrnetGatherAdd"; }
  const char * getPluginVersion() const noexcept override { return "1"; }
  const char * getPluginNamespace() const noexcept override { return ""; }
  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t getOutputDataTypes(
    DataType * output, int32_t nb_outputs, const DataType * input,
    int32_t nb_inputs) const noexcept override
  {
    if (nb_inputs != 3 || nb_outputs != 1) return -1;
    output[0] = input[0];
    return 0;
  }

  int32_t getOutputShapes(
    const DimsExprs * in, int32_t nb_inputs, const DimsExprs *, int32_t nb_shape_inputs,
    DimsExprs * out, int32_t nb_outputs, IExprBuilder &) noexcept override
  {
    if (nb_inputs != 3 || nb_outputs != 1 || nb_shape_inputs != 0 ||
        in[0].nbDims != 2 || in[1].nbDims != 4 || in[2].nbDims != 2) return -1;
    out[0] = in[0];
    return 0;
  }

  bool supportsFormatCombination(
    int32_t pos, const DynamicPluginTensorDesc * tensors, int32_t nb_inputs,
    int32_t nb_outputs) noexcept override
  {
    if (nb_inputs != 3 || nb_outputs != 1 || pos < 0 || pos >= 4 ||
        tensors[pos].desc.format != TensorFormat::kLINEAR) return false;
    const auto type = tensors[pos].desc.type;
    if (pos == 0) return type == DataType::kFLOAT || type == DataType::kHALF;
    if (pos == 2) return type == DataType::kINT64;
    return type == tensors[0].desc.type;
  }

  int32_t configurePlugin(
    const DynamicPluginTensorDesc *, int32_t, const DynamicPluginTensorDesc *,
    int32_t) noexcept override { return 0; }

  int32_t onShapeChange(
    const PluginTensorDesc * in, int32_t nb_inputs, const PluginTensorDesc *,
    int32_t nb_outputs) noexcept override
  {
    if (nb_inputs != 3 || nb_outputs != 1) return -1;
    const auto N = in[0].dims.d[0];
    const auto C = in[0].dims.d[1];
    if (N <= 0 || C <= 0 || in[1].dims.d[3] != C ||
        in[2].dims.d[0] != N || in[2].dims.d[1] != 3 ||
        (in[0].type == DataType::kHALF && (C % 8 != 0))) return -1;
    return 0;
  }

  int32_t enqueue(
    const PluginTensorDesc * in, const PluginTensorDesc *, const void * const * input,
    void * const * output, void *, cudaStream_t stream) noexcept override
  {
    const auto N = in[0].dims.d[0];
    const auto C = static_cast<int32_t>(in[0].dims.d[1]);
    const auto B = static_cast<int32_t>(in[1].dims.d[0]);
    const auto H = static_cast<int32_t>(in[1].dims.d[1]);
    const auto W = static_cast<int32_t>(in[1].dims.d[2]);
    const bool half = in[0].type == DataType::kHALF;
    const auto * coors = static_cast<const int64_t *>(input[2]);
    if (half) {
      constexpr int pts_per_block = threads_per_block / 16;
      const auto blocks = static_cast<unsigned int>((N + pts_per_block - 1) / pts_per_block);
      gatherAddHalfVec<<<blocks, threads_per_block, 0, stream>>>(
        static_cast<const __half *>(input[0]), static_cast<const __half *>(input[1]),
        coors, static_cast<__half *>(output[0]), N, B, H, W, C, stride_);
    } else {
      constexpr int warps_per_block = threads_per_block / 32;
      const auto blocks = static_cast<unsigned int>((N + warps_per_block - 1) / warps_per_block);
      gatherAddFloat<<<blocks, threads_per_block, 0, stream>>>(
        static_cast<const float *>(input[0]), static_cast<const float *>(input[1]),
        coors, static_cast<float *>(output[0]), N, B, H, W, C, stride_);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
  }

  IPluginV3 * attachToContext(IPluginResourceContext *) noexcept override { return clone(); }
  const PluginFieldCollection * getFieldsToSerialize() noexcept override { return &fc_; }

private:
  int32_t stride_;
  PluginField field_{};
  PluginFieldCollection fc_{};
};

class GatherAddCreator final : public IPluginCreatorV3One
{
public:
  GatherAddCreator() noexcept
  {
    field_ = PluginField{"stride", nullptr, PluginFieldType::kINT32, 1};
    fc_ = PluginFieldCollection{1, &field_};
  }
  const char * getPluginName() const noexcept override { return "FrnetGatherAdd"; }
  const char * getPluginVersion() const noexcept override { return "1"; }
  const char * getPluginNamespace() const noexcept override { return ""; }
  const PluginFieldCollection * getFieldNames() noexcept override { return &fc_; }
  IPluginV3 * createPlugin(
    const char *, const PluginFieldCollection * fc, TensorRTPhase) noexcept override
  {
    return new (std::nothrow) GatherAddPlugin(parseStrideField(fc));
  }

private:
  PluginField field_{};
  PluginFieldCollection fc_{};
};

// ============================================================================
// Plugins 4 & 5: Fused Tensor Core GEMM Kernels
//   - FrnetConcatGemmRelu: Y = ReLU(Concat(P0..P4) @ W^T + bias)  (zero concat buffer!)
//   - FrnetGemmReluAdd:    Y = ReLU(X @ W^T + bias) + residual
// ============================================================================

template <typename T>
struct FiveInputPtrs
{
  const T * p[5];
};

__device__ __forceinline__ int smemSwizzle32(int row, int col_half)
{
  const int seg = (col_half >> 3) ^ (row & 3);
  return row * 32 + (seg << 3) + (col_half & 7);
}

// Generic fallback kernel for FP32 or pre-Ampere GPUs (< sm_80)
template <typename T, int NUM_INPUTS, bool HAS_RESIDUAL>
__global__ void fusedGemmFallbackKernel(
  FiveInputPtrs<T> inputs,
  const T * __restrict__ weight,
  const T * __restrict__ bias,
  const T * __restrict__ residual,
  T * __restrict__ output,
  int64_t M, int32_t N_out, int32_t K_chunk)
{
  constexpr int TILE = 16;
  __shared__ float sA[TILE][TILE];
  __shared__ float sB[TILE][TILE];

  const int64_t row = static_cast<int64_t>(blockIdx.y) * TILE + threadIdx.y;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * TILE + threadIdx.x;
  const int32_t K_total = NUM_INPUTS * K_chunk;

  float acc = 0.0f;
  for (int32_t k0 = 0; k0 < K_total; k0 += TILE) {
    const int32_t k_a = k0 + threadIdx.x;
    if (row < M && k_a < K_total) {
      const int src_idx = (NUM_INPUTS == 1) ? 0 : (k_a / K_chunk);
      const int k_local = (NUM_INPUTS == 1) ? k_a : (k_a - src_idx * K_chunk);
      const T val = inputs.p[src_idx][row * K_chunk + k_local];
      sA[threadIdx.y][threadIdx.x] = static_cast<float>(val);
    } else {
      sA[threadIdx.y][threadIdx.x] = 0.0f;
    }

    const int32_t k_b = k0 + threadIdx.y;
    if (col < N_out && k_b < K_total) {
      const T val = weight[static_cast<int64_t>(col) * K_total + k_b];
      sB[threadIdx.y][threadIdx.x] = static_cast<float>(val);
    } else {
      sB[threadIdx.y][threadIdx.x] = 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < TILE; ++kk) {
      acc += sA[threadIdx.y][kk] * sB[kk][threadIdx.x];
    }
    __syncthreads();
  }

  if (row < M && col < N_out) {
    float val = fmaxf(acc + static_cast<float>(bias[col]), 0.0f);
    if constexpr (HAS_RESIDUAL) {
      val += static_cast<float>(residual[row * N_out + col]);
    }
    output[row * N_out + col] = static_cast<T>(val);
  }
}

// SM80+ Tensor Core h16816 (FP16 accumulate) + 3-stage cp.async + vectorized 128-bit epilogue
template <int NUM_INPUTS, int BM, int BN, int WARPS_M, int WARPS_N, int STAGES, bool HAS_RESIDUAL>
__global__ void fusedGemmH16Sm80Kernel(
  FiveInputPtrs<__half> inputs,
  const __half * __restrict__ weight,
  const __half * __restrict__ bias,
  const __half * __restrict__ residual,
  __half * __restrict__ output,
  int64_t M, int32_t N_out, int32_t K_chunk)
{
#if __CUDA_ARCH__ >= 800
  constexpr int BK = 32;
  constexpr int NUM_WARPS = WARPS_M * WARPS_N;
  constexpr int THREADS = NUM_WARPS * 32;
  constexpr int WM = BM / WARPS_M;
  constexpr int WN = BN / WARPS_N;
  constexpr int TM = WM / 16;
  constexpr int TN = WN / 8;

  const int64_t block_m = static_cast<int64_t>(blockIdx.y) * BM;
  const int32_t block_n = static_cast<int32_t>(blockIdx.x) * BN;
  if (block_m >= M || block_n >= N_out) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m = (warp_id / WARPS_N) * WM;
  const int warp_n = (warp_id % WARPS_N) * WN;

  constexpr int SMEM_MAIN = STAGES * (BM * BK + BN * BK);
  constexpr int EPI_STRIDE = BN + 8;
  constexpr int SMEM_EPI = BM * EPI_STRIDE;
  __shared__ alignas(16) __half smem_buf[SMEM_MAIN > SMEM_EPI ? SMEM_MAIN : SMEM_EPI];
  __half * smem_A_base = smem_buf;
  __half * smem_B_base = smem_buf + STAGES * BM * BK;

  uint32_t acc[TM][TN][2];
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j][0] = 0U;
      acc[i][j][1] = 0U;
    }
  }

  const int32_t K_total = NUM_INPUTS * K_chunk;
  const int32_t num_k_tiles = K_total / BK;

  constexpr int A_ITERS = (BM * BK / 8) / THREADS;
  constexpr int B_ITERS = (BN * BK / 8) / THREADS;

  auto load_stage = [&](int32_t tile_k, int32_t stage) {
    const int32_t k_global = tile_k * BK;
    const int32_t src_idx = (NUM_INPUTS == 1) ? 0 : (k_global / K_chunk);
    const int32_t k_local = (NUM_INPUTS == 1) ? k_global : (k_global - src_idx * K_chunk);
    const __half * A_ptr = inputs.p[src_idx];
    __half * sA = smem_A_base + stage * (BM * BK);
    __half * sB = smem_B_base + stage * (BN * BK);

    #pragma unroll
    for (int s = 0; s < A_ITERS; ++s) {
      const int vec_idx = tid + s * THREADS;
      const int r = vec_idx >> 2;
      const int c = (vec_idx & 3) << 3;
      const int64_t gm = block_m + r;
      const uint32_t dst = __cvta_generic_to_shared(&sA[smemSwizzle32(r, c)]);
      if (gm < M) {
        const void * src = A_ptr + gm * K_chunk + k_local + c;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
      } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst), "l"(A_ptr));
      }
    }

    #pragma unroll
    for (int s = 0; s < B_ITERS; ++s) {
      const int vec_idx = tid + s * THREADS;
      const int r = vec_idx >> 2;
      const int c = (vec_idx & 3) << 3;
      const int32_t gn = block_n + r;
      const uint32_t dst = __cvta_generic_to_shared(&sB[smemSwizzle32(r, c)]);
      if (gn < N_out) {
        const void * src = weight + static_cast<int64_t>(gn) * K_total + k_global + c;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
      } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst), "l"(weight));
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  #pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < num_k_tiles) load_stage(st, st);
  }

  for (int32_t tile_k = 0; tile_k < num_k_tiles; ++tile_k) {
    const int32_t stage = tile_k % STAGES;
    const int32_t next_tile = tile_k + (STAGES - 1);
    if (next_tile < num_k_tiles) {
      load_stage(next_tile, next_tile % STAGES);
      asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    __half * sA = smem_A_base + stage * (BM * BK);
    __half * sB = smem_B_base + stage * (BN * BK);

    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t a_frag[TM][4];
      uint32_t b_frag[TN][2];

      #pragma unroll
      for (int mi = 0; mi < TM; ++mi) {
        const int r = warp_m + mi * 16 + (lane_id & 15);
        const int c = kk + ((lane_id >> 4) << 3);
        const uint32_t addr = __cvta_generic_to_shared(&sA[smemSwizzle32(r, c)]);
        asm volatile(
          "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
          : "=r"(a_frag[mi][0]), "=r"(a_frag[mi][1]), "=r"(a_frag[mi][2]), "=r"(a_frag[mi][3])
          : "r"(addr));
      }

      #pragma unroll
      for (int ni = 0; ni < TN; ni += 2) {
        const int r = warp_n + ni * 8 + (lane_id & 7) + ((lane_id >> 4) << 3);
        const int c = kk + (((lane_id >> 3) & 1) << 3);
        const uint32_t addr = __cvta_generic_to_shared(&sB[smemSwizzle32(r, c)]);
        asm volatile(
          "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
          : "=r"(b_frag[ni][0]), "=r"(b_frag[ni][1]), "=r"(b_frag[ni + 1][0]), "=r"(b_frag[ni + 1][1])
          : "r"(addr));
      }

      #pragma unroll
      for (int mi = 0; mi < TM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
          asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
            "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
            : "+r"(acc[mi][ni][0]), "+r"(acc[mi][ni][1])
            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
              "r"(b_frag[ni][0]), "r"(b_frag[ni][1]));
        }
      }
    }
    __syncthreads();
  }

  const int g_id = lane_id >> 2;
  const int t_id = lane_id & 3;
  const __half2 zero2 = __float2half2_rn(0.0f);

  __half2 b_arr[TN];
  #pragma unroll
  for (int ni = 0; ni < TN; ++ni) {
    const int col = block_n + warp_n + ni * 8 + t_id * 2;
    b_arr[ni] = *reinterpret_cast<const __half2 *>(bias + col);
  }

  #pragma unroll
  for (int mi = 0; mi < TM; ++mi) {
    const int r0 = warp_m + mi * 16 + g_id;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < TN; ++ni) {
      const int c = warp_n + ni * 8 + t_id * 2;
      *reinterpret_cast<__half2 *>(&smem_buf[r0 * EPI_STRIDE + c]) =
        __hmax2(__hadd2(*reinterpret_cast<__half2 *>(&acc[mi][ni][0]), b_arr[ni]), zero2);
      *reinterpret_cast<__half2 *>(&smem_buf[r1 * EPI_STRIDE + c]) =
        __hmax2(__hadd2(*reinterpret_cast<__half2 *>(&acc[mi][ni][1]), b_arr[ni]), zero2);
    }
  }
  __syncthreads();

  constexpr int VECS_PER_ROW = BN / 8;
  constexpr int TOTAL_VECS = BM * VECS_PER_ROW;
  #pragma unroll
  for (int idx = tid; idx < TOTAL_VECS; idx += THREADS) {
    const int r = idx / VECS_PER_ROW;
    const int64_t gm = block_m + r;
    if (gm < M) {
      const int c = (idx % VECS_PER_ROW) * 8;
      uint4 v = *reinterpret_cast<const uint4 *>(&smem_buf[r * EPI_STRIDE + c]);
      if constexpr (HAS_RESIDUAL) {
        const uint4 res =
          *reinterpret_cast<const uint4 *>(residual + gm * N_out + block_n + c);
        __half2 * vp = reinterpret_cast<__half2 *>(&v);
        const __half2 * rp = reinterpret_cast<const __half2 *>(&res);
        vp[0] = __hadd2(vp[0], rp[0]);
        vp[1] = __hadd2(vp[1], rp[1]);
        vp[2] = __hadd2(vp[2], rp[2]);
        vp[3] = __hadd2(vp[3], rp[3]);
      }
      *reinterpret_cast<uint4 *>(output + gm * N_out + block_n + c) = v;
    }
  }
#else
  (void)inputs;
  (void)weight;
  (void)bias;
  (void)residual;
  (void)output;
  (void)M;
  (void)N_out;
  (void)K_chunk;
#endif
}

static bool currentDeviceSupportsSm80() noexcept
{
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    return false;
  }
  return major >= 8;
}

template <int NUM_INPUTS, bool HAS_RESIDUAL>
static int32_t dispatchFusedGemmHalf(
  FiveInputPtrs<__half> ptrs,
  const __half * weight, const __half * bias, const __half * residual, __half * output,
  int64_t M, int32_t N_out, int32_t K_chunk, cudaStream_t stream) noexcept
{
  static const bool sm80 = currentDeviceSupportsSm80();
  bool aligned = sm80 && (K_chunk % 32 == 0) && (N_out % 64 == 0) &&
    (reinterpret_cast<uintptr_t>(weight) % 16 == 0) &&
    (reinterpret_cast<uintptr_t>(output) % 16 == 0) &&
    (!HAS_RESIDUAL || reinterpret_cast<uintptr_t>(residual) % 16 == 0);
  for (int i = 0; i < NUM_INPUTS && aligned; ++i) {
    aligned = aligned && (reinterpret_cast<uintptr_t>(ptrs.p[i]) % 16 == 0);
  }

  if (aligned) {
    if (N_out % 128 == 0) {
      constexpr int BM = 128;
      constexpr int BN = 128;
      dim3 grid(static_cast<unsigned int>(N_out / BN), static_cast<unsigned int>((M + BM - 1) / BM));
      fusedGemmH16Sm80Kernel<NUM_INPUTS, BM, BN, 4, 2, 3, HAS_RESIDUAL><<<grid, 256, 0, stream>>>(
        ptrs, weight, bias, residual, output, M, N_out, K_chunk);
    } else {
      constexpr int BM = 128;
      constexpr int BN = 64;
      dim3 grid(static_cast<unsigned int>(N_out / BN), static_cast<unsigned int>((M + BM - 1) / BM));
      fusedGemmH16Sm80Kernel<NUM_INPUTS, BM, BN, 2, 2, 3, HAS_RESIDUAL><<<grid, 128, 0, stream>>>(
        ptrs, weight, bias, residual, output, M, N_out, K_chunk);
    }
  } else {
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned int>((N_out + 15) / 16), static_cast<unsigned int>((M + 15) / 16));
    fusedGemmFallbackKernel<__half, NUM_INPUTS, HAS_RESIDUAL><<<grid, block, 0, stream>>>(
      ptrs, weight, bias, residual, output, M, N_out, K_chunk);
  }
  return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

class ConcatGemmReluPlugin final
  : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
  IPluginCapability * getCapabilityInterface(PluginCapabilityType type) noexcept override
  {
    switch (type) {
      case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore *>(this);
      case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild *>(this);
      case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime *>(this);
    }
    return nullptr;
  }
  IPluginV3 * clone() noexcept override { return new (std::nothrow) ConcatGemmReluPlugin(); }
  const char * getPluginName() const noexcept override { return "FrnetConcatGemmRelu"; }
  const char * getPluginVersion() const noexcept override { return "1"; }
  const char * getPluginNamespace() const noexcept override { return ""; }
  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t getOutputDataTypes(
    DataType * output, int32_t nb_outputs, const DataType * input,
    int32_t nb_inputs) const noexcept override
  {
    if (nb_inputs != 7 || nb_outputs != 1) return -1;
    output[0] = input[0];
    return 0;
  }

  int32_t getOutputShapes(
    const DimsExprs * in, int32_t nb_inputs, const DimsExprs *, int32_t nb_shape_inputs,
    DimsExprs * out, int32_t nb_outputs, IExprBuilder &) noexcept override
  {
    if (nb_inputs != 7 || nb_outputs != 1 || nb_shape_inputs != 0 ||
        in[0].nbDims != 2 || in[5].nbDims != 2 || in[6].nbDims != 1) return -1;
    out[0].nbDims = 2;
    out[0].d[0] = in[0].d[0];
    out[0].d[1] = in[5].d[0];
    return 0;
  }

  bool supportsFormatCombination(
    int32_t pos, const DynamicPluginTensorDesc * tensors, int32_t nb_inputs,
    int32_t nb_outputs) noexcept override
  {
    if (nb_inputs != 7 || nb_outputs != 1 || pos < 0 || pos >= 8 ||
        tensors[pos].desc.format != TensorFormat::kLINEAR) return false;
    const auto type = tensors[pos].desc.type;
    if (pos == 0) return type == DataType::kFLOAT || type == DataType::kHALF;
    return type == tensors[0].desc.type;
  }

  int32_t configurePlugin(
    const DynamicPluginTensorDesc *, int32_t, const DynamicPluginTensorDesc *,
    int32_t) noexcept override { return 0; }

  int32_t onShapeChange(
    const PluginTensorDesc * in, int32_t nb_inputs, const PluginTensorDesc *,
    int32_t nb_outputs) noexcept override
  {
    if (nb_inputs != 7 || nb_outputs != 1) return -1;
    const auto M = in[0].dims.d[0];
    const auto K0 = in[0].dims.d[1];
    const auto N_out = in[5].dims.d[0];
    if (M <= 0 || K0 <= 0 || N_out <= 0 ||
        in[5].dims.d[1] != 5 * K0 || in[6].dims.d[0] != N_out) return -1;
    for (int i = 1; i < 5; ++i) {
      if (in[i].dims.d[0] != M || in[i].dims.d[1] != K0) return -1;
    }
    return 0;
  }

  int32_t enqueue(
    const PluginTensorDesc * in, const PluginTensorDesc *, const void * const * input,
    void * const * output, void *, cudaStream_t stream) noexcept override
  {
    const auto M = in[0].dims.d[0];
    const auto K0 = static_cast<int32_t>(in[0].dims.d[1]);
    const auto N_out = static_cast<int32_t>(in[5].dims.d[0]);
    if (in[0].type == DataType::kHALF) {
      FiveInputPtrs<__half> ptrs{{
        static_cast<const __half *>(input[0]), static_cast<const __half *>(input[1]),
        static_cast<const __half *>(input[2]), static_cast<const __half *>(input[3]),
        static_cast<const __half *>(input[4])}};
      return dispatchFusedGemmHalf<5, false>(
        ptrs, static_cast<const __half *>(input[5]), static_cast<const __half *>(input[6]),
        nullptr, static_cast<__half *>(output[0]), M, N_out, K0, stream);
    }
    FiveInputPtrs<float> ptrs{{
      static_cast<const float *>(input[0]), static_cast<const float *>(input[1]),
      static_cast<const float *>(input[2]), static_cast<const float *>(input[3]),
      static_cast<const float *>(input[4])}};
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned int>((N_out + 15) / 16), static_cast<unsigned int>((M + 15) / 16));
    fusedGemmFallbackKernel<float, 5, false><<<grid, block, 0, stream>>>(
      ptrs, static_cast<const float *>(input[5]), static_cast<const float *>(input[6]),
      nullptr, static_cast<float *>(output[0]), M, N_out, K0);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
  }

  IPluginV3 * attachToContext(IPluginResourceContext *) noexcept override { return clone(); }
  const PluginFieldCollection * getFieldsToSerialize() noexcept override { return &no_fields; }
};

class ConcatGemmReluCreator final : public IPluginCreatorV3One
{
public:
  const char * getPluginName() const noexcept override { return "FrnetConcatGemmRelu"; }
  const char * getPluginVersion() const noexcept override { return "1"; }
  const char * getPluginNamespace() const noexcept override { return ""; }
  const PluginFieldCollection * getFieldNames() noexcept override { return &no_fields; }
  IPluginV3 * createPlugin(
    const char *, const PluginFieldCollection *, TensorRTPhase) noexcept override
  {
    return new (std::nothrow) ConcatGemmReluPlugin();
  }
};

class GemmReluAddPlugin final
  : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
  IPluginCapability * getCapabilityInterface(PluginCapabilityType type) noexcept override
  {
    switch (type) {
      case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore *>(this);
      case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuild *>(this);
      case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime *>(this);
    }
    return nullptr;
  }
  IPluginV3 * clone() noexcept override { return new (std::nothrow) GemmReluAddPlugin(); }
  const char * getPluginName() const noexcept override { return "FrnetGemmReluAdd"; }
  const char * getPluginVersion() const noexcept override { return "1"; }
  const char * getPluginNamespace() const noexcept override { return ""; }
  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t getOutputDataTypes(
    DataType * output, int32_t nb_outputs, const DataType * input,
    int32_t nb_inputs) const noexcept override
  {
    if (nb_inputs != 4 || nb_outputs != 1) return -1;
    output[0] = input[0];
    return 0;
  }

  int32_t getOutputShapes(
    const DimsExprs * in, int32_t nb_inputs, const DimsExprs *, int32_t nb_shape_inputs,
    DimsExprs * out, int32_t nb_outputs, IExprBuilder &) noexcept override
  {
    if (nb_inputs != 4 || nb_outputs != 1 || nb_shape_inputs != 0 ||
        in[0].nbDims != 2 || in[1].nbDims != 2 || in[2].nbDims != 1 || in[3].nbDims != 2) return -1;
    out[0] = in[3];
    return 0;
  }

  bool supportsFormatCombination(
    int32_t pos, const DynamicPluginTensorDesc * tensors, int32_t nb_inputs,
    int32_t nb_outputs) noexcept override
  {
    if (nb_inputs != 4 || nb_outputs != 1 || pos < 0 || pos >= 5 ||
        tensors[pos].desc.format != TensorFormat::kLINEAR) return false;
    const auto type = tensors[pos].desc.type;
    if (pos == 0) return type == DataType::kFLOAT || type == DataType::kHALF;
    return type == tensors[0].desc.type;
  }

  int32_t configurePlugin(
    const DynamicPluginTensorDesc *, int32_t, const DynamicPluginTensorDesc *,
    int32_t) noexcept override { return 0; }

  int32_t onShapeChange(
    const PluginTensorDesc * in, int32_t nb_inputs, const PluginTensorDesc *,
    int32_t nb_outputs) noexcept override
  {
    if (nb_inputs != 4 || nb_outputs != 1) return -1;
    const auto M = in[0].dims.d[0];
    const auto K = in[0].dims.d[1];
    const auto N_out = in[1].dims.d[0];
    if (M <= 0 || K <= 0 || N_out <= 0 ||
        in[1].dims.d[1] != K || in[2].dims.d[0] != N_out ||
        in[3].dims.d[0] != M || in[3].dims.d[1] != N_out) return -1;
    return 0;
  }

  int32_t enqueue(
    const PluginTensorDesc * in, const PluginTensorDesc *, const void * const * input,
    void * const * output, void *, cudaStream_t stream) noexcept override
  {
    const auto M = in[0].dims.d[0];
    const auto K = static_cast<int32_t>(in[0].dims.d[1]);
    const auto N_out = static_cast<int32_t>(in[1].dims.d[0]);
    if (in[0].type == DataType::kHALF) {
      FiveInputPtrs<__half> ptrs{{static_cast<const __half *>(input[0]), nullptr, nullptr, nullptr, nullptr}};
      return dispatchFusedGemmHalf<1, true>(
        ptrs, static_cast<const __half *>(input[1]), static_cast<const __half *>(input[2]),
        static_cast<const __half *>(input[3]), static_cast<__half *>(output[0]), M, N_out, K, stream);
    }
    FiveInputPtrs<float> ptrs{{static_cast<const float *>(input[0]), nullptr, nullptr, nullptr, nullptr}};
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned int>((N_out + 15) / 16), static_cast<unsigned int>((M + 15) / 16));
    fusedGemmFallbackKernel<float, 1, true><<<grid, block, 0, stream>>>(
      ptrs, static_cast<const float *>(input[1]), static_cast<const float *>(input[2]),
      static_cast<const float *>(input[3]), static_cast<float *>(output[0]), M, N_out, K);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
  }

  IPluginV3 * attachToContext(IPluginResourceContext *) noexcept override { return clone(); }
  const PluginFieldCollection * getFieldsToSerialize() noexcept override { return &no_fields; }
};

class GemmReluAddCreator final : public IPluginCreatorV3One
{
public:
  const char * getPluginName() const noexcept override { return "FrnetGemmReluAdd"; }
  const char * getPluginVersion() const noexcept override { return "1"; }
  const char * getPluginNamespace() const noexcept override { return ""; }
  const PluginFieldCollection * getFieldNames() noexcept override { return &no_fields; }
  IPluginV3 * createPlugin(
    const char *, const PluginFieldCollection *, TensorRTPhase) noexcept override
  {
    return new (std::nothrow) GemmReluAddPlugin();
  }
};

REGISTER_TENSORRT_PLUGIN(FrustumMaxCreator);
REGISTER_TENSORRT_PLUGIN(GatherAddReluPoolCreator);
REGISTER_TENSORRT_PLUGIN(GatherAddCreator);
REGISTER_TENSORRT_PLUGIN(ConcatGemmReluCreator);
REGISTER_TENSORRT_PLUGIN(GemmReluAddCreator);
}  // namespace lidar_frnet_ros1
