#!/usr/bin/env python3
"""Insert TensorRT explicit Q/DQ quantization nodes into an optimized FRNet ONNX model.

Default mode produces the sensitivity-protected 42-layer INT8 backbone model:
- Quantizes ResNet layer1..4, fusion_stem, stem.3/6, and pixel_fusion Convs
  (per-channel symmetric INT8 weights, per-tensor symmetric max-calibrated activations).
- Keeps sensitive entry, multi-scale fusion, attention, point-grid bridge Convs,
  and point-wise MatMul/Gemm/custom plugins in FP16 (-0.10 pp mIoU on nuScenes).

Pass --quantize-sensitive to include the 6 sensitive Convs (48 Conv layers total,
faster but higher PTQ mIoU drop; mainly useful as a QAT speed upper-bound reference).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SKIP_CONVS = {
    "frnet_pg2_grid_conv1x1",
    "frnet_pg3_grid_conv1x1",
    "frnet_pg4_grid_conv1x1",
}

SENSITIVE_CONVS = {
    "/backbone/stem/stem.0/Conv",
    "frnet_pg0_grid_conv1x1",
    "frnet_pg1_grid_conv1x1",
    "/backbone/fuse_layer1/conv/Conv",
    "/backbone/fuse_layer2/conv/Conv",
    "frnet_mlps0_grid_conv1x1",
}

QUANT_GEMMS = {
    "/voxel_encoder/ffe_layers.1/ffe_layers.1.0/MatMul_fused",
    "/voxel_encoder/ffe_layers.2/ffe_layers.2.0/MatMul_fused",
    "/voxel_encoder/ffe_layers.3/Gemm",
    "frnet_pg0_point_matmul",
    "frnet_pg1_point_matmul",
    "/backbone/point_fuse_layer2/point_fuse_layer2.0/MatMul_fused",
}


def make_fp8_zero(name: str):
    return helper.make_tensor(name, TensorProto.FLOAT8E4M3FN, [], b"\x00", raw=True)


def add_qdq_activation(graph, in_name: str, scale_val: float, dtype: str, prefix: str):
    s_name = f"{prefix}_act_scale"
    zp_name = f"{prefix}_act_zp"
    q_out = f"{prefix}_act_q"
    dq_out = f"{prefix}_act_dq"
    graph.initializer.append(
        helper.make_tensor(s_name, TensorProto.FLOAT, [], [float(max(scale_val, 1e-7))])
    )
    if dtype == "int8":
        graph.initializer.append(helper.make_tensor(zp_name, TensorProto.INT8, [], [0]))
    else:
        graph.initializer.append(make_fp8_zero(zp_name))
    nodes = [
        helper.make_node("QuantizeLinear", [in_name, s_name, zp_name], [q_out], name=f"{prefix}_act_Q"),
        helper.make_node("DequantizeLinear", [q_out, s_name, zp_name], [dq_out], name=f"{prefix}_act_DQ"),
    ]
    return dq_out, nodes


def add_qdq_weight(graph, w_name: str, w_arr: np.ndarray, axis: int, dtype: str, prefix: str):
    s_name = f"{prefix}_w_scale"
    zp_name = f"{prefix}_w_zp"
    q_out = f"{prefix}_w_q"
    dq_out = f"{prefix}_w_dq"
    if dtype == "int8":
        reduce_axes = tuple(i for i in range(w_arr.ndim) if i != axis)
        max_abs = np.max(np.abs(w_arr), axis=reduce_axes).astype(np.float32)
        scales = np.maximum(max_abs / 127.0, 1e-7).astype(np.float32)
        zps = np.zeros(scales.shape, dtype=np.int8)
        graph.initializer.append(numpy_helper.from_array(scales, name=s_name))
        graph.initializer.append(numpy_helper.from_array(zps, name=zp_name))
        nodes = [
            helper.make_node("QuantizeLinear", [w_name, s_name, zp_name], [q_out], name=f"{prefix}_w_Q", axis=axis),
            helper.make_node("DequantizeLinear", [q_out, s_name, zp_name], [dq_out], name=f"{prefix}_w_DQ", axis=axis),
        ]
    else:
        max_abs = float(np.max(np.abs(w_arr)))
        scale = max(max_abs / 448.0, 1e-7)
        graph.initializer.append(helper.make_tensor(s_name, TensorProto.FLOAT, [], [scale]))
        graph.initializer.append(make_fp8_zero(zp_name))
        nodes = [
            helper.make_node("QuantizeLinear", [w_name, s_name, zp_name], [q_out], name=f"{prefix}_w_Q"),
            helper.make_node("DequantizeLinear", [q_out, s_name, zp_name], [dq_out], name=f"{prefix}_w_DQ"),
        ]
    return dq_out, nodes


def quantize(
    model,
    scales_dict: dict,
    dtype: str = "int8",
    metric: str = "max",
    include_gemms: bool = False,
    skip_attention: bool = True,
    skip_sensitive: bool = True,
) -> int:
    graph = model.graph
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}

    min_opset = 19 if dtype == "fp8" else 13
    bumped_to_18plus = False
    for imp in model.opset_import:
        if imp.domain in ("", "ai.onnx") and imp.version < min_opset:
            if imp.version < 18 and min_opset >= 18:
                bumped_to_18plus = True
            imp.version = min_opset

    if bumped_to_18plus:
        for node in graph.node:
            if node.op_type == "ReduceL2" and len(node.input) == 1:
                axes_attr = next((a for a in node.attribute if a.name == "axes"), None)
                if axes_attr is not None:
                    axes_vals = list(helper.get_attribute_value(axes_attr))
                    axes_name = f"{node.name}_axes_op18"
                    graph.initializer.append(
                        helper.make_tensor(axes_name, TensorProto.INT64, [len(axes_vals)], axes_vals)
                    )
                    node.input.append(axes_name)
                    node.attribute.remove(axes_attr)

    max_q = 448.0 if dtype == "fp8" else 127.0
    new_nodes = []
    act_dq_cache = {}
    q_count = 0

    for idx, node in enumerate(graph.node):
        is_target = False
        w_axis = 0
        if node.op_type == "Conv" and node.name not in SKIP_CONVS:
            if (skip_attention and "attention_layers" in node.name) or (
                skip_sensitive and node.name in SENSITIVE_CONVS
            ):
                is_target = False
            else:
                is_target = True
                w_axis = 0
        elif include_gemms and node.op_type in ("MatMul", "Gemm") and node.name in QUANT_GEMMS:
            is_target = True
            if node.op_type == "Gemm":
                attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                w_axis = 0 if attrs.get("transB", 0) == 1 else 1
            else:
                w_axis = 1

        if not is_target:
            new_nodes.append(node)
            continue

        act_in = node.input[0]
        w_in = node.input[1]
        if act_in not in scales_dict or w_in not in inits:
            new_nodes.append(node)
            continue

        prefix = f"qdq_{dtype}_{idx}"
        if act_in not in act_dq_cache:
            thresh = float(scales_dict[act_in][metric])
            dq_act, act_nodes = add_qdq_activation(graph, act_in, thresh / max_q, dtype, prefix)
            new_nodes.extend(act_nodes)
            act_dq_cache[act_in] = dq_act
        dq_act = act_dq_cache[act_in]

        dq_w, w_nodes = add_qdq_weight(graph, w_in, inits[w_in], w_axis, dtype, prefix)
        new_nodes.extend(w_nodes)

        node.input[0] = dq_act
        node.input[1] = dq_w
        new_nodes.append(node)
        q_count += 1

    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    return q_count


def main():
    p = argparse.ArgumentParser(
        description="Insert explicit TensorRT Q/DQ nodes into frnet_fused.onnx."
    )
    p.add_argument("input", type=Path, help="Input frnet_fused.onnx")
    p.add_argument("scales", type=Path, help="Calibration scales JSON (max/p9999/p999/kl per tensor)")
    p.add_argument("output", type=Path, help="Output quantized ONNX path")
    p.add_argument("--dtype", choices=["int8", "fp8"], default="int8")
    p.add_argument("--metric", choices=["max", "p9999", "p999", "kl"], default="max")
    p.add_argument("--include-gemms", action="store_true", help="Also quantize point-wise MatMul/Gemm")
    p.add_argument("--quantize-attention", action="store_true", help="Also quantize attention Convs")
    p.add_argument(
        "--quantize-sensitive",
        action="store_true",
        help="Also quantize stem.0, fuse_layer1/2, and point-grid bridge Convs (48 layers, faster but lower PTQ mIoU)",
    )
    args = p.parse_args()

    model = onnx.load(args.input)
    scales = json.loads(args.scales.read_text())
    cnt = quantize(
        model,
        scales,
        dtype=args.dtype,
        metric=args.metric,
        include_gemms=args.include_gemms,
        skip_attention=not args.quantize_attention,
        skip_sensitive=not args.quantize_sensitive,
    )
    onnx.save(model, args.output)
    print(
        f"Quantized {cnt} layers (dtype={args.dtype}, metric={args.metric}, "
        f"skip_sensitive={not args.quantize_sensitive}, skip_attention={not args.quantize_attention}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
