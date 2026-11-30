#!/usr/bin/env python3
"""Optimize the bundled 17-class FRNet ONNX for TensorRT with fused CUDA plugins.

Transformations (all mathematically equivalent to the original graph):
1. Replace ReduceMax(inverse_map) + 1 with Shape(voxel_coors)[0] to eliminate DeviceToShapeHostCopy.
2. Fold all BatchNormalization layers (including pre_norm) into their paired MatMul/Gemm weights.
3. Decompose the 5 grid-to-point fusion stages (point_stem, point_fusion_layers.0..3):
   Concat(Gather(G), P) @ W + b  ->  Conv1x1(G, W_G, b) + P @ W_P,
   followed by fused CUDA plugin FrnetGatherAddReluPool (zero Gather/Concat buffer,
   half-width point MatMul, fused ReLU, FP16 zero-init frustum atomic max pooling).
4. Move mlps.0 MatMul+BN+ReLU before Gather (15,360 grid pixels instead of N points)
   and fuse Gather + Add into CUDA plugin FrnetGatherAdd.
5. Fuse Concat_54([P0..P4]) + point_fuse_layer1 + BN + ReLU into Tensor Core CUDA plugin
   FrnetConcatGemmRelu (eliminating the [N, 640] concat materialization).
6. Fuse mlps.1..3 MatMul + BN + ReLU + residual Add into Tensor Core CUDA plugin FrnetGemmReluAdd.
7. Replace /voxel_encoder/ScatterElements_2 with warp-level CUDA plugin FrnetFrustumAtomicMax.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


DOMAIN = "lidar_frnet_ros1"

# (concat_name, matmul_name, bn_name, relu_name, scatter_name, grid_input_tensor, point_input_tensor, stride)
POINT_GRID_FUSION_STAGES = [
    (
        "/backbone/Concat_5",
        "/backbone/point_stem/point_stem.0/MatMul",
        "/backbone/point_stem/point_stem.1/BatchNormalization",
        "/backbone/point_stem/point_stem.2/Relu",
        "/backbone/ScatterElements",
        "/backbone/stem/stem.8/HardSwish_output_0",
        "/voxel_encoder/ffe_layers.3/Gemm_output_0",
        1,
    ),
    (
        "/backbone/Concat_13",
        "/backbone/point_fusion_layers.0/point_fusion_layers.0.0/MatMul",
        "/backbone/point_fusion_layers.0/point_fusion_layers.0.1/BatchNormalization",
        "/backbone/point_fusion_layers.0/point_fusion_layers.0.2/Relu",
        "/backbone/ScatterElements_1",
        "/backbone/layer1/layer1.2/relu_1/HardSwish_output_0",
        "/backbone/point_stem/point_stem.2/Relu_output_0",
        1,
    ),
    (
        "/backbone/Concat_21",
        "/backbone/point_fusion_layers.1/point_fusion_layers.1.0/MatMul",
        "/backbone/point_fusion_layers.1/point_fusion_layers.1.1/BatchNormalization",
        "/backbone/point_fusion_layers.1/point_fusion_layers.1.2/Relu",
        "/backbone/ScatterElements_2",
        "/backbone/layer2/layer2.3/relu_1/HardSwish_output_0",
        "/backbone/point_fusion_layers.0/point_fusion_layers.0.2/Relu_output_0",
        2,
    ),
    (
        "/backbone/Concat_29",
        "/backbone/point_fusion_layers.2/point_fusion_layers.2.0/MatMul",
        "/backbone/point_fusion_layers.2/point_fusion_layers.2.1/BatchNormalization",
        "/backbone/point_fusion_layers.2/point_fusion_layers.2.2/Relu",
        "/backbone/ScatterElements_3",
        "/backbone/layer3/layer3.5/relu_1/HardSwish_output_0",
        "/backbone/point_fusion_layers.1/point_fusion_layers.1.2/Relu_output_0",
        4,
    ),
    (
        "/backbone/Concat_37",
        "/backbone/point_fusion_layers.3/point_fusion_layers.3.0/MatMul",
        "/backbone/point_fusion_layers.3/point_fusion_layers.3.1/BatchNormalization",
        "/backbone/point_fusion_layers.3/point_fusion_layers.3.2/Relu",
        "/backbone/ScatterElements_4",
        "/backbone/layer4/layer4.2/relu_1/HardSwish_output_0",
        "/backbone/point_fusion_layers.2/point_fusion_layers.2.2/Relu_output_0",
        8,
    ),
]

# Standalone MatMul -> BN -> Relu stages folded to Gemm(transB=1) -> Relu
STANDALONE_MATMUL_BN = [
    (
        "/voxel_encoder/ffe_layers.1/ffe_layers.1.0/MatMul",
        "/voxel_encoder/ffe_layers.1/ffe_layers.1.1/BatchNormalization",
    ),
    (
        "/voxel_encoder/ffe_layers.2/ffe_layers.2.0/MatMul",
        "/voxel_encoder/ffe_layers.2/ffe_layers.2.1/BatchNormalization",
    ),
    (
        "/backbone/point_fuse_layer2/point_fuse_layer2.0/MatMul",
        "/backbone/point_fuse_layer2/point_fuse_layer2.1/BatchNormalization",
    ),
]

# MatMul -> BN -> Relu -> Add(skip) fused into FrnetGemmReluAdd
MLP_RESIDUAL_STAGES = [
    (
        "/mlps.1/mlps.1.0/MatMul",
        "/mlps.1/mlps.1.1/BatchNormalization",
        "/mlps.1/mlps.1.2/Relu",
        "/Add_3",
    ),
    (
        "/mlps.2/mlps.2.0/MatMul",
        "/mlps.2/mlps.2.1/BatchNormalization",
        "/mlps.2/mlps.2.2/Relu",
        "/Add_4",
    ),
    (
        "/mlps.3/mlps.3.0/MatMul",
        "/mlps.3/mlps.3.1/BatchNormalization",
        "/mlps.3/mlps.3.2/Relu",
        "/Add_5",
    ),
]


def attributes(node):
    return {item.name: helper.get_attribute_value(item) for item in node.attribute}


def bn_scale_bias(bn_node, constants):
    attrs = attributes(bn_node)
    eps = float(attrs.get("epsilon", 1e-5))
    gamma = numpy_helper.to_array(constants[bn_node.input[1]]).astype(np.float64)
    beta = numpy_helper.to_array(constants[bn_node.input[2]]).astype(np.float64)
    mean = numpy_helper.to_array(constants[bn_node.input[3]]).astype(np.float64)
    var = numpy_helper.to_array(constants[bn_node.input[4]]).astype(np.float64)
    scale = gamma / np.sqrt(var + eps)
    bias = beta - mean * scale
    return scale, bias


def fold_matmul_bn(matmul_node, bn_node, constants, pre_bn_node=None):
    w = numpy_helper.to_array(constants[matmul_node.input[1]]).astype(np.float64)
    s_out, b_out = bn_scale_bias(bn_node, constants)
    if pre_bn_node is not None:
        s_in, b_in = bn_scale_bias(pre_bn_node, constants)
        b_pre = b_in @ w
        w_fused = (s_in[:, None] * w) * s_out[None, :]
        b_fused = b_pre * s_out + b_out
    else:
        w_fused = w * s_out[None, :]
        b_fused = b_out
    return w_fused.astype(np.float32), b_fused.astype(np.float32)


def add_initializer(graph, name, array):
    tensor = numpy_helper.from_array(np.ascontiguousarray(array), name=name)
    graph.initializer.append(tensor)
    return name


def optimize(model):
    graph = model.graph
    if {item.name for item in graph.input} != {"points", "coors", "voxel_coors", "inverse_map"}:
        raise ValueError("Expected the bundled FRNet's four input tensors")
    if [item.name for item in graph.output] != ["seg_logit"]:
        raise ValueError("Expected the bundled FRNet's seg_logit output")

    nodes_by_name = {node.name: node for node in graph.node if node.name}
    producers = {tensor: node for node in graph.node for tensor in node.output if tensor}
    constants = {tensor.name: tensor for tensor in graph.initializer}
    constants.update({
        node.output[0]: attributes(node)["value"]
        for node in graph.node
        if node.op_type == "Constant" and "value" in attributes(node)
    })

    # 1. Verify ReduceMax(inverse_map) + 1 -> Shape(voxel_coors)[0]
    reduce = next(
        (node for node in graph.node
         if node.op_type == "ReduceMax" and list(node.input) == ["inverse_map"]
         and attributes(node).get("keepdims") == 0),
        None,
    )
    if reduce is None or reduce.name != "/voxel_encoder/ReduceMax":
        raise ValueError("Could not verify the bundled FRNet's frustum count")
    count_add = nodes_by_name.get("/voxel_encoder/Add")
    if count_add is None or count_add.op_type != "Add" or reduce.output[0] not in count_add.input:
        raise ValueError("Expected the maximum frustum ID plus one")
    addend = next(name for name in count_add.input if name != reduce.output[0])
    constant = numpy_helper.to_array(constants[addend])
    if constant.shape != () or constant.dtype.name != "int64" or constant.item() != 1:
        raise ValueError("Expected a scalar INT64 one")

    # Track node replacements: old_name -> list of replacement nodes (empty list = delete)
    replacements = {}
    stats = {"bn_folded": 0, "grid_point_fused": 0, "concat_gemm": 0, "gemm_relu_add": 0, "frustum_max": 0}

    dimensions = "frnet_voxel_coors_dimensions"
    axis = "frnet_voxel_row_axis"
    if {dimensions, axis} & producers.keys():
        raise ValueError("Graph already contains generated FRNet tensors")
    graph.initializer.append(helper.make_tensor(axis, onnx.TensorProto.INT64, [], [0]))
    replacements[count_add.name] = [
        helper.make_node("Shape", ["voxel_coors"], [dimensions]),
        helper.make_node("Gather", [dimensions, axis], list(count_add.output)),
    ]

    # 2. Fold pre_norm + ffe_layers.0 (MatMul + BN) -> Gemm(transB=1)
    pre_bn = nodes_by_name["/voxel_encoder/pre_norm/BatchNormalization"]
    ffe0_mm = nodes_by_name["/voxel_encoder/ffe_layers.0/ffe_layers.0.0/MatMul"]
    ffe0_bn = nodes_by_name["/voxel_encoder/ffe_layers.0/ffe_layers.0.1/BatchNormalization"]
    if ffe0_mm.input[0] != pre_bn.output[0] or ffe0_bn.input[0] != ffe0_mm.output[0]:
        raise ValueError("Unexpected pre_norm -> ffe_layers.0 structure")
    w0, b0 = fold_matmul_bn(ffe0_mm, ffe0_bn, constants, pre_bn_node=pre_bn)
    w0_name = add_initializer(graph, "frnet_ffe0_w_fused", w0.T)
    b0_name = add_initializer(graph, "frnet_ffe0_b_fused", b0)
    replacements[pre_bn.name] = []
    replacements[ffe0_mm.name] = []
    replacements[ffe0_bn.name] = [
        helper.make_node(
            "Gemm", [pre_bn.input[0], w0_name, b0_name], list(ffe0_bn.output),
            name=ffe0_mm.name + "_fused", alpha=1.0, beta=1.0, transB=1,
        )
    ]
    stats["bn_folded"] += 2

    # 3. Fold standalone MatMul -> BN into Gemm(transB=1)
    for idx, (mm_name, bn_name) in enumerate(STANDALONE_MATMUL_BN):
        mm = nodes_by_name[mm_name]
        bn = nodes_by_name[bn_name]
        if bn.input[0] != mm.output[0]:
            raise ValueError(f"Expected {bn_name} to consume {mm_name}")
        w_f, b_f = fold_matmul_bn(mm, bn, constants)
        wn = add_initializer(graph, f"frnet_gemm_{idx}_w_fused", w_f.T)
        bn_t = add_initializer(graph, f"frnet_gemm_{idx}_b_fused", b_f)
        replacements[mm.name] = []
        replacements[bn.name] = [
            helper.make_node(
                "Gemm", [mm.input[0], wn, bn_t], list(bn.output),
                name=mm.name + "_fused", alpha=1.0, beta=1.0, transB=1,
            )
        ]
        stats["bn_folded"] += 1

    # 4. Replace /voxel_encoder/ScatterElements_2 with FrnetFrustumAtomicMax
    ve_scatter = nodes_by_name["/voxel_encoder/ScatterElements_2"]
    if ve_scatter.op_type != "ScatterElements" or attributes(ve_scatter) != {"axis": 0, "reduction": b"max"}:
        raise ValueError("Unexpected /voxel_encoder/ScatterElements_2 operator")
    ve_init, ve_idx, ve_upd = ve_scatter.input
    ve_exp = producers[ve_idx]
    ve_unsq = producers[ve_exp.input[0]]
    if ve_exp.op_type != "Expand" or ve_unsq.op_type != "Unsqueeze" or ve_unsq.input[0] != "inverse_map":
        raise ValueError("Unexpected inverse_map expansion at /voxel_encoder/ScatterElements_2")
    replacements[ve_scatter.name] = [
        helper.make_node(
            "FrnetFrustumAtomicMax", [ve_init, "inverse_map", ve_upd], list(ve_scatter.output),
            name=ve_scatter.name, domain=DOMAIN,
        )
    ]
    stats["frustum_max"] += 1

    # 5. Decompose & fuse the 5 point-grid fusion stages
    for stage_i, (cat_name, mm_name, bn_name, relu_name, scat_name, grid_in, pt_in, stride) in enumerate(
        POINT_GRID_FUSION_STAGES
    ):
        cat = nodes_by_name[cat_name]
        mm = nodes_by_name[mm_name]
        bn = nodes_by_name[bn_name]
        relu = nodes_by_name[relu_name]
        scat = nodes_by_name[scat_name]
        if (cat.op_type != "Concat" or mm.input[0] != cat.output[0] or
                bn.input[0] != mm.output[0] or relu.input[0] != bn.output[0] or
                scat.op_type != "ScatterElements" or scat.input[2] != relu.output[0] or
                cat.input[1] != pt_in):
            raise ValueError(f"Unexpected point-grid fusion pattern at stage {stage_i} ({mm_name})")

        w_f, b_f = fold_matmul_bn(mm, bn, constants)
        if w_f.shape[0] <= 128 or w_f.shape[1] != 128:
            raise ValueError(f"Unexpected weight shape {w_f.shape} at {mm_name}")
        w_grid = w_f[:128, :]      # [128, 128]
        w_point = w_f[128:, :]     # [C_p, 128]

        # Grid branch: Conv1x1(G, W_G^T, b_f) -> Transpose([0,2,3,1]) to NHWC
        wg_conv = w_grid.T[:, :, None, None]  # [128, 128, 1, 1]
        wg_name = add_initializer(graph, f"frnet_pg{stage_i}_wg_conv", wg_conv)
        bg_name = add_initializer(graph, f"frnet_pg{stage_i}_bg", b_f)
        wp_name = add_initializer(graph, f"frnet_pg{stage_i}_wp", w_point)

        g_conv_out = f"frnet_pg{stage_i}_g_conv"
        g_nhwc_out = f"frnet_pg{stage_i}_g_nhwc"
        p_proj_out = f"frnet_pg{stage_i}_p_proj"

        replacements[cat.name] = []
        replacements[mm.name] = []
        replacements[bn.name] = []
        replacements[relu.name] = []
        replacements[scat.name] = [
            helper.make_node(
                "Conv", [grid_in, wg_name, bg_name], [g_conv_out],
                name=f"frnet_pg{stage_i}_grid_conv1x1", kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0],
            ),
            helper.make_node(
                "Transpose", [g_conv_out], [g_nhwc_out],
                name=f"frnet_pg{stage_i}_grid_nhwc", perm=[0, 2, 3, 1],
            ),
            helper.make_node(
                "MatMul", [pt_in, wp_name], [p_proj_out],
                name=f"frnet_pg{stage_i}_point_matmul",
            ),
            helper.make_node(
                "FrnetGatherAddReluPool",
                [p_proj_out, g_nhwc_out, "coors", "inverse_map", "voxel_coors"],
                [relu.output[0], scat.output[0]],
                name=f"frnet_pg{stage_i}_gather_add_relu_pool",
                domain=DOMAIN,
                stride=stride,
            ),
        ]
        stats["bn_folded"] += 1
        stats["grid_point_fused"] += 1

    # 6. Fuse Concat_54 + point_fuse_layer1 (MatMul + BN + Relu) -> FrnetConcatGemmRelu
    cat54 = nodes_by_name["/backbone/Concat_54"]
    pf1_mm = nodes_by_name["/backbone/point_fuse_layer1/point_fuse_layer1.0/MatMul"]
    pf1_bn = nodes_by_name["/backbone/point_fuse_layer1/point_fuse_layer1.1/BatchNormalization"]
    pf1_relu = nodes_by_name["/backbone/point_fuse_layer1/point_fuse_layer1.2/Relu"]
    if (cat54.op_type != "Concat" or len(cat54.input) != 5 or
            pf1_mm.input[0] != cat54.output[0] or pf1_bn.input[0] != pf1_mm.output[0] or
            pf1_relu.input[0] != pf1_bn.output[0]):
        raise ValueError("Unexpected Concat_54 -> point_fuse_layer1 pattern")
    w_pf1, b_pf1 = fold_matmul_bn(pf1_mm, pf1_bn, constants)
    w_pf1_name = add_initializer(graph, "frnet_pf1_w_fused", w_pf1.T)  # [256, 640]
    b_pf1_name = add_initializer(graph, "frnet_pf1_b_fused", b_pf1)    # [256]
    replacements[cat54.name] = []
    replacements[pf1_mm.name] = []
    replacements[pf1_bn.name] = []
    replacements[pf1_relu.name] = [
        helper.make_node(
            "FrnetConcatGemmRelu",
            [*cat54.input, w_pf1_name, b_pf1_name],
            list(pf1_relu.output),
            name="frnet_concat_gemm_relu_pf1",
            domain=DOMAIN,
        )
    ]
    stats["bn_folded"] += 1
    stats["concat_gemm"] += 1

    # 7. Move mlps.0 before Gather (15,360 pixels instead of N points) + FrnetGatherAdd with pf2
    m0_mm = nodes_by_name["/mlps.0/mlps.0.0/MatMul"]
    m0_bn = nodes_by_name["/mlps.0/mlps.0.1/BatchNormalization"]
    m0_relu = nodes_by_name["/mlps.0/mlps.0.2/Relu"]
    add2 = nodes_by_name["/Add_2"]
    pf2_relu = nodes_by_name["/backbone/point_fuse_layer2/point_fuse_layer2.2/Relu"]
    grid_fuse2 = "/backbone/fuse_layer2/activate/HardSwish_output_0"
    if (m0_bn.input[0] != m0_mm.output[0] or m0_relu.input[0] != m0_bn.output[0] or
            set(add2.input) != {m0_relu.output[0], pf2_relu.output[0]}):
        raise ValueError("Unexpected mlps.0 -> Add_2 pattern")
    w_m0, b_m0 = fold_matmul_bn(m0_mm, m0_bn, constants)
    wm0_name = add_initializer(graph, "frnet_mlps0_w_conv", w_m0.T[:, :, None, None])
    bm0_name = add_initializer(graph, "frnet_mlps0_b_conv", b_m0)
    m0_conv_out = "frnet_mlps0_grid_conv"
    m0_relu_out = "frnet_mlps0_grid_relu"
    m0_nhwc_out = "frnet_mlps0_grid_nhwc"
    replacements[m0_mm.name] = []
    replacements[m0_bn.name] = []
    replacements[m0_relu.name] = []
    replacements[add2.name] = [
        helper.make_node(
            "Conv", [grid_fuse2, wm0_name, bm0_name], [m0_conv_out],
            name="frnet_mlps0_grid_conv1x1", kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0],
        ),
        helper.make_node("Relu", [m0_conv_out], [m0_relu_out], name="frnet_mlps0_grid_relu"),
        helper.make_node("Transpose", [m0_relu_out], [m0_nhwc_out], name="frnet_mlps0_grid_nhwc", perm=[0, 2, 3, 1]),
        helper.make_node(
            "FrnetGatherAdd", [pf2_relu.output[0], m0_nhwc_out, "coors"], list(add2.output),
            name="frnet_mlps0_gather_add", domain=DOMAIN, stride=1,
        ),
    ]
    stats["bn_folded"] += 1

    # 8. Fuse mlps.1, mlps.2, mlps.3 (MatMul + BN + Relu + residual Add) -> FrnetGemmReluAdd
    for idx, (mm_name, bn_name, relu_name, add_name) in enumerate(MLP_RESIDUAL_STAGES, start=1):
        mm = nodes_by_name[mm_name]
        bn = nodes_by_name[bn_name]
        relu = nodes_by_name[relu_name]
        add = nodes_by_name[add_name]
        if bn.input[0] != mm.output[0] or relu.input[0] != bn.output[0] or relu.output[0] not in add.input:
            raise ValueError(f"Unexpected mlps.{idx} residual pattern")
        residual_in = next(x for x in add.input if x != relu.output[0])
        w_f, b_f = fold_matmul_bn(mm, bn, constants)
        wn = add_initializer(graph, f"frnet_mlps{idx}_w_fused", w_f.T)
        bn_t = add_initializer(graph, f"frnet_mlps{idx}_b_fused", b_f)
        replacements[mm.name] = []
        replacements[bn.name] = []
        replacements[relu.name] = []
        replacements[add.name] = [
            helper.make_node(
                "FrnetGemmReluAdd",
                [mm.input[0], wn, bn_t, residual_in],
                list(add.output),
                name=f"frnet_gemm_relu_add_mlps{idx}",
                domain=DOMAIN,
            )
        ]
        stats["bn_folded"] += 1
        stats["gemm_relu_add"] += 1

    # Rebuild node list with replacements
    nodes = []
    for node in graph.node:
        if node.name in replacements:
            nodes.extend(replacements[node.name])
        else:
            nodes.append(node)

    # Dead-code elimination (nodes and initializers)
    needed = {value.name for value in graph.output}
    live = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            live.append(node)
            needed.update(name for name in node.input if name)
    del graph.node[:]
    graph.node.extend(reversed(live))

    live_inits = [init for init in graph.initializer if init.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(live_inits)

    if not any(op.domain == DOMAIN for op in model.opset_import):
        model.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    onnx.checker.check_model(model)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use an output path separate from the original ONNX")
    model = onnx.load(args.input)
    stats = optimize(model)
    onnx.save(model, args.output)
    print(
        f"Optimized {args.output}: "
        f"{stats['bn_folded']} BN folded, "
        f"{stats['grid_point_fused']} point-grid stages fused, "
        f"{stats['concat_gemm']} concat-GEMM fused, "
        f"{stats['gemm_relu_add']} residual-GEMM fused, "
        f"{stats['frustum_max']} frustum-max replaced, "
        f"nodes={len(model.graph.node)}"
    )


if __name__ == "__main__":
    main()
