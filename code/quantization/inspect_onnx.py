#!/usr/bin/env python3
from __future__ import annotations

import sys
from collections import Counter

import onnx


def tensor_shape(value_info: onnx.ValueInfoProto) -> list[int | str]:
    dims: list[int | str] = []
    for dim in value_info.type.tensor_type.shape.dim:
        dims.append(dim.dim_value if dim.dim_value else dim.dim_param)
    return dims


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python inspect_onnx.py model.onnx")

    path = sys.argv[1]
    model = onnx.load(path, load_external_data=True)

    print("Model:", path)
    print("IR version:", model.ir_version)
    print("Opset:", [(op.domain, op.version) for op in model.opset_import])

    print("\nInputs:")
    for item in model.graph.input:
        print(" ", item.name, tensor_shape(item), item.type.tensor_type.elem_type)

    print("\nOutputs:")
    for item in model.graph.output:
        print(" ", item.name, tensor_shape(item), item.type.tensor_type.elem_type)

    print("\nTop ops:")
    for op_type, count in Counter(node.op_type for node in model.graph.node).most_common(50):
        print(op_type, count)


if __name__ == "__main__":
    main()
