#!/usr/bin/env python3
from __future__ import annotations

import sys

import onnx


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python list_matmul_nodes.py model.onnx")

    model = onnx.load(sys.argv[1], load_external_data=True)
    for idx, node in enumerate(model.graph.node):
        if node.op_type != "MatMul":
            continue
        print("=" * 100)
        print("Index:", idx)
        print("Name:", node.name)
        print("Inputs:", list(node.input))
        print("Outputs:", list(node.output))


if __name__ == "__main__":
    main()
