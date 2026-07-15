#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnxruntime.quantization import quant_utils

try:
    from onnxruntime.quantization import matmul_nbits_quantizer as matmul_int4_quantizer
except Exception:
    try:
        from onnxruntime.quantization import matmul_4bits_quantizer as matmul_int4_quantizer
    except Exception as exc:  # pragma: no cover - depends on ORT build.
        print("ERROR: Cannot import ONNX Runtime MatMul INT4 quantizer.")
        print("Install a recent onnxruntime in the isolated ONNX tools environment.")
        print("Original error:", repr(exc))
        raise


FFN_KEYWORDS = (
    "mlp",
    "ffn",
    "feed_forward",
    "feedforward",
    "fc1",
    "fc2",
    "gelu",
    "wi",
    "wo",
    "intermediate",
    "output.dense",
)


def node_text(node: object) -> str:
    parts = [getattr(node, "name", ""), getattr(node, "op_type", "")]
    parts.extend(list(getattr(node, "input", [])))
    parts.extend(list(getattr(node, "output", [])))
    return " ".join(part for part in parts if part).lower()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Weight-only INT4 quantization for ONNX MatMul nodes.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("ffn-only", "all-matmul"), default="ffn-only")
    parser.add_argument("--format", choices=("qoperator", "qdq"), default="qdq")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--symmetric", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser()
    output_path = Path(args.output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading: {input_path}")
    model = onnx.load(input_path, load_external_data=True)

    matmul_nodes = [node for node in model.graph.node if node.op_type == "MatMul"]
    print(f"Found MatMul nodes: {len(matmul_nodes)}")

    nodes_to_include: list[str] | None = None
    if args.mode == "ffn-only":
        selected = [node.name for node in matmul_nodes if node.name and any(key in node_text(node) for key in FFN_KEYWORDS)]
        print(f"Selected FFN/MLP MatMul nodes: {len(selected)}")
        if not selected:
            raise SystemExit("No FFN/MLP MatMul nodes selected. Re-run with --mode all-matmul.")
        nodes_to_include = selected

    quant_format = (
        quant_utils.QuantFormat.QOperator
        if args.format == "qoperator"
        else quant_utils.QuantFormat.QDQ
    )
    config = matmul_int4_quantizer.DefaultWeightOnlyQuantConfig(
        block_size=args.block_size,
        is_symmetric=args.symmetric,
        accuracy_level=4,
        quant_format=quant_format,
        op_types_to_quantize=("MatMul",),
        quant_axes=(("MatMul", 0),),
    )
    quantizer_cls = getattr(matmul_int4_quantizer, "MatMulNBitsQuantizer", None)
    if quantizer_cls is None:
        quantizer_cls = matmul_int4_quantizer.MatMul4BitsQuantizer
    quantizer = quantizer_cls(
        model,
        nodes_to_exclude=None,
        nodes_to_include=nodes_to_include,
        algo_config=config,
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(output_path), use_external_data_format=True)
    print(f"Saved quantized model: {output_path}")


if __name__ == "__main__":
    main()
