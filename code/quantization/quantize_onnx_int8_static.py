#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from PIL import Image


DEFAULT_IMAGE_DIR = (
    Path.home()
    / "Desktop/andrea_dishcovery_demo/food100k_orin/dataset/MM-Food-100K-images-filtered"
)
DEFAULT_IMAGES_LIST = (
    Path.home()
    / "Desktop/andrea_dishcovery_demo/food100k_orin/dataset/images_dishcovery_aligned_qwen3_counts.txt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a calibrated INT8 QDQ ONNX model for the SigLIP2 visual encoder. "
            "The output is intended for TensorRT explicit-quantization builds with FP16 fallback."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--images-list", type=Path, default=DEFAULT_IMAGES_LIST)
    parser.add_argument("--input-name", default=None)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--num-calibration-images", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--shuffle-seed", type=int, default=1234)
    parser.add_argument("--op-types", nargs="+", default=["Conv", "MatMul"])
    parser.add_argument("--activation-type", choices=("qint8", "quint8"), default="qint8")
    parser.add_argument("--weight-type", choices=("qint8", "quint8"), default="qint8")
    parser.add_argument("--calibration-method", choices=("minmax", "entropy", "percentile"), default="entropy")
    parser.add_argument("--calib-max-intermediate-outputs", type=int, default=64)
    parser.add_argument("--per-channel", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-symmetric", action="store_true")
    parser.add_argument(
        "--matmul-const-b-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Quantize only MatMul nodes with constant B weights.",
    )
    parser.add_argument(
        "--matmul-selection",
        choices=("all", "mlp", "mlp-fc2"),
        default="all",
        help=(
            "When MatMul is selected, optionally restrict quantization to SigLIP2 MLP MatMuls. "
            "mlp-fc2 is the conservative subset where the MatMul consumes GELU output."
        ),
    )
    return parser.parse_args()


def first_input_name(model_path: Path) -> str:
    model = onnx.load(model_path, load_external_data=True)
    if not model.graph.input:
        raise ValueError(f"No graph inputs found in {model_path}")
    return model.graph.input[0].name


def load_image_paths(image_dir: Path, images_list: Path, limit: int, shuffle_seed: int) -> list[Path]:
    image_dir = image_dir.expanduser()
    images_list = images_list.expanduser()
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Calibration image directory not found: {image_dir}")
    if not images_list.exists():
        raise FileNotFoundError(f"Calibration image list not found: {images_list}")

    paths: list[Path] = []
    with images_list.open("r", encoding="utf-8") as handle:
        for raw in handle:
            item = raw.strip()
            if not item or item.startswith("#"):
                continue
            item = item.split(",", 1)[0].split()[0]
            candidate = Path(item)
            if not candidate.is_absolute():
                candidate = image_dir / candidate
            if candidate.exists():
                paths.append(candidate)

    if not paths:
        raise ValueError(f"No calibration images from {images_list} exist under {image_dir}")
    rng = random.Random(shuffle_seed)
    rng.shuffle(paths)
    return paths[:limit]


def preprocess_image(path: Path, image_size: int) -> np.ndarray:
    resampling = getattr(Image, "Resampling", Image).BICUBIC
    with Image.open(path) as image:
        image = image.convert("RGB").resize((image_size, image_size), resampling)
        array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return np.transpose(array, (2, 0, 1)).astype(np.float32)


class SigLIPImageCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, image_paths: list[Path], image_size: int, batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("--batch-size must be positive")
        self.input_name = input_name
        self.image_paths = image_paths
        self.image_size = image_size
        self.batch_size = batch_size
        self.index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.index >= len(self.image_paths):
            return None
        batch_paths = self.image_paths[self.index : self.index + self.batch_size]
        self.index += self.batch_size
        batch = np.stack([preprocess_image(path, self.image_size) for path in batch_paths], axis=0)
        return {self.input_name: batch}

    def rewind(self) -> None:
        self.index = 0


def enum_value(mapping: dict[str, Any], value: str) -> Any:
    try:
        return mapping[value]
    except KeyError as exc:
        raise ValueError(f"Unsupported value {value!r}; expected one of {sorted(mapping)}") from exc


def matmul_const_b_nodes(model: onnx.ModelProto) -> set[str]:
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    return {
        node.name
        for node in model.graph.node
        if node.op_type == "MatMul"
        and node.name
        and len(node.input) >= 2
        and node.input[1] in initializer_names
    }


def selected_matmul_nodes(model_path: Path, selection: str) -> list[str] | None:
    if selection == "all":
        return None

    model = onnx.load(model_path, load_external_data=True)
    const_b = matmul_const_b_nodes(model)
    fc2_nodes = [
        node.name
        for node in model.graph.node
        if node.name in const_b
        and len(node.input) >= 1
        and node.input[0].startswith("gelu")
    ]
    if selection == "mlp-fc2":
        selected = fc2_nodes
    else:
        selected_set = set(fc2_nodes)
        graph_nodes = list(model.graph.node)
        for index, node in enumerate(graph_nodes):
            if node.name not in fc2_nodes:
                continue
            for previous in reversed(graph_nodes[:index]):
                if previous.name in const_b and previous.name not in selected_set:
                    selected_set.add(previous.name)
                    break
        selected = [node.name for node in graph_nodes if node.name in selected_set]

    if not selected:
        raise ValueError(f"No MatMul nodes selected for --matmul-selection {selection!r}")
    print(f"Selected MatMul nodes ({selection}): {len(selected)}", flush=True)
    return selected


def main() -> None:
    args = parse_args()
    args.input = args.input.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.image_dir = args.image_dir.expanduser().resolve()
    args.images_list = args.images_list.expanduser().resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if not args.input.exists():
        raise FileNotFoundError(f"Input ONNX not found: {args.input}")

    input_name = args.input_name or first_input_name(args.input)
    image_paths = load_image_paths(args.image_dir, args.images_list, args.num_calibration_images, args.shuffle_seed)
    print(f"Input ONNX: {args.input}", flush=True)
    print(f"Output ONNX: {args.output}", flush=True)
    print(f"Input name: {input_name}", flush=True)
    print(f"Calibration images: {len(image_paths)}", flush=True)
    print(f"Batch size: {args.batch_size}", flush=True)
    print(f"Op types: {', '.join(args.op_types)}", flush=True)

    reader = SigLIPImageCalibrationReader(input_name, image_paths, args.image_size, args.batch_size)
    quant_type = {
        "qint8": QuantType.QInt8,
        "quint8": QuantType.QUInt8,
    }
    calibration_method = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    symmetric = not args.no_symmetric
    extra_options: dict[str, Any] = {
        "ActivationSymmetric": symmetric,
        "WeightSymmetric": symmetric,
        "CalibTensorRangeSymmetric": symmetric,
        "DedicatedQDQPair": True,
        "MatMulConstBOnly": args.matmul_const_b_only,
        "CalibMaxIntermediateOutputs": args.calib_max_intermediate_outputs,
    }
    nodes_to_quantize = None
    if "MatMul" in args.op_types:
        nodes_to_quantize = selected_matmul_nodes(args.input, args.matmul_selection)

    quantize_static(
        model_input=args.input,
        model_output=args.output,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=args.op_types,
        nodes_to_quantize=nodes_to_quantize,
        per_channel=args.per_channel,
        reduce_range=False,
        activation_type=enum_value(quant_type, args.activation_type),
        weight_type=enum_value(quant_type, args.weight_type),
        use_external_data_format=True,
        calibrate_method=enum_value(calibration_method, args.calibration_method),
        calibration_providers=["CPUExecutionProvider"],
        extra_options=extra_options,
    )
    print(f"Saved calibrated INT8 QDQ model: {args.output}", flush=True)


if __name__ == "__main__":
    main()
