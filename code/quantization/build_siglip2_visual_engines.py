#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import onnx


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIGLIP_ONNX = (
    Path.home()
    / "Desktop/andrea_dishcovery_demo/food100k_orin/models/onnx/ViT-gopt-16-SigLIP2-384-ONNX/visual.onnx"
)
DEFAULT_OUTPUT_DIR = Path.home() / "models_quant/siglip2_visual"
DEFAULT_TRTEXEC = Path("/usr/src/tensorrt/bin/trtexec")
DEFAULT_CALIB_IMAGE_DIR = (
    Path.home()
    / "Desktop/andrea_dishcovery_demo/food100k_orin/dataset/MM-Food-100K-images-filtered"
)
DEFAULT_CALIB_IMAGES_LIST = (
    Path.home()
    / "Desktop/andrea_dishcovery_demo/food100k_orin/dataset/images_dishcovery_aligned_qwen3_counts.txt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SigLIP2 visual TensorRT artifacts on Jetson Orin.")
    parser.add_argument("--siglip-onnx", type=Path, default=Path(os.environ.get("SIGLIP_ONNX", DEFAULT_SIGLIP_ONNX)))
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("SIGLIP_OUT", DEFAULT_OUTPUT_DIR)))
    parser.add_argument("--trtexec", type=Path, default=Path(os.environ.get("TRTEXEC", DEFAULT_TRTEXEC)))
    parser.add_argument("--image-shape", default="1x3x384x384")
    parser.add_argument("--workspace-mib", type=int, default=4096)
    parser.add_argument("--bench-duration-sec", type=int, default=20)
    parser.add_argument("--bench-warmup-ms", type=int, default=200)
    parser.add_argument("--skip-fp16", action="store_true")
    parser.add_argument("--skip-int4", action="store_true")
    parser.add_argument("--int4-mode", choices=("ffn-only", "all-matmul"), default="ffn-only")
    parser.add_argument("--int4-symmetric", action="store_true")
    parser.add_argument("--build-int8-direct", action="store_true", help="Try TensorRT PTQ INT8+FP16 directly from FP ONNX.")
    parser.add_argument("--build-int8-qdq", action="store_true", help="Create calibrated INT8 QDQ ONNX, then build TensorRT with FP16 fallback.")
    parser.add_argument("--int8-calibration-image-dir", type=Path, default=DEFAULT_CALIB_IMAGE_DIR)
    parser.add_argument("--int8-calibration-images-list", type=Path, default=DEFAULT_CALIB_IMAGES_LIST)
    parser.add_argument("--int8-calibration-images", type=int, default=8)
    parser.add_argument("--int8-calibration-batch-size", type=int, default=1)
    parser.add_argument("--int8-calibration-method", choices=("minmax", "entropy", "percentile"), default="minmax")
    parser.add_argument("--int8-calib-max-intermediate-outputs", type=int, default=64)
    parser.add_argument("--int8-op-types", nargs="+", default=["MatMul"])
    parser.add_argument("--int8-activation-type", choices=("qint8", "quint8"), default="qint8")
    parser.add_argument("--int8-weight-type", choices=("qint8", "quint8"), default="qint8")
    parser.add_argument("--int8-no-symmetric", action="store_true")
    parser.add_argument("--int8-no-per-channel", action="store_true")
    parser.add_argument(
        "--int8-matmul-selection",
        choices=("all", "mlp", "mlp-fc2"),
        default="all",
        help="Restrict INT8 QDQ MatMul quantization to a SigLIP2 MLP subset.",
    )
    return parser.parse_args()


def run_logged(cmd: list[str], log_path: Path, *, env: dict[str, str] | None = None, check: bool = False) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+", " ".join(cmd))
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        returncode = proc.wait()
    if check and returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd)
    return returncode


def first_input_name(model_path: Path) -> str:
    model = onnx.load(model_path, load_external_data=True)
    if not model.graph.input:
        raise ValueError(f"No graph inputs found in {model_path}")
    return model.graph.input[0].name


def build_fp16(args: argparse.Namespace, input_name: str, summary: dict[str, Any]) -> None:
    engine = args.output_dir / "visual_fp16.engine"
    build_cmd = [
        str(args.trtexec),
        f"--onnx={args.siglip_onnx}",
        f"--saveEngine={engine}",
        "--fp16",
        f"--shapes={input_name}:{args.image_shape}",
        f"--memPoolSize=workspace:{args.workspace_mib}",
        "--verbose",
    ]
    summary["siglip_fp16_build_returncode"] = run_logged(build_cmd, args.output_dir / "build_visual_fp16.log")
    summary["siglip_fp16_engine"] = str(engine) if engine.exists() else None

    if engine.exists():
        bench_cmd = [
            str(args.trtexec),
            f"--loadEngine={engine}",
            f"--shapes={input_name}:{args.image_shape}",
            f"--warmUp={args.bench_warmup_ms}",
            f"--duration={args.bench_duration_sec}",
        ]
        summary["siglip_fp16_bench_returncode"] = run_logged(bench_cmd, args.output_dir / "bench_visual_fp16.log")


def benchmark_engine(args: argparse.Namespace, input_name: str, engine: Path, log_name: str, summary: dict[str, Any], key: str) -> None:
    if not engine.exists():
        return
    bench_cmd = [
        str(args.trtexec),
        f"--loadEngine={engine}",
        f"--shapes={input_name}:{args.image_shape}",
        f"--warmUp={args.bench_warmup_ms}",
        f"--duration={args.bench_duration_sec}",
        f"--exportLayerInfo={args.output_dir / (engine.stem + '_layer_info.json')}",
    ]
    summary[key] = run_logged(bench_cmd, args.output_dir / log_name)


def build_int8_direct(args: argparse.Namespace, input_name: str, summary: dict[str, Any]) -> None:
    engine = args.output_dir / "visual_int8_fp16_direct.engine"
    calib_cache = args.output_dir / "visual_int8_direct_calibration.cache"
    cmd = [
        str(args.trtexec),
        f"--onnx={args.siglip_onnx}",
        f"--saveEngine={engine}",
        "--int8",
        "--fp16",
        f"--calib={calib_cache}",
        f"--shapes={input_name}:{args.image_shape}",
        f"--memPoolSize=workspace:{args.workspace_mib}",
    ]
    summary["siglip_int8_direct_build_returncode"] = run_logged(cmd, args.output_dir / "build_visual_int8_fp16_direct.log")
    summary["siglip_int8_direct_engine"] = str(engine) if engine.exists() else None
    summary["siglip_int8_direct_calibration_cache"] = str(calib_cache) if calib_cache.exists() else None
    benchmark_engine(
        args,
        input_name,
        engine,
        "bench_visual_int8_fp16_direct.log",
        summary,
        "siglip_int8_direct_bench_returncode",
    )


def build_int8_qdq(args: argparse.Namespace, input_name: str, summary: dict[str, Any]) -> None:
    quant_script = ROOT / "code/quantization/quantize_onnx_int8_static.py"
    op_tag = "_".join(op.lower() for op in args.int8_op_types)
    selection_tag = f"_{args.int8_matmul_selection}" if "MatMul" in args.int8_op_types else ""
    calib_tag = f"{args.int8_calibration_images}calib_{args.int8_calibration_method}"
    quant_options = []
    if args.int8_activation_type != "qint8":
        quant_options.append(f"act{args.int8_activation_type}")
    if args.int8_weight_type != "qint8":
        quant_options.append(f"w{args.int8_weight_type}")
    if args.int8_no_symmetric:
        quant_options.append("asym")
    if args.int8_no_per_channel:
        quant_options.append("pertensor")
    options_tag = f"_{'_'.join(quant_options)}" if quant_options else ""
    qdq_path = args.output_dir / f"visual_int8_{op_tag}{selection_tag}_qdq_{calib_tag}{options_tag}.onnx"
    quant_cmd = [
        sys.executable,
        str(quant_script),
        "--input",
        str(args.siglip_onnx),
        "--output",
        str(qdq_path),
        "--image-dir",
        str(args.int8_calibration_image_dir),
        "--images-list",
        str(args.int8_calibration_images_list),
        "--input-name",
        input_name,
        "--num-calibration-images",
        str(args.int8_calibration_images),
        "--batch-size",
        str(args.int8_calibration_batch_size),
        "--calibration-method",
        args.int8_calibration_method,
        "--calib-max-intermediate-outputs",
        str(args.int8_calib_max_intermediate_outputs),
        "--activation-type",
        args.int8_activation_type,
        "--weight-type",
        args.int8_weight_type,
        "--op-types",
        *args.int8_op_types,
    ]
    if "MatMul" in args.int8_op_types:
        quant_cmd.extend(["--matmul-selection", args.int8_matmul_selection])
    if args.int8_no_symmetric:
        quant_cmd.append("--no-symmetric")
    if args.int8_no_per_channel:
        quant_cmd.append("--no-per-channel")
    summary["siglip_int8_qdq_calibration_images"] = args.int8_calibration_images
    summary["siglip_int8_qdq_calibration_method"] = args.int8_calibration_method
    summary["siglip_int8_qdq_op_types"] = list(args.int8_op_types)
    summary["siglip_int8_qdq_matmul_selection"] = args.int8_matmul_selection
    summary["siglip_int8_qdq_activation_type"] = args.int8_activation_type
    summary["siglip_int8_qdq_weight_type"] = args.int8_weight_type
    summary["siglip_int8_qdq_symmetric"] = not args.int8_no_symmetric
    summary["siglip_int8_qdq_per_channel"] = not args.int8_no_per_channel
    summary["siglip_int8_qdq_returncode"] = run_logged(
        quant_cmd,
        args.output_dir / f"quant_visual_int8_{op_tag}{selection_tag}_qdq_{calib_tag}{options_tag}.log",
    )
    summary["siglip_int8_qdq_onnx"] = str(qdq_path) if qdq_path.exists() else None
    if not qdq_path.exists():
        return

    engine = args.output_dir / f"visual_int8_{op_tag}{selection_tag}_qdq_{calib_tag}{options_tag}.engine"
    cmd = [
        str(args.trtexec),
        f"--onnx={qdq_path}",
        f"--saveEngine={engine}",
        "--fp16",
        f"--shapes={input_name}:{args.image_shape}",
        f"--memPoolSize=workspace:{args.workspace_mib}",
    ]
    summary["siglip_int8_qdq_build_returncode"] = run_logged(
        cmd,
        args.output_dir / f"build_visual_int8_{op_tag}{selection_tag}_qdq_{calib_tag}{options_tag}.log",
    )
    summary["siglip_int8_qdq_engine"] = str(engine) if engine.exists() else None
    benchmark_engine(
        args,
        input_name,
        engine,
        f"bench_visual_int8_{op_tag}{selection_tag}_qdq_{calib_tag}{options_tag}.log",
        summary,
        "siglip_int8_qdq_bench_returncode",
    )


def quantize_int4(args: argparse.Namespace, summary: dict[str, Any]) -> Path | None:
    quant_script = ROOT / "code/quantization/quantize_onnx_int4_weight_only.py"
    mode = args.int4_mode
    scale_mode = "sym" if args.int4_symmetric else "asym"
    qdq_path = args.output_dir / f"visual_int4_{'ffn' if mode == 'ffn-only' else 'allmatmul'}_{scale_mode}_qdq.onnx"
    cmd = [
        sys.executable,
        str(quant_script),
        "--input",
        str(args.siglip_onnx),
        "--output",
        str(qdq_path),
        "--mode",
        mode,
        "--format",
        "qdq",
        "--block-size",
        "128",
    ]
    if args.int4_symmetric:
        cmd.append("--symmetric")
    returncode = run_logged(cmd, args.output_dir / f"quant_visual_int4_{mode}_qdq.log")
    if returncode != 0 and mode == "ffn-only":
        old_qdq_path = qdq_path
        mode = "all-matmul"
        qdq_path = args.output_dir / f"visual_int4_allmatmul_{scale_mode}_qdq.onnx"
        cmd[cmd.index("ffn-only")] = mode
        cmd[cmd.index(str(old_qdq_path))] = str(qdq_path)
        returncode = run_logged(cmd, args.output_dir / f"quant_visual_int4_{mode}_qdq.log")

    summary["siglip_int4_qdq_returncode"] = returncode
    summary["siglip_int4_qdq_scale_mode"] = scale_mode
    summary["siglip_int4_qdq_onnx"] = str(qdq_path) if qdq_path.exists() else None
    return qdq_path if qdq_path.exists() else None


def build_int4_engine(args: argparse.Namespace, input_name: str, qdq_path: Path, summary: dict[str, Any]) -> None:
    scale_mode = "sym" if args.int4_symmetric else "asym"
    engine = args.output_dir / f"visual_int4_{scale_mode}_qdq.engine"
    cmd = [
        str(args.trtexec),
        f"--onnx={qdq_path}",
        f"--saveEngine={engine}",
        "--fp16",
        f"--shapes={input_name}:{args.image_shape}",
        f"--memPoolSize=workspace:{args.workspace_mib}",
        "--verbose",
    ]
    summary["siglip_int4_qdq_build_returncode"] = run_logged(cmd, args.output_dir / "build_visual_int4_qdq.log")
    summary["siglip_int4_qdq_engine"] = str(engine) if engine.exists() else None
    if engine.exists():
        bench_cmd = [
            str(args.trtexec),
            f"--loadEngine={engine}",
            f"--shapes={input_name}:{args.image_shape}",
            f"--warmUp={args.bench_warmup_ms}",
            f"--duration={args.bench_duration_sec}",
        ]
        summary["siglip_int4_qdq_bench_returncode"] = run_logged(bench_cmd, args.output_dir / "bench_visual_int4_qdq.log")


def main() -> None:
    args = parse_args()
    args.siglip_onnx = args.siglip_onnx.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.siglip_onnx.exists():
        raise FileNotFoundError(f"SigLIP2 visual ONNX not found: {args.siglip_onnx}")
    if not args.trtexec.exists():
        raise FileNotFoundError(f"trtexec not found: {args.trtexec}")

    summary: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "siglip_onnx": str(args.siglip_onnx),
        "output_dir": str(args.output_dir),
        "trtexec": str(args.trtexec),
        "image_shape": args.image_shape,
    }
    input_name = first_input_name(args.siglip_onnx)
    summary["siglip_input_name"] = input_name

    inspect_script = ROOT / "code/quantization/inspect_onnx.py"
    list_script = ROOT / "code/quantization/list_matmul_nodes.py"
    run_logged([sys.executable, str(inspect_script), str(args.siglip_onnx)], args.output_dir / "inspect_fp_onnx.log")
    run_logged([sys.executable, str(list_script), str(args.siglip_onnx)], args.output_dir / "matmul_nodes.txt")

    if not args.skip_fp16:
        build_fp16(args, input_name, summary)
    else:
        engine = args.output_dir / "visual_fp16.engine"
        summary["siglip_fp16_build_returncode"] = "skipped"
        summary["siglip_fp16_engine"] = str(engine) if engine.exists() else None
        bench_log = args.output_dir / "bench_visual_fp16.log"
        summary["siglip_fp16_bench_log"] = str(bench_log) if bench_log.exists() else None

    if not args.skip_int4:
        qdq_path = quantize_int4(args, summary)
        if qdq_path is not None:
            run_logged([sys.executable, str(inspect_script), str(qdq_path)], args.output_dir / "inspect_int4_qdq_onnx.log")
            build_int4_engine(args, input_name, qdq_path, summary)

    if args.build_int8_direct:
        build_int8_direct(args, input_name, summary)

    if args.build_int8_qdq:
        build_int8_qdq(args, input_name, summary)

    summary_path = args.output_dir / "build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
