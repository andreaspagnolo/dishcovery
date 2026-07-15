#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "code/orin_task2_pipeline.py"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/task2_candidate_sweep"
DEFAULT_REPORT_MD = ROOT / "reports/task2_candidate_sweep_report.md"
DEFAULT_REPORT_JSON = ROOT / "reports/task2_candidate_sweep_report.json"
DEFAULT_IMAGE_DIR = ROOT.parent / "food100k_orin/dataset/food500_subset/images"
DEFAULT_IMAGES_LIST = ROOT / "dataset/food500_subset/images.txt"
DEFAULT_EVALUATION_JSON = ROOT / "labels/evaluation_data.json"
DEFAULT_FULL_IMAGE_COUNT = 2820
DEFAULT_RERANKER_SIZE = "2B"
DEFAULT_TORCH_DTYPE = "float16"


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Run Task 2 with fixed caption candidate lists plus the bounded "
            "dynamic candidate-list policy, then write a compact report."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument(
        "--runs",
        default="fixed_top5",
        help=(
            "Comma-separated runs to execute. Use fixed_top3,fixed_top5,fixed_top7,"
            "fixed_top10,dynamic, or all. Default: fixed_top5."
        ),
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=None,
        help="Evaluate N samples. If omitted, the script runs --eval-all.",
    )
    parser.add_argument("--eval-first", action="store_true", help="Use the first N rows with --eval-samples.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--images-list", type=Path, default=DEFAULT_IMAGES_LIST)
    parser.add_argument("--evaluation-json", type=Path, default=DEFAULT_EVALUATION_JSON)
    parser.add_argument("--caption-bank-json", type=Path, default=None)
    parser.add_argument(
        "--no-proportional-caption-bank",
        dest="proportional_caption_bank",
        action="store_false",
        help="Use the pipeline caption-bank default instead of generating a proportional subset bank.",
    )
    parser.set_defaults(proportional_caption_bank=True)
    parser.add_argument(
        "--full-image-count",
        type=int,
        default=DEFAULT_FULL_IMAGE_COUNT,
        help="Reference full-run image count used for proportional caption-bank sizing.",
    )
    parser.add_argument("--caption-cache", type=Path, default=None)
    parser.add_argument("--image-cache", type=Path, default=None)
    parser.add_argument(
        "--reranker-size",
        default=DEFAULT_RERANKER_SIZE,
        help="Qwen VL reranker size. Defaults to 2B for this sweep.",
    )
    parser.add_argument(
        "--reranker-model",
        default=None,
        help="Explicit reranker repo ID or local path. Overrides --reranker-size.",
    )
    parser.add_argument(
        "--torch-dtype",
        choices=("float16", "bfloat16", "float32"),
        default=DEFAULT_TORCH_DTYPE,
        help="Reranker dtype. Defaults to float16.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to launch code/orin_task2_pipeline.py.",
    )
    parser.add_argument(
        "--mock-reranker",
        action="store_true",
        help="Smoke-test mode: do not load Qwen; reuse SigLIP scores as rerank scores.",
    )
    parser.add_argument(
        "--final-score-mode",
        choices=("rerank", "siglip", "blend_z", "siglip_guarded"),
        default="siglip_guarded",
        help="Task 2 final scoring mode. Defaults to siglip_guarded for this sweep.",
    )
    parser.add_argument(
        "--siglip-keep-gap",
        type=float,
        default=3.0,
        help="SigLIP guarded gap. Qwen reranking is skipped when top1-top2 is at least this value.",
    )
    return parser.parse_known_args()


def add_optional_path_arg(cmd: list[str], flag: str, value: Path | None) -> None:
    if value is not None:
        cmd.extend([flag, str(value)])


def preflight_inputs(args: argparse.Namespace) -> None:
    if args.image_dir is None:
        return
    if not args.image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {args.image_dir}")
    if args.images_list is None:
        return
    if not args.images_list.exists():
        raise FileNotFoundError(f"Image list does not exist: {args.images_list}")
    names = [line.strip() for line in args.images_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [name for name in names if not (args.image_dir / name).exists()]
    if missing:
        examples = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} image-list entries are missing under {args.image_dir}. "
            f"Examples: {examples}"
        )


def run_pipeline(args: argparse.Namespace, passthrough: list[str], run_name: str, mode_args: list[str]) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_dir / f"{run_name}.json"
    predictions_csv = args.output_dir / f"{run_name}_predictions.csv"

    cmd = [
        args.python,
        str(PIPELINE),
        "--measure",
        "--output-json",
        str(output_json),
        "--predictions-csv",
        str(predictions_csv),
        "--seed",
        str(args.seed),
        "--final-score-mode",
        args.final_score_mode,
        "--siglip-keep-gap",
        str(args.siglip_keep_gap),
        "--reranker-size",
        args.reranker_size,
        "--torch-dtype",
        args.torch_dtype,
        *mode_args,
        *passthrough,
    ]

    if args.eval_samples is None:
        cmd.append("--eval-all")
    else:
        cmd.extend(["--eval-samples", str(args.eval_samples)])
        if args.eval_first:
            cmd.append("--eval-first")

    add_optional_path_arg(cmd, "--image-dir", args.image_dir)
    add_optional_path_arg(cmd, "--images-list", args.images_list)
    add_optional_path_arg(cmd, "--evaluation-json", args.evaluation_json)
    add_optional_path_arg(cmd, "--caption-bank-json", args.caption_bank_json)
    add_optional_path_arg(cmd, "--caption-cache", args.caption_cache)
    add_optional_path_arg(cmd, "--image-cache", args.image_cache)
    if args.reranker_model is not None:
        cmd.extend(["--reranker-model", args.reranker_model])
    if args.mock_reranker:
        cmd.append("--mock-reranker")

    print(f"\nRunning {run_name}")
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    return output_json


def load_food500_rows(path: Path) -> list[dict[str, str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError(f"{path} must contain a list")
    rows: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "cat": str(item.get("cat", "")).strip(),
                "filename": str(item.get("filename", "")).strip(),
                "caption": str(item.get("caption", "")).strip(),
            }
        )
    if not rows:
        raise ValueError(f"No usable rows found in {path}")
    return rows


def selected_image_names(args: argparse.Namespace) -> list[str]:
    if args.images_list is None:
        suffixes = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        names = sorted(
            path.relative_to(args.image_dir).as_posix()
            for path in args.image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in suffixes
        )
    else:
        names = [line.strip() for line in args.images_list.read_text(encoding="utf-8").splitlines() if line.strip()]

    if args.eval_samples is None or args.eval_samples >= len(names):
        return names
    if args.eval_first:
        return names[: args.eval_samples]
    return sorted(random.Random(args.seed).sample(names, args.eval_samples))


def build_proportional_caption_bank(args: argparse.Namespace) -> Path | None:
    if args.caption_bank_json is not None or not args.proportional_caption_bank:
        return args.caption_bank_json
    if args.full_image_count <= 0:
        raise ValueError("--full-image-count must be positive")

    rows = load_food500_rows(args.evaluation_json)
    row_index_by_filename = {row["filename"]: idx for idx, row in enumerate(rows)}
    rows_by_filename = {row["filename"]: row for row in rows}
    selected_names = selected_image_names(args)
    missing_gt = [name for name in selected_names if name not in rows_by_filename]
    if missing_gt:
        examples = ", ".join(missing_gt[:5])
        raise FileNotFoundError(f"{len(missing_gt)} selected images are missing from {args.evaluation_json}: {examples}")

    selected_rows = [rows_by_filename[name] for name in selected_names]
    full_caption_count = len(rows)
    target_count = round(len(selected_rows) * full_caption_count / args.full_image_count)
    target_count = min(full_caption_count, max(len(selected_rows), target_count))

    selected_set = {row["filename"] for row in selected_rows}
    remaining = [row for row in rows if row["filename"] not in selected_set]
    extra_count = target_count - len(selected_rows)
    extras = random.Random(args.seed).sample(remaining, extra_count) if extra_count > 0 else []
    extras = sorted(extras, key=lambda row: row_index_by_filename[row["filename"]])
    caption_bank = selected_rows + extras

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"proportional_caption_bank_{len(selected_rows)}images_{len(caption_bank)}captions.json"
    out_path.write_text(json.dumps(caption_bank, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        "Proportional caption bank: "
        f"{len(caption_bank)} captions for {len(selected_rows)} images "
        f"(reference ratio {full_caption_count}/{args.full_image_count})."
    )
    return out_path


def single_label_scores(correct: int | None, rows: int) -> dict[str, float | None]:
    if correct is None or rows <= 0:
        return {"precision": None, "recall": None, "f1": None}
    value = float(correct) / float(rows)
    return {"precision": value, "recall": value, "f1": value}


def fmt_float(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def fmt_seconds(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}s"


def fmt_prf(precision: Any, recall: Any, f1: Any) -> str:
    if precision is None or recall is None or f1 is None:
        return "n/a"
    return f"{float(precision):.6f}/{float(recall):.6f}/{float(f1):.6f}"


def summarize_run(name: str, path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    settings = data.get("settings", {})
    benchmark = data.get("benchmark", {})
    traces = data.get("traces", [])

    rows = int(metrics.get("rows") or len(traces))
    metric_available = metrics.get("metric_available", True) is not False
    caption_correct = metrics.get("caption_correct") if metric_available else None
    class_correct = metrics.get("class_correct") if metric_available else None
    caption_scores = single_label_scores(caption_correct, rows)
    class_scores = single_label_scores(class_correct, rows)
    candidate_counts = [len(trace.get("ranked_candidates", [])) for trace in traces]

    return {
        "name": name,
        "path": str(path),
        "rows": rows,
        "candidate_list_mode": settings.get("candidate_list_mode", "fixed_topk"),
        "caption_bank_count": data.get("caption_bank_count"),
        "siglip_top_k": settings.get("siglip_top_k"),
        "rerank_top_k": settings.get("rerank_top_k"),
        "avg_candidates": (sum(candidate_counts) / len(candidate_counts)) if candidate_counts else None,
        "min_candidates": min(candidate_counts) if candidate_counts else None,
        "max_candidates": max(candidate_counts) if candidate_counts else None,
        "caption_accuracy": metrics.get("caption_accuracy") if metric_available else None,
        "caption_precision": caption_scores["precision"],
        "caption_recall": caption_scores["recall"],
        "caption_f1": caption_scores["f1"],
        "class_accuracy": metrics.get("class_accuracy") if metric_available else None,
        "class_precision": class_scores["precision"],
        "class_recall": class_scores["recall"],
        "class_f1": class_scores["f1"],
        "siglip_top1_caption_accuracy": metrics.get("siglip_top1_caption_accuracy") if metric_available else None,
        "truth_caption_in_candidates_rate": (
            metrics.get("truth_caption_in_rerank_candidates_rate") if metric_available else None
        ),
        "rerank_pair_count": metrics.get("rerank_pair_count"),
        "rerank_skipped_by_siglip_guard": metrics.get("rerank_skipped_by_siglip_guard"),
        "final_score_mode": settings.get("final_score_mode"),
        "siglip_keep_gap": settings.get("siglip_keep_gap"),
        "avg_time_per_instance_sec": benchmark.get("avg_latency_per_query_sec"),
        "median_time_per_instance_sec": benchmark.get("median_latency_per_query_sec"),
        "p95_time_per_instance_sec": benchmark.get("p95_latency_per_query_sec"),
    }


def write_reports(summaries: list[dict[str, Any]], args: argparse.Namespace, passthrough: list[str]) -> None:
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# Task 2 Candidate List Sweep",
        "",
        f"Final score mode: `{args.final_score_mode}` with `--siglip-keep-gap {args.siglip_keep_gap}`.",
        f"Reranker: size `{args.reranker_size}`, dtype `{args.torch_dtype}`.",
        f"Caption bank: `{args.caption_bank_json}`.",
    ]
    if passthrough:
        lines.append(f"Extra Task 2 args: `{' '.join(passthrough)}`.")
    lines.extend(
        [
            "",
            "| Run | Rows | Caption bank | Candidates avg/min/max | Caption P/R/F1 | Caption accuracy | Class P/R/F1 | Class accuracy | Truth in candidates | Qwen pairs | Guard skips | Avg time/instance | P95 time |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in summaries:
        candidate_text = "n/a"
        if item["avg_candidates"] is not None:
            candidate_text = (
                f"{float(item['avg_candidates']):.1f}/"
                f"{int(item['min_candidates'])}/"
                f"{int(item['max_candidates'])}"
            )
        lines.append(
            "| {name} | {rows} | {caption_bank} | {candidates} | {caption_prf} | {caption_acc} | "
            "{class_prf} | {class_acc} | {truth_in_candidates} | {qwen_pairs} | "
            "{guard_skips} | {avg_time} | {p95_time} |".format(
                name=item["name"],
                rows=item["rows"],
                caption_bank=item["caption_bank_count"],
                candidates=candidate_text,
                caption_prf=fmt_prf(item["caption_precision"], item["caption_recall"], item["caption_f1"]),
                caption_acc=fmt_float(item["caption_accuracy"]),
                class_prf=fmt_prf(item["class_precision"], item["class_recall"], item["class_f1"]),
                class_acc=fmt_float(item["class_accuracy"]),
                truth_in_candidates=fmt_float(item["truth_caption_in_candidates_rate"]),
                qwen_pairs=item["rerank_pair_count"],
                guard_skips=item["rerank_skipped_by_siglip_guard"],
                avg_time=fmt_seconds(item["avg_time_per_instance_sec"]),
                p95_time=fmt_seconds(item["p95_time_per_instance_sec"]),
            )
        )

    lines.extend(
        [
            "",
            "Caption and class F1 are micro-F1 scores for this single-label top-1 task, so they match the corresponding top-1 accuracy.",
            f"Detailed JSON report: `{args.report_json}`",
        ]
    )
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args, passthrough = parse_args()
    preflight_inputs(args)
    args.caption_bank_json = build_proportional_caption_bank(args)
    available_runs = [
        ("fixed_top3", ["--candidate-list-mode", "fixed_topk", "--siglip-top-k", "3", "--rerank-top-k", "3"]),
        ("fixed_top5", ["--candidate-list-mode", "fixed_topk", "--siglip-top-k", "5", "--rerank-top-k", "5"]),
        ("fixed_top7", ["--candidate-list-mode", "fixed_topk", "--siglip-top-k", "7", "--rerank-top-k", "7"]),
        ("fixed_top10", ["--candidate-list-mode", "fixed_topk", "--siglip-top-k", "10", "--rerank-top-k", "10"]),
        (
            "dynamic",
            [
                "--candidate-list-mode",
                "dynamic_relative_delta",
                "--dynamic-candidate-min-k",
                "3",
                "--dynamic-candidate-max-k",
                "15",
            ],
        ),
    ]
    available_by_name = dict(available_runs)
    requested_names = [item.strip() for item in args.runs.split(",") if item.strip()]
    if requested_names == ["all"]:
        runs = available_runs
    else:
        unknown = sorted(set(requested_names) - set(available_by_name))
        if unknown:
            raise SystemExit(f"Unknown run(s): {', '.join(unknown)}. Use one of: {', '.join(available_by_name)} or all.")
        runs = [(name, available_by_name[name]) for name in requested_names]
    outputs = [(name, run_pipeline(args, passthrough, name, mode_args)) for name, mode_args in runs]
    summaries = [summarize_run(name, path) for name, path in outputs]
    write_reports(summaries, args, passthrough)
    print(f"\nReport written: {args.report_md}")
    print(f"JSON summary written: {args.report_json}")


if __name__ == "__main__":
    main()
