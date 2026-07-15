#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "code/orin_task1_pipeline.py"
DEFAULT_IMAGE_DIR = ROOT.parent / "food100k_orin/dataset/MM-Food-100K-images-filtered"
DEFAULT_IMAGES_LIST = ROOT.parent / "food100k_orin/dataset/images_full_difficulty_subset_qwen3_350.txt"
DEFAULT_GROUND_TRUTH_MAP = ROOT / "dataset/MM-Food-100K/image_ground_truth_rows.csv"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/task1_candidate_sweep_full_difficulty_350"
DEFAULT_REPORT_MD = ROOT / "reports/task1_candidate_sweep_full_difficulty_350_report.md"
DEFAULT_REPORT_JSON = ROOT / "reports/task1_candidate_sweep_full_difficulty_350_report.json"


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Run Task 1 candidate-list sweeps for fixed top-k values and the "
            "bounded dynamic candidate-list policy, then write a compact report."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument(
        "--runs",
        default="all",
        help=(
            "Comma-separated runs to execute. Use fixed_top10,fixed_top15,"
            "fixed_top20,fixed_top25,fixed_top30,dynamic,legacy_fixed_top10,"
            "legacy_fixed_top15,legacy_fixed_top20,legacy_fixed_top25,legacy_fixed_top30,"
            "legacy_dynamic,legacy_siglip_qwen, legacy_all, or all. Default: all."
        ),
    )
    parser.add_argument(
        "--no-skip-existing",
        dest="skip_existing",
        action="store_false",
        help="Recompute runs even when their final JSON output already exists.",
    )
    parser.set_defaults(skip_existing=True)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--images-list", type=Path, default=DEFAULT_IMAGES_LIST)
    parser.add_argument("--image-ground-truth-map", type=Path, default=DEFAULT_GROUND_TRUTH_MAP)
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=0,
        help="Number of images to evaluate. 0 means all images in --images-list.",
    )
    parser.add_argument("--eval-first", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to launch code/orin_task1_pipeline.py.",
    )
    parser.add_argument(
        "--skip-vlm-rel-gap-threshold",
        type=float,
        default=0.25,
        help="Skip VLM when (top1_visual - top2_visual) / abs(top1_visual) is at least this value.",
    )
    parser.add_argument(
        "--skip-vlm-visual-selector",
        default="top_ratio",
        choices=("topk", "threshold", "top_delta", "top_ratio", "threshold_delta", "threshold_ratio"),
    )
    parser.add_argument("--skip-vlm-visual-selector-max-labels", type=int, default=3)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Write Task 1 partial JSON/CSV every N images. Default: 0, disabled.",
    )
    parser.add_argument(
        "--vlm-prompt-mode",
        default="confidence",
        choices=("confidence", "count_select", "aligned_count_select", "present_possible"),
    )
    parser.add_argument(
        "--task1-logic",
        choices=("current", "legacy_siglip_qwen"),
        default="current",
        help="Named Task1 logic preset passed through to orin_task1_pipeline.py.",
    )
    args, passthrough = parser.parse_known_args()
    return args, passthrough


def preflight_inputs(args: argparse.Namespace) -> None:
    if not args.image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {args.image_dir}")
    if not args.images_list.exists():
        raise FileNotFoundError(f"Image list does not exist: {args.images_list}")
    if not args.image_ground_truth_map.exists():
        raise FileNotFoundError(f"Ground-truth map does not exist: {args.image_ground_truth_map}")
    names = [line.strip() for line in args.images_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [name for name in names if not (args.image_dir / name).exists()]
    if missing:
        examples = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} image-list entries are missing under {args.image_dir}. "
            f"Examples: {examples}"
        )
    if args.eval_samples <= 0:
        args.eval_samples = len(names)


def fixed_topk_args(top_k: int) -> list[str]:
    return ["--candidate-list-mode", "fixed_topk", "--top-k", str(top_k)]


def legacy_fixed_topk_args(top_k: int) -> list[str]:
    return [
        "--task1-logic",
        "legacy_siglip_qwen",
        "--legacy-keep-candidate-list",
        *fixed_topk_args(top_k),
    ]


def dynamic_args() -> list[str]:
    return [
        "--candidate-list-mode",
        "dynamic_relative_delta",
        "--dynamic-candidate-min-k",
        "10",
        "--dynamic-candidate-max-k",
        "50",
    ]


def available_runs() -> list[tuple[str, list[str]]]:
    return [
        ("fixed_top10", fixed_topk_args(10)),
        ("fixed_top15", fixed_topk_args(15)),
        ("fixed_top20", fixed_topk_args(20)),
        ("fixed_top25", fixed_topk_args(25)),
        ("fixed_top30", fixed_topk_args(30)),
        ("dynamic", dynamic_args()),
        ("legacy_fixed_top10", legacy_fixed_topk_args(10)),
        ("legacy_fixed_top15", legacy_fixed_topk_args(15)),
        ("legacy_fixed_top20", legacy_fixed_topk_args(20)),
        ("legacy_fixed_top25", legacy_fixed_topk_args(25)),
        ("legacy_fixed_top30", legacy_fixed_topk_args(30)),
        (
            "legacy_dynamic",
            [
                "--task1-logic",
                "legacy_siglip_qwen",
                "--legacy-keep-candidate-list",
                *dynamic_args(),
            ],
        ),
        ("legacy_siglip_qwen", ["--task1-logic", "legacy_siglip_qwen"]),
    ]


def selected_runs(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    runs = available_runs()
    by_name = dict(runs)
    requested = [item.strip() for item in args.runs.split(",") if item.strip()]
    if requested == ["all"]:
        return runs
    if requested == ["legacy_all"]:
        return [(name, mode_args) for name, mode_args in runs if name.startswith("legacy_")]
    unknown = sorted(set(requested) - set(by_name) - {"legacy_all"})
    if unknown:
        raise SystemExit(
            f"Unknown run(s): {', '.join(unknown)}. Use one of: {', '.join(by_name)}, legacy_all, or all."
        )
    selected: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    for item in requested:
        names = [name for name, _mode_args in runs if name.startswith("legacy_")] if item == "legacy_all" else [item]
        for name in names:
            if name in seen:
                continue
            selected.append((name, by_name[name]))
            seen.add(name)
    return selected


def last_arg_value(args: list[str], name: str) -> str | None:
    value = None
    for idx, item in enumerate(args[:-1]):
        if item == name:
            value = args[idx + 1]
    return value


def candidate_args_are_overridden(mode_args: list[str]) -> bool:
    candidate_flags = {
        "--candidate-list-mode",
        "--top-k",
        "--dynamic-candidate-min-k",
        "--dynamic-candidate-max-k",
        "--dynamic-candidate-relative-delta",
    }
    return any(item in candidate_flags for item in mode_args)


def run_pipeline(
    args: argparse.Namespace,
    passthrough: list[str],
    run_name: str,
    mode_args: list[str],
) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_dir / f"{run_name}.json"
    predictions_csv = args.output_dir / f"{run_name}_predictions.csv"
    log_path = args.output_dir / f"{run_name}.log"
    if args.skip_existing and output_json.exists():
        print(f"\nSkipping {run_name}; existing JSON: {output_json}")
        return output_json

    effective_mode_args = list(mode_args)
    mode_task1_logic = last_arg_value(effective_mode_args, "--task1-logic") or args.task1_logic
    if (
        mode_task1_logic == "legacy_siglip_qwen"
        and candidate_args_are_overridden(effective_mode_args)
        and "--legacy-keep-candidate-list" not in effective_mode_args
        and "--legacy-keep-candidate-list" not in passthrough
    ):
        effective_mode_args.insert(0, "--legacy-keep-candidate-list")

    cmd = [
        args.python,
        str(PIPELINE),
        "--measure",
        "--image-dir",
        str(args.image_dir),
        "--images-list",
        str(args.images_list),
        "--image-ground-truth-map",
        str(args.image_ground_truth_map),
        "--eval-samples",
        str(args.eval_samples),
        "--seed",
        str(args.seed),
        "--skip-vlm-rel-gap-threshold",
        str(args.skip_vlm_rel_gap_threshold),
        "--skip-vlm-visual-selector",
        args.skip_vlm_visual_selector,
        "--skip-vlm-visual-selector-max-labels",
        str(args.skip_vlm_visual_selector_max_labels),
        "--task1-logic",
        args.task1_logic,
        "--vlm-prompt-mode",
        args.vlm_prompt_mode,
        "--checkpoint-every",
        str(args.checkpoint_every),
        "--output-json",
        str(output_json),
        "--predictions-csv",
        str(predictions_csv),
        *effective_mode_args,
        *passthrough,
    ]
    if args.eval_first:
        cmd.append("--eval-first")

    print(f"\nRunning {run_name}")
    print(" ".join(cmd))
    with log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write(" ".join(cmd) + "\n")
        log_handle.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log_handle.write(line)
            log_handle.flush()
        returncode = proc.wait()
    if returncode != 0:
        print(f"Run log saved: {log_path}")
        raise subprocess.CalledProcessError(returncode, cmd)
    print(f"Run log saved: {log_path}")
    return output_json


def fmt_float(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def fmt_seconds(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}s"


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def summarize_run(name: str, path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    benchmark = data.get("benchmark", {})
    timing = data.get("timing_summary_sec", {})
    per_image_avg = timing.get("per_image_averages_sec", {})
    settings = data.get("settings", {})
    skip = data.get("skip_vlm_summary", {})
    traces = data.get("traces", [])
    candidate_counts = [int(trace.get("settings", {}).get("effective_candidate_k", 0)) for trace in traces]

    return {
        "name": name,
        "path": str(path),
        "rows": metrics.get("rows", data.get("image_count")),
        "task1_logic": settings.get("task1_logic"),
        "legacy_keep_candidate_list": settings.get("legacy_keep_candidate_list"),
        "candidate_list_mode": settings.get("candidate_list_mode"),
        "top_k": settings.get("top_k"),
        "dynamic_candidate_relative_delta": settings.get("dynamic_candidate_relative_delta"),
        "dynamic_candidate_min_k": settings.get("dynamic_candidate_min_k"),
        "dynamic_candidate_max_k": settings.get("dynamic_candidate_max_k"),
        "candidate_avg": (sum(candidate_counts) / len(candidate_counts)) if candidate_counts else None,
        "candidate_min": min(candidate_counts) if candidate_counts else None,
        "candidate_p95": percentile(candidate_counts, 95),
        "candidate_max": max(candidate_counts) if candidate_counts else None,
        "f1": metrics.get("f1"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "rowavg_f1": metrics.get("rowavg_f1"),
        "exact_match_rows": metrics.get("exact_match_rows"),
        "mean_predicted_labels": metrics.get("mean_predicted_labels"),
        "mean_ground_truth_labels": metrics.get("mean_ground_truth_labels"),
        "avg_time_per_instance_sec": benchmark.get("avg_latency_per_query_sec"),
        "p95_time_per_instance_sec": benchmark.get("p95_latency_per_query_sec"),
        "avg_qwen_sec": per_image_avg.get("qwen_avg_sec"),
        "skip_vlm_enabled": skip.get("enabled"),
        "skip_vlm_skipped_rows": skip.get("skipped_rows"),
        "skip_vlm_skip_rate": skip.get("skip_rate"),
        "visual_rel_gap_avg": skip.get("visual_rel_gap_avg"),
    }


def candidate_text(item: dict[str, Any]) -> str:
    if item["candidate_avg"] is None:
        return "n/a"
    return (
        f"{float(item['candidate_avg']):.1f}/"
        f"{int(item['candidate_min'])}/"
        f"{fmt_float(item['candidate_p95'], 1)}/"
        f"{int(item['candidate_max'])}"
    )


def write_reports(summaries: list[dict[str, Any]], args: argparse.Namespace, passthrough: list[str]) -> None:
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# Task 1 Candidate List Sweep",
        "",
        f"Images list: `{args.images_list}`",
        f"Default Task1 logic: `{args.task1_logic}`. Individual run rows may override it.",
        f"Skip VLM: rel-gap >= `{args.skip_vlm_rel_gap_threshold}`, selector `{args.skip_vlm_visual_selector}`, max labels `{args.skip_vlm_visual_selector_max_labels}`.",
        f"Prompt mode: `{args.vlm_prompt_mode}`.",
    ]
    if passthrough:
        lines.append(f"Extra Task 1 args: `{' '.join(passthrough)}`.")
    lines.extend(
        [
            "",
            "| Run | Logic | Candidate Mode | Rows | Candidates avg/min/p95/max | F1 | Precision | Recall | Row Avg F1 | Exact | Mean Pred | Skip Rate | Avg Time | Avg Qwen | P95 Time |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in summaries:
        rows = int(item["rows"] or 0)
        exact = item["exact_match_rows"]
        exact_text = "n/a" if exact is None else f"{int(exact)}/{rows}"
        lines.append(
            "| {name} | {logic} | {candidate_mode} | {rows} | {candidates} | {f1} | {precision} | {recall} | {rowavg_f1} | "
            "{exact} | {mean_pred} | {skip_rate} | {avg_time} | {avg_qwen} | {p95_time} |".format(
                name=item["name"],
                logic=item.get("task1_logic") or "n/a",
                candidate_mode=item.get("candidate_list_mode") or "n/a",
                rows=rows,
                candidates=candidate_text(item),
                f1=fmt_float(item["f1"]),
                precision=fmt_float(item["precision"]),
                recall=fmt_float(item["recall"]),
                rowavg_f1=fmt_float(item["rowavg_f1"]),
                exact=exact_text,
                mean_pred=fmt_float(item["mean_predicted_labels"], 3),
                skip_rate=fmt_float(item["skip_vlm_skip_rate"], 4),
                avg_time=fmt_seconds(item["avg_time_per_instance_sec"]),
                avg_qwen=fmt_seconds(item["avg_qwen_sec"]),
                p95_time=fmt_seconds(item["p95_time_per_instance_sec"]),
            )
        )
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args, passthrough = parse_args()
    preflight_inputs(args)
    summaries: list[dict[str, Any]] = []
    for name, mode_args in selected_runs(args):
        output = run_pipeline(args, passthrough, name, mode_args)
        summaries.append(summarize_run(name, output))
        write_reports(summaries, args, passthrough)
        print(f"Candidate-iteration checkpoint written: {args.report_md}")
    print(f"\nReport written: {args.report_md}")
    print(f"JSON summary written: {args.report_json}")


if __name__ == "__main__":
    main()
