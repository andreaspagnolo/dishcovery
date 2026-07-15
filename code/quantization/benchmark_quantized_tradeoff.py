#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
TASK1_PIPELINE = ROOT / "code/orin_task1_pipeline.py"
TASK2_PIPELINE = ROOT / "code/orin_task2_pipeline.py"

DEFAULT_TASK1_IMAGE_DIR = Path("/home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/dataset/MM-Food-100K-images-filtered")
DEFAULT_TASK2_IMAGE_DIR = Path("/home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/dataset/food500_subset/images")
DEFAULT_SIGLIP_FP16_ENGINE = Path("/home/danilopau/models_quant/siglip2_visual/visual_fp16.engine")
DEFAULT_SIGLIP_INT8_ENGINE = Path("/home/danilopau/models_quant/siglip2_visual/visual_int8_matmul_qdq_8calib_minmax.engine")
DEFAULT_RERANKER_LLM_ENGINE_DIR = Path("/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/engine_in1024/llm")
DEFAULT_RERANKER_VISUAL_ENGINE_DIR = Path("/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/engine/visual")
DEFAULT_QWEN4B_WORKSPACE = Path("/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-4B-Instruct")


@dataclass(frozen=True)
class RunSpec:
    name: str
    task: str
    command: list[str]
    output_json: Path
    output_csv: Path
    log_path: Path
    artifact_paths: tuple[Path, ...]
    baseline_name: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark quantized SigLIP2 and Qwen3-VL-Reranker-2B candidates against "
            "FP16 TensorRT/SentenceTransformers baselines on the existing Task 1 and Task 2 pipelines."
        )
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/quantization/tradeoff_benchmark")
    parser.add_argument("--tasks", default="task1,task2", help="Comma-separated task list: task1, task2.")
    parser.add_argument("--profile", choices=("smoke", "quick", "benchmark"), default="quick")
    parser.add_argument("--samples", type=int, default=None, help="Override sample count. benchmark defaults to 350.")
    parser.add_argument("--reuse-existing", action="store_true", help="Do not rerun a spec when its output JSON already exists.")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--accuracy-tolerance", type=float, default=0.02)
    parser.add_argument("--ram-sample-interval-ms", type=int, default=200)

    parser.add_argument("--task1-image-dir", type=Path, default=DEFAULT_TASK1_IMAGE_DIR)
    parser.add_argument("--task1-images-list", type=Path, default=ROOT / "dataset/MM-Food-100K/images_significant_subset_qwen3_350.txt")
    parser.add_argument("--task1-ground-truth-map", type=Path, default=ROOT / "dataset/MM-Food-100K/image_ground_truth_rows_dishcovery_aligned_qwen3_counts.csv")
    parser.add_argument("--task1-text-cache", type=Path, default=ROOT / "outputs/cache/task1_350_siglip2_pytorch_fp16_text_cache.npz")

    parser.add_argument("--task2-image-dir", type=Path, default=DEFAULT_TASK2_IMAGE_DIR)
    parser.add_argument("--task2-images-list", type=Path, default=ROOT / "dataset/food500_subset/images_difficulty_matched_gap3_350.txt")
    parser.add_argument("--task2-caption-cache", type=Path, default=ROOT / "outputs/cache/food500_full_bank4940_siglip2_fp16_caption_cache.npz")
    parser.add_argument("--task2-caption-bank", type=Path, default=ROOT / "labels/evaluation_data.json")
    parser.add_argument("--task2-evaluation-json", type=Path, default=ROOT / "labels/evaluation_data.json")
    parser.add_argument("--task2-siglip-keep-gap", type=float, default=2.0)

    parser.add_argument("--siglip-fp16-engine", type=Path, default=DEFAULT_SIGLIP_FP16_ENGINE)
    parser.add_argument("--siglip-int8-engine", type=Path, default=DEFAULT_SIGLIP_INT8_ENGINE)
    parser.add_argument("--reranker-llm-engine-dir", type=Path, default=DEFAULT_RERANKER_LLM_ENGINE_DIR)
    parser.add_argument("--reranker-visual-engine-dir", type=Path, default=DEFAULT_RERANKER_VISUAL_ENGINE_DIR)
    parser.add_argument("--qwen4b-workspace", type=Path, default=DEFAULT_QWEN4B_WORKSPACE)
    return parser.parse_args()


def sample_count(args: argparse.Namespace) -> int:
    if args.samples is not None:
        return int(args.samples)
    return {"smoke": 1, "quick": 24, "benchmark": 350}[args.profile]


def selected_tasks(args: argparse.Namespace) -> set[str]:
    tasks = {item.strip().lower() for item in str(args.tasks).split(",") if item.strip()}
    unknown = tasks - {"task1", "task2"}
    if unknown:
        raise ValueError(f"Unsupported tasks: {sorted(unknown)}")
    return tasks


def file_size_bytes(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return file_size_bytes(path)
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += file_size_bytes(item)
    return total


def fmt_mib(value: float | int | None) -> str:
    if value is None:
        return ""
    return f"{float(value):.1f}"


def fmt_float(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def read_proc_status_kib(pid: int, key: str) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(f"{key}:"):
                parts = line.split()
                return int(parts[1]) if len(parts) >= 2 else 0
    except Exception:
        return 0
    return 0


def process_children_by_parent() -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = stat_path.read_text(encoding="utf-8", errors="ignore")
            after_name = text.rsplit(")", 1)[1].strip().split()
            ppid = int(after_name[1])
            pid = int(stat_path.parent.name)
        except Exception:
            continue
        children.setdefault(ppid, []).append(pid)
    return children


def process_tree_pids(root_pid: int) -> list[int]:
    children = process_children_by_parent()
    seen: set[int] = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, []))
    return sorted(seen)


def process_tree_rss_mib(root_pid: int) -> float:
    kib = sum(read_proc_status_kib(pid, "VmRSS") for pid in process_tree_pids(root_pid))
    return kib / 1024.0


class ProcessMemoryMonitor:
    def __init__(self, pid: int, interval_ms: int) -> None:
        self.pid = int(pid)
        self.interval_sec = max(0.05, float(interval_ms) / 1000.0)
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.samples.append({"time_sec": time.perf_counter(), "process_tree_rss_mib": process_tree_rss_mib(self.pid)})
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=max(1.0, self.interval_sec * 2.0))
        self.samples.append({"time_sec": time.perf_counter(), "process_tree_rss_mib": process_tree_rss_mib(self.pid)})
        values = [sample["process_tree_rss_mib"] for sample in self.samples]
        return {
            "enabled": True,
            "sample_count": len(values),
            "peak_process_tree_rss_mib": max(values) if values else 0.0,
            "final_process_tree_rss_mib": values[-1] if values else 0.0,
        }

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            self.samples.append({"time_sec": time.perf_counter(), "process_tree_rss_mib": process_tree_rss_mib(self.pid)})


def run_command(spec: RunSpec, args: argparse.Namespace) -> dict[str, Any]:
    spec.log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with spec.log_path.open("w", encoding="utf-8") as log:
        log.write("+ " + " ".join(shlex.quote(part) for part in spec.command) + "\n")
        log.flush()
        proc = subprocess.Popen(
            spec.command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        monitor = ProcessMemoryMonitor(proc.pid, args.ram_sample_interval_ms)
        monitor.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        returncode = proc.wait()
        memory = monitor.stop()
    return {
        "returncode": returncode,
        "wall_sec": time.perf_counter() - started,
        "memory_monitor": memory,
    }


def task1_common_args(args: argparse.Namespace, n: int, engine: Path, output_json: Path, output_csv: Path) -> list[str]:
    return [
        str(args.python),
        str(TASK1_PIPELINE),
        "--eval-samples",
        str(n),
        "--eval-first",
        "--image-dir",
        str(args.task1_image_dir),
        "--images-list",
        str(args.task1_images_list),
        "--image-ground-truth-map",
        str(args.task1_ground_truth_map),
        "--siglip-backend",
        "tensorrt_engine",
        "--siglip-trt-engine",
        str(engine),
        "--text-cache",
        str(args.task1_text_cache),
        "--text-cache-require-hit",
        "--vlm-backend",
        "edgellm",
        "--edgellm-runtime-mode",
        "persistent",
        "--edgellm-model-name",
        "Qwen3-VL-4B-Instruct",
        "--edgellm-llm-engine-profile",
        "max-input-4096",
        "--skip-vlm-rel-gap-threshold",
        "0.25",
        "--measure",
        "--output-json",
        str(output_json),
        "--predictions-csv",
        str(output_csv),
    ]


def task2_common_args(
    args: argparse.Namespace,
    n: int,
    siglip_engine: Path,
    reranker_backend: str,
    output_json: Path,
    output_csv: Path,
) -> list[str]:
    command = [
        str(args.python),
        str(TASK2_PIPELINE),
        "--eval-samples",
        str(n),
        "--eval-first",
        "--image-dir",
        str(args.task2_image_dir),
        "--images-list",
        str(args.task2_images_list),
        "--evaluation-json",
        str(args.task2_evaluation_json),
        "--caption-bank-json",
        str(args.task2_caption_bank),
        "--caption-text-mode",
        "caption",
        "--siglip-backend",
        "tensorrt_engine",
        "--siglip-trt-engine",
        str(siglip_engine),
        "--caption-cache",
        str(args.task2_caption_cache),
        "--caption-cache-allow-mismatch",
        "--caption-cache-require-hit",
        "--final-score-mode",
        "siglip_guarded",
        "--siglip-keep-gap",
        str(args.task2_siglip_keep_gap),
        "--siglip-top-k",
        "5",
        "--rerank-top-k",
        "5",
        "--reranker-size",
        "2B",
        "--reranker-backend",
        reranker_backend,
        "--measure",
        "--measure-ram",
        "--output-json",
        str(output_json),
        "--predictions-csv",
        str(output_csv),
    ]
    if reranker_backend == "edgellm":
        command.extend(
            [
                "--reranker-edgellm-score-mode",
                "logit_score",
                "--edgellm-model-name",
                "Qwen3-VL-Reranker-2B",
                "--edgellm-llm-engine-dir",
                str(args.reranker_llm_engine_dir),
                "--edgellm-visual-engine-dir",
                str(args.reranker_visual_engine_dir),
                "--edgellm-runtime-mode",
                "persistent",
            ]
        )
    else:
        command.extend(["--torch-dtype", "float16", "--reranker-local-files-only"])
    return command


def build_specs(args: argparse.Namespace) -> list[RunSpec]:
    n = sample_count(args)
    out = args.output_dir
    specs: list[RunSpec] = []
    tasks = selected_tasks(args)

    if "task1" in tasks:
        for name, engine, baseline in [
            ("task1_siglip_fp16_trt_qwen4b_int4", args.siglip_fp16_engine, None),
            ("task1_siglip_int8_trt_qwen4b_int4", args.siglip_int8_engine, "task1_siglip_fp16_trt_qwen4b_int4"),
        ]:
            output_json = out / f"{name}.json"
            output_csv = out / f"{name}.csv"
            specs.append(
                RunSpec(
                    name=name,
                    task="task1",
                    command=task1_common_args(args, n, engine, output_json, output_csv),
                    output_json=output_json,
                    output_csv=output_csv,
                    log_path=out / "logs" / f"{name}.log",
                    artifact_paths=(engine, args.qwen4b_workspace / "engines/llm_in4096_kv8192", args.qwen4b_workspace / "engines/visual"),
                    baseline_name=baseline,
                )
            )

    if "task2" in tasks:
        matrix = [
            ("task2_siglip_fp16_trt_reranker2b_fp16", args.siglip_fp16_engine, "sentence_transformers", None),
            ("task2_siglip_int8_trt_reranker2b_fp16", args.siglip_int8_engine, "sentence_transformers", "task2_siglip_fp16_trt_reranker2b_fp16"),
            ("task2_siglip_fp16_trt_reranker2b_int4", args.siglip_fp16_engine, "edgellm", "task2_siglip_fp16_trt_reranker2b_fp16"),
            ("task2_siglip_int8_trt_reranker2b_int4", args.siglip_int8_engine, "edgellm", "task2_siglip_fp16_trt_reranker2b_fp16"),
        ]
        for name, siglip_engine, reranker_backend, baseline in matrix:
            output_json = out / f"{name}.json"
            output_csv = out / f"{name}.csv"
            reranker_artifacts: tuple[Path, ...]
            if reranker_backend == "edgellm":
                reranker_artifacts = (args.reranker_llm_engine_dir, args.reranker_visual_engine_dir)
            else:
                reranker_artifacts = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-Reranker-2B",)
            specs.append(
                RunSpec(
                    name=name,
                    task="task2",
                    command=task2_common_args(args, n, siglip_engine, reranker_backend, output_json, output_csv),
                    output_json=output_json,
                    output_csv=output_csv,
                    log_path=out / "logs" / f"{name}.log",
                    artifact_paths=(siglip_engine, *reranker_artifacts),
                    baseline_name=baseline,
                )
            )
    return specs


def preflight(specs: list[RunSpec], args: argparse.Namespace) -> dict[str, Any]:
    required = {
        "python": args.python,
        "task1_pipeline": TASK1_PIPELINE,
        "task2_pipeline": TASK2_PIPELINE,
        "siglip_fp16_engine": args.siglip_fp16_engine,
        "siglip_int8_engine": args.siglip_int8_engine,
    }
    if "task1" in selected_tasks(args):
        required.update(
            {
                "task1_image_dir": args.task1_image_dir,
                "task1_images_list": args.task1_images_list,
                "task1_ground_truth_map": args.task1_ground_truth_map,
                "task1_text_cache": args.task1_text_cache,
                "qwen4b_llm_engine": args.qwen4b_workspace / "engines/llm_in4096_kv8192/llm.engine",
                "qwen4b_visual_engine": args.qwen4b_workspace / "engines/visual/visual/visual.engine",
            }
        )
    if "task2" in selected_tasks(args):
        required.update(
            {
                "task2_image_dir": args.task2_image_dir,
                "task2_images_list": args.task2_images_list,
                "task2_caption_cache": args.task2_caption_cache,
                "task2_caption_bank": args.task2_caption_bank,
                "task2_evaluation_json": args.task2_evaluation_json,
                "reranker_llm_engine": args.reranker_llm_engine_dir / "llm.engine",
                "reranker_visual_engine": args.reranker_visual_engine_dir / "visual/visual.engine",
            }
        )
    checks = []
    ok = True
    for label, path in required.items():
        exists = path.exists()
        ok = ok and exists
        checks.append({"label": label, "path": str(path), "exists": exists})
    return {"ok": ok, "checks": checks, "spec_count": len(specs)}


def load_pipeline_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def task_metric(task: str, report: dict[str, Any]) -> float | None:
    metrics = report.get("metrics") or {}
    key = "f1" if task == "task1" else "caption_accuracy"
    value = metrics.get(key)
    return float(value) if value is not None else None


def extract_result(spec: RunSpec, run_info: dict[str, Any]) -> dict[str, Any]:
    report = load_pipeline_json(spec.output_json)
    metrics = report.get("metrics") or {}
    benchmark = report.get("benchmark") or {}
    ram = report.get("ram") or {}
    pipeline_ram = ram.get("peak_process_tree_rss_mib")
    monitor_ram = (run_info.get("memory_monitor") or {}).get("peak_process_tree_rss_mib")
    artifact_bytes = sum(dir_size_bytes(path) for path in spec.artifact_paths)
    return {
        "name": spec.name,
        "task": spec.task,
        "baseline_name": spec.baseline_name,
        "returncode": run_info.get("returncode"),
        "wall_sec": run_info.get("wall_sec"),
        "output_json": str(spec.output_json),
        "output_csv": str(spec.output_csv),
        "log_path": str(spec.log_path),
        "artifact_paths": [str(path) for path in spec.artifact_paths],
        "artifact_size_mib": artifact_bytes / (1024.0 * 1024.0),
        "metric": task_metric(spec.task, report),
        "metrics": metrics,
        "latency_avg_sec": benchmark.get("avg_latency_per_query_sec"),
        "latency_p95_sec": benchmark.get("p95_latency_per_query_sec"),
        "throughput_images_per_second": benchmark.get("throughput_images_per_second"),
        "pipeline_peak_rss_mib": pipeline_ram,
        "monitor_peak_rss_mib": monitor_ram,
        "models": report.get("models") or {},
        "settings": report.get("settings") or {},
    }


def annotate_comparisons(results: list[dict[str, Any]], tolerance: float) -> None:
    by_name = {result["name"]: result for result in results}
    for result in results:
        baseline_name = result.get("baseline_name")
        if not baseline_name:
            result["comparison"] = {"is_baseline": True}
            continue
        baseline = by_name.get(str(baseline_name))
        metric = result.get("metric")
        baseline_metric = baseline.get("metric") if baseline else None
        latency = result.get("latency_avg_sec")
        baseline_latency = baseline.get("latency_avg_sec") if baseline else None
        artifact = result.get("artifact_size_mib")
        baseline_artifact = baseline.get("artifact_size_mib") if baseline else None
        comparison = {
            "baseline": baseline_name,
            "metric_delta": None if metric is None or baseline_metric is None else float(metric) - float(baseline_metric),
            "metric_within_tolerance": None
            if metric is None or baseline_metric is None
            else float(metric) >= float(baseline_metric) - tolerance,
            "latency_speedup": None
            if latency in (None, 0) or baseline_latency in (None, 0)
            else float(baseline_latency) / float(latency),
            "artifact_size_ratio": None
            if artifact in (None, 0) or baseline_artifact in (None, 0)
            else float(artifact) / float(baseline_artifact),
        }
        result["comparison"] = comparison


def best_by_task(results: list[dict[str, Any]]) -> dict[str, str]:
    picks: dict[str, str] = {}
    for task in sorted({r["task"] for r in results}):
        candidates = [r for r in results if r["task"] == task and r.get("returncode") == 0 and r.get("metric") is not None]
        pass_candidates = [
            r
            for r in candidates
            if (r.get("comparison") or {}).get("is_baseline") or (r.get("comparison") or {}).get("metric_within_tolerance") is True
        ]
        pool = pass_candidates or candidates
        if not pool:
            continue
        pool.sort(
            key=lambda r: (
                0 if "int8" in r["name"] or "int4" in r["name"] else 1,
                float(r.get("latency_avg_sec") or 1e9),
                float(r.get("artifact_size_mib") or 1e9),
                -float(r.get("metric") or 0.0),
            )
        )
        picks[task] = pool[0]["name"]
    return picks


def write_report(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Quantized Model Trade-off Benchmark",
        "",
        f"Profile: `{summary['profile']}`; samples: `{summary['samples']}`.",
        "",
        "## Recommendation",
        "",
    ]
    picks = summary.get("recommended") or {}
    if picks:
        for task, name in picks.items():
            lines.append(f"- `{task}`: `{name}`")
    else:
        lines.append("- No successful run was available for recommendation.")
    lines.extend(
        [
            "",
            "## Results",
            "",
            "| Run | Task | Metric | Avg Latency s | P95 Latency s | Peak RSS MiB | Artifact MiB | Delta vs FP16 | Speedup | Size Ratio |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for result in summary["results"]:
        comparison = result.get("comparison") or {}
        peak_rss = result.get("pipeline_peak_rss_mib") or result.get("monitor_peak_rss_mib")
        lines.append(
            "| {name} | {task} | {metric} | {lat} | {p95} | {rss} | {artifact} | {delta} | {speedup} | {ratio} |".format(
                name=f"`{result['name']}`",
                task=result["task"],
                metric=fmt_float(result.get("metric")),
                lat=fmt_float(result.get("latency_avg_sec"), 3),
                p95=fmt_float(result.get("latency_p95_sec"), 3),
                rss=fmt_mib(peak_rss),
                artifact=fmt_mib(result.get("artifact_size_mib")),
                delta=fmt_float(comparison.get("metric_delta")),
                speedup=fmt_float(comparison.get("latency_speedup"), 2),
                ratio=fmt_float(comparison.get("artifact_size_ratio"), 2),
            )
        )
    lines.extend(
        [
            "",
            "## Preflight",
            "",
            "| Check | Exists | Path |",
            "| --- | --- | --- |",
        ]
    )
    for check in summary["preflight"]["checks"]:
        lines.append(f"| {check['label']} | {check['exists']} | `{check['path']}` |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    specs = build_specs(args)
    preflight_info = preflight(specs, args)
    if not preflight_info["ok"]:
        summary = {
            "schema_version": "quantized_tradeoff_benchmark_v1",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "profile": args.profile,
            "samples": sample_count(args),
            "preflight": preflight_info,
            "results": [],
            "recommended": {},
        }
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        write_report(summary, args.output_dir / "report.md")
        missing = [check for check in preflight_info["checks"] if not check["exists"]]
        raise SystemExit(f"Preflight failed; missing {len(missing)} required paths. See {args.output_dir / 'report.md'}")

    run_infos: dict[str, dict[str, Any]] = {}
    for spec in specs:
        if args.reuse_existing and spec.output_json.exists():
            print(f"Reusing existing output for {spec.name}: {spec.output_json}")
            run_infos[spec.name] = {"returncode": 0, "wall_sec": None, "memory_monitor": {"enabled": False}}
            continue
        print(f"\n=== Running {spec.name} ===")
        run_info = run_command(spec, args)
        run_infos[spec.name] = run_info
        if run_info.get("returncode") != 0:
            print(f"Run failed: {spec.name} returncode={run_info.get('returncode')}")
            if args.fail_fast:
                break

    results = [extract_result(spec, run_infos.get(spec.name, {"returncode": None})) for spec in specs]
    annotate_comparisons(results, args.accuracy_tolerance)
    summary = {
        "schema_version": "quantized_tradeoff_benchmark_v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "profile": args.profile,
        "samples": sample_count(args),
        "accuracy_tolerance": args.accuracy_tolerance,
        "preflight": preflight_info,
        "results": results,
        "recommended": best_by_task(results),
    }
    summary_path = args.output_dir / "summary.json"
    report_path = args.output_dir / "report.md"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    write_report(summary, report_path)
    print(f"Summary JSON: {summary_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
