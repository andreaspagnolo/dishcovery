#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]

TASK1_PIPELINE = ROOT / "code/orin_task1_pipeline.py"
TASK2_PIPELINE = ROOT / "code/orin_task2_pipeline.py"

DEFAULT_TASK1_IMAGE_DIR = Path("/home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/dataset/MM-Food-100K-images-filtered")
DEFAULT_TASK2_IMAGE_DIR = Path("/home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/dataset/food500_subset/images")
DEFAULT_SIGLIP_FP16_ENGINE = Path("/home/danilopau/models_quant/siglip2_visual/visual_fp16.engine")
DEFAULT_RERANKER_LLM_ENGINE_DIR = Path("/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/engine_in1024/llm")
DEFAULT_RERANKER_VISUAL_ENGINE_DIR = Path("/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/engine/visual")


@dataclass
class RunResult:
    name: str
    command: list[str]
    returncode: int
    wall_sec: float
    output_json: Path
    output_csv: Path
    log_path: Path
    memory: dict[str, Any]
    metrics: dict[str, Any]
    benchmark: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run overnight full-dataset task1/task2 inference and write one report.")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/overnight_inference" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--ram-sample-interval-ms", type=int, default=500)
    parser.add_argument("--after-ram-delay-sec", type=float, default=8.0)
    parser.add_argument("--task1-checkpoint-every", type=int, default=50)

    parser.add_argument("--task1-image-dir", type=Path, default=DEFAULT_TASK1_IMAGE_DIR)
    parser.add_argument("--task1-images-list", type=Path, default=ROOT / "dataset/MM-Food-100K/images_dishcovery_aligned_qwen3_counts.txt")
    parser.add_argument("--task1-ground-truth-map", type=Path, default=ROOT / "dataset/MM-Food-100K/image_ground_truth_rows_dishcovery_aligned_qwen3_counts.csv")
    parser.add_argument("--task1-text-cache", type=Path, default=ROOT / "outputs/cache/task1_350_siglip2_pytorch_fp16_text_cache.npz")
    parser.add_argument("--task1-skip-vlm-gap", type=float, default=0.25)

    parser.add_argument("--task2-image-dir", type=Path, default=DEFAULT_TASK2_IMAGE_DIR)
    parser.add_argument("--task2-manifest", type=Path, default=ROOT / "dataset/food500_subset/manifest.csv")
    parser.add_argument("--task2-evaluation-json", type=Path, default=ROOT / "labels/evaluation_data.json")
    parser.add_argument("--task2-caption-bank", type=Path, default=ROOT / "labels/evaluation_data.json")
    parser.add_argument("--task2-caption-cache", type=Path, default=ROOT / "outputs/cache/food500_full_bank4940_siglip2_fp16_caption_cache.npz")
    parser.add_argument("--task2-siglip-keep-gap", type=float, default=3.0)

    parser.add_argument("--siglip-fp16-engine", type=Path, default=DEFAULT_SIGLIP_FP16_ENGINE)
    parser.add_argument("--reranker-llm-engine-dir", type=Path, default=DEFAULT_RERANKER_LLM_ENGINE_DIR)
    parser.add_argument("--reranker-visual-engine-dir", type=Path, default=DEFAULT_RERANKER_VISUAL_ENGINE_DIR)
    return parser.parse_args()


def read_image_count(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            item = raw.strip()
            if item and not item.startswith("#"):
                count += 1
    return count


def system_used_mib() -> float:
    values: dict[str, float] = {}
    with Path("/proc/meminfo").open("r", encoding="utf-8") as handle:
        for raw in handle:
            parts = raw.split()
            if len(parts) >= 2:
                values[parts[0].rstrip(":")] = float(parts[1]) / 1024.0
    total = values.get("MemTotal", 0.0)
    available = values.get("MemAvailable", 0.0)
    return max(0.0, total - available)


def process_tree_rss_mib(root_pid: int) -> float:
    children: dict[int, list[int]] = {}
    rss_by_pid: dict[int, int] = {}
    page_size = os.sysconf("SC_PAGE_SIZE")
    for proc_dir in Path("/proc").iterdir():
        if not proc_dir.name.isdigit():
            continue
        pid = int(proc_dir.name)
        try:
            stat = (proc_dir / "stat").read_text(encoding="utf-8")
            close = stat.rfind(")")
            fields = stat[close + 2 :].split()
            ppid = int(fields[1])
            rss_pages = int(fields[21])
        except Exception:
            continue
        children.setdefault(ppid, []).append(pid)
        rss_by_pid[pid] = rss_pages * page_size

    stack = [root_pid]
    seen: set[int] = set()
    total = 0
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += rss_by_pid.get(pid, 0)
        stack.extend(children.get(pid, []))
    return total / (1024.0 * 1024.0)


class MemoryMonitor:
    def __init__(self, pid: int, interval_ms: int, after_delay_sec: float) -> None:
        self.pid = pid
        self.interval_sec = max(0.05, interval_ms / 1000.0)
        self.after_delay_sec = max(0.0, after_delay_sec)
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._sample()
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self.after_delay_sec:
            time.sleep(self.after_delay_sec)
        after = {
            "time_sec": time.perf_counter(),
            "system_used_mib": system_used_mib(),
            "process_tree_rss_mib": process_tree_rss_mib(self.pid),
        }
        if not self.samples:
            self.samples.append(after)
        peak_system = max(sample["system_used_mib"] for sample in self.samples)
        peak_process = max(sample["process_tree_rss_mib"] for sample in self.samples)
        baseline = self.samples[0]
        return {
            "interval_ms": round(self.interval_sec * 1000.0),
            "sample_count": len(self.samples),
            "baseline_system_used_mib": baseline["system_used_mib"],
            "peak_system_used_mib": peak_system,
            "after_system_used_mib": after["system_used_mib"],
            "real_system_ram_used_mib": max(0.0, peak_system - after["system_used_mib"]),
            "baseline_process_tree_rss_mib": baseline["process_tree_rss_mib"],
            "peak_process_tree_rss_mib": peak_process,
            "after_process_tree_rss_mib": after["process_tree_rss_mib"],
            "real_process_tree_ram_used_mib": max(0.0, peak_process - after["process_tree_rss_mib"]),
        }

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            self._sample()

    def _sample(self) -> None:
        self.samples.append(
            {
                "time_sec": time.perf_counter(),
                "system_used_mib": system_used_mib(),
                "process_tree_rss_mib": process_tree_rss_mib(self.pid),
            }
        )


def task1_command(args: argparse.Namespace, out: Path) -> tuple[list[str], Path, Path, Path]:
    output_json = out / "task1_full_siglip_fp16_qwen4b_awq_int4.json"
    output_csv = out / "task1_full_siglip_fp16_qwen4b_awq_int4.csv"
    log_path = out / "logs/task1_full_siglip_fp16_qwen4b_awq_int4.log"
    sample_count = read_image_count(args.task1_images_list)
    command = [
        str(args.python),
        str(TASK1_PIPELINE),
        "--eval-samples",
        str(sample_count),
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
        str(args.siglip_fp16_engine),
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
        "--vlm-prompt-mode",
        "confidence",
        "--skip-vlm-rel-gap-threshold",
        str(args.task1_skip_vlm_gap),
        "--checkpoint-every",
        str(args.task1_checkpoint_every),
        "--measure",
        "--output-json",
        str(output_json),
        "--predictions-csv",
        str(output_csv),
    ]
    return command, output_json, output_csv, log_path


def task2_command(args: argparse.Namespace, out: Path) -> tuple[list[str], Path, Path, Path]:
    output_json = out / "task2_full_siglip_fp16_reranker2b_int4.json"
    output_csv = out / "task2_full_siglip_fp16_reranker2b_int4.csv"
    log_path = out / "logs/task2_full_siglip_fp16_reranker2b_int4.log"
    command = [
        str(args.python),
        str(TASK2_PIPELINE),
        "--eval-all",
        "--image-dir",
        str(args.task2_image_dir),
        "--manifest",
        str(args.task2_manifest),
        "--evaluation-json",
        str(args.task2_evaluation_json),
        "--caption-bank-json",
        str(args.task2_caption_bank),
        "--caption-text-mode",
        "caption",
        "--siglip-backend",
        "tensorrt_engine",
        "--siglip-trt-engine",
        str(args.siglip_fp16_engine),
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
        "edgellm",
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
        "--measure",
        "--measure-ram",
        "--ram-sample-interval-ms",
        str(args.ram_sample_interval_ms),
        "--output-json",
        str(output_json),
        "--predictions-csv",
        str(output_csv),
    ]
    return command, output_json, output_csv, log_path


def run_command(name: str, command: list[str], output_json: Path, output_csv: Path, log_path: Path, args: argparse.Namespace) -> RunResult:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(f"\n=== {name} ===", flush=True)
    print(" ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(" ".join(command) + "\n\n")
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        monitor = MemoryMonitor(proc.pid, args.ram_sample_interval_ms, args.after_ram_delay_sec)
        monitor.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        returncode = proc.wait()
        memory = monitor.stop()
        log.write("\nRAM monitor:\n")
        log.write(json.dumps(memory, indent=2, sort_keys=True))
        log.write("\n")
    wall_sec = time.perf_counter() - started
    metrics, benchmark = load_metrics(output_json)
    return RunResult(name, command, returncode, wall_sec, output_json, output_csv, log_path, memory, metrics, benchmark)


def load_metrics(output_json: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if not output_json.exists():
        return {}, {}
    try:
        payload = json.loads(output_json.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"failed_to_read_json: {type(exc).__name__}: {exc}"}, {}
    return payload.get("metrics") or {}, payload.get("benchmark") or {}


def fmt_sec(value: float | int | None) -> str:
    if value is None:
        return ""
    value = float(value)
    if value >= 3600:
        return f"{value / 3600.0:.2f} h"
    if value >= 60:
        return f"{value / 60.0:.2f} min"
    return f"{value:.2f} s"


def fmt_mib(value: Any) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.1f} MiB"
    except Exception:
        return str(value)


def metric_summary(result: RunResult) -> str:
    metrics = result.metrics
    if result.name.startswith("task1"):
        return f"F1={metrics.get('f1', '')}, precision={metrics.get('precision', '')}, recall={metrics.get('recall', '')}, rows={metrics.get('rows', '')}"
    return (
        f"caption_acc={metrics.get('caption_accuracy', '')}, class_acc={metrics.get('class_accuracy', '')}, "
        f"siglip_top1={metrics.get('siglip_top1_caption_accuracy', '')}, rows={metrics.get('rows', '')}"
    )


def write_report(out: Path, results: list[RunResult]) -> Path:
    report_path = out / "report.md"
    summary_json = out / "summary.json"
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "results": [
            {
                "name": result.name,
                "returncode": result.returncode,
                "wall_sec": result.wall_sec,
                "command": result.command,
                "output_json": str(result.output_json),
                "output_csv": str(result.output_csv),
                "log_path": str(result.log_path),
                "metrics": result.metrics,
                "benchmark": result.benchmark,
                "memory": result.memory,
            }
            for result in results
        ],
    }
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# Overnight Inference Report",
        "",
        f"Created: `{payload['created_at']}`",
        "",
        "## Results",
        "",
        "| Run | Exit | Metrics | Avg time | Wall time | Real system RAM | Peak process RSS | JSON | CSV | Log |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for result in results:
        avg_time = result.benchmark.get("avg_latency_per_query_sec")
        lines.append(
            "| {name} | {exit} | {metrics} | {avg} | {wall} | {ram} | {rss} | `{json}` | `{csv}` | `{log}` |".format(
                name=result.name,
                exit=result.returncode,
                metrics=metric_summary(result),
                avg=fmt_sec(avg_time),
                wall=fmt_sec(result.wall_sec),
                ram=fmt_mib(result.memory.get("real_system_ram_used_mib")),
                rss=fmt_mib(result.memory.get("peak_process_tree_rss_mib")),
                json=result.output_json,
                csv=result.output_csv,
                log=result.log_path,
            )
        )
    lines.extend(["", "## RAM Definition", ""])
    lines.append("`Real system RAM` is sampled externally as `peak system used during subprocess - system used after subprocess exit`.")
    lines.append("`Peak process RSS` is the maximum RSS of the pipeline process tree while it was running.")
    lines.extend(["", "## Commands", ""])
    for result in results:
        lines.extend([f"### {result.name}", "", "```bash", " ".join(result.command), "```", ""])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)

    results: list[RunResult] = []
    for name, builder in (("task1_full_siglip_fp16_qwen4b_awq_int4", task1_command), ("task2_full_siglip_fp16_reranker2b_int4", task2_command)):
        command, output_json, output_csv, log_path = builder(args, out)
        result = run_command(name, command, output_json, output_csv, log_path, args)
        results.append(result)
        report_path = write_report(out, results)
        print(f"\nUpdated report: {report_path}", flush=True)
        if result.returncode != 0:
            break

    report_path = write_report(out, results)
    print(f"\nFinal report: {report_path}", flush=True)
    raise SystemExit(max((result.returncode for result in results), default=0))


if __name__ == "__main__":
    main()
