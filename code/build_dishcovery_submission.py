#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK1_COUNT = 6756
DEFAULT_TASK2_COUNT = 2892


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a Dishcovery Challenge CSV from Task 1 and Task 2 prediction files. "
            "The script intentionally does not create submission.csv by default."
        )
    )
    parser.add_argument(
        "--task1-predictions",
        type=Path,
        default=ROOT / "outputs/task1_orin/dishcovery_test1_predictions.csv",
        help="CSV with Task 1 rows. Supported columns: row_id,class_ids.",
    )
    parser.add_argument(
        "--task2-predictions",
        type=Path,
        default=ROOT / "outputs/task2_orin/dishcovery_test2_stage4e_predictions.csv",
        help=(
            "CSV with Task 2 rows. Supported columns: row_id/class_ids, row_id/pred_id, "
            "or prediction_filename where values look like caption_001713."
        ),
    )
    parser.add_argument("--task1-count", type=int, default=DEFAULT_TASK1_COUNT)
    parser.add_argument("--task2-count", type=int, default=DEFAULT_TASK2_COUNT)
    parser.add_argument("--task2-row-offset", type=int, default=DEFAULT_TASK1_COUNT)
    parser.add_argument("--usage", default="Public")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/dishcovery_stage4e_submission.csv",
        help="Output CSV path. Avoid naming this submission.csv if the file should not be committed.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=ROOT / "outputs/dishcovery_stage4e_submission_report.json",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def clean_ids(value: Any, *, allow_multi: bool) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError("Empty class id value")
    parts = [part.strip() for part in text.split("-") if part.strip()]
    ids = [int(part) for part in parts]
    if not allow_multi and len(ids) != 1:
        raise ValueError(f"Expected one class id, got {text!r}")
    return "-".join(str(value) for value in ids)


def caption_id_from_filename(value: str) -> int:
    match = re.search(r"caption_(\d+)", str(value or ""))
    if not match:
        raise ValueError(f"Could not parse caption id from prediction_filename={value!r}")
    return int(match.group(1))


def load_task1(path: Path, expected_count: int) -> dict[int, str]:
    rows = read_csv_rows(path)
    out: dict[int, str] = {}
    for idx, row in enumerate(rows):
        row_id = int(row["row_id"]) if row.get("row_id") not in (None, "") else idx
        if row_id in out:
            raise ValueError(f"Duplicate Task 1 row_id={row_id} in {path}")
        if "class_ids" not in row:
            raise ValueError(f"{path} must contain a class_ids column for Task 1")
        out[row_id] = clean_ids(row["class_ids"], allow_multi=True)
    missing = [idx for idx in range(expected_count) if idx not in out]
    if missing:
        raise ValueError(f"Task 1 is missing {len(missing)} rows; first missing ids: {missing[:10]}")
    return {idx: out[idx] for idx in range(expected_count)}


def load_task2(path: Path, expected_count: int, row_offset: int) -> dict[int, str]:
    rows = read_csv_rows(path)
    out: dict[int, str] = {}
    for idx, row in enumerate(rows):
        if row.get("row_id") not in (None, ""):
            row_id = int(row["row_id"])
        else:
            row_id = row_offset + idx

        if "class_ids" in row and str(row.get("class_ids", "")).strip():
            class_ids = clean_ids(row["class_ids"], allow_multi=False)
        elif "pred_id" in row and str(row.get("pred_id", "")).strip():
            class_ids = str(int(row["pred_id"]))
        elif "prediction_filename" in row and str(row.get("prediction_filename", "")).strip():
            class_ids = str(caption_id_from_filename(row["prediction_filename"]))
        else:
            raise ValueError(
                f"{path} Task 2 rows must contain class_ids, pred_id, or prediction_filename. "
                f"Problem row index: {idx}"
            )
        if row_id in out:
            raise ValueError(f"Duplicate Task 2 row_id={row_id} in {path}")
        out[row_id] = class_ids

    expected_ids = range(row_offset, row_offset + expected_count)
    missing = [idx for idx in expected_ids if idx not in out]
    if missing:
        raise ValueError(f"Task 2 is missing {len(missing)} rows; first missing ids: {missing[:10]}")
    return {idx: out[idx] for idx in expected_ids}


def write_submission(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_id", "Usage", "class_ids", "Task"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    task1 = load_task1(args.task1_predictions, args.task1_count)
    task2 = load_task2(args.task2_predictions, args.task2_count, args.task2_row_offset)

    rows: list[dict[str, str]] = []
    for row_id, class_ids in task1.items():
        rows.append({"row_id": str(row_id), "Usage": args.usage, "class_ids": class_ids, "Task": "multi"})
    for row_id, class_ids in task2.items():
        rows.append({"row_id": str(row_id), "Usage": args.usage, "class_ids": class_ids, "Task": "single"})

    write_submission(args.output, rows)
    report = {
        "schema_version": "dishcovery_submission_builder_v1",
        "output": str(args.output),
        "task1_predictions": str(args.task1_predictions),
        "task2_predictions": str(args.task2_predictions),
        "counts": {
            "rows_total": len(rows),
            "task1_multi_rows": len(task1),
            "task2_single_rows": len(task2),
        },
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
