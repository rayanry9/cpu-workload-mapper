#!/usr/bin/env python3
"""Rebuild ``results/summary.json`` from a benchmark CSV.

Useful after inspecting or editing a CSV by hand, or to re-aggregate an older
run.  The script preserves the metadata of an existing summary when present.

    uv run python scripts/summarize_results.py \
        --csv results/all_test_results.csv \
        --json results/summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from workload_mapper.config import DEFAULT_CHECKPOINT, PROJECT_ROOT  # noqa: E402
from workload_mapper.evaluate import (  # noqa: E402
    format_summary,
    results_metadata,
    summary,
)

INT_FIELDS = {"cores", "seeds"}
TEXT_FIELDS = {"flp", "suite"}


def coerce_row(row: dict[str, str]) -> dict:
    parsed: dict = {}
    for key, value in row.items():
        if key in TEXT_FIELDS:
            parsed[key] = value
        elif key in INT_FIELDS:
            parsed[key] = int(float(value))
        else:
            parsed[key] = float(value)
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default=str(PROJECT_ROOT / "results" / "all_test_results.csv"),
    )
    parser.add_argument(
        "--json",
        default=str(PROJECT_ROOT / "results" / "summary.json"),
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Checkpoint used for the run (for metadata only)",
    )
    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    json_path = Path(args.json)
    with csv_path.open() as handle:
        rows = [coerce_row(row) for row in csv.DictReader(handle)]
    if not rows:
        print(f"error: no rows in {csv_path}", file=sys.stderr)
        return 2

    metadata = results_metadata(args.checkpoint)
    if json_path.is_file():
        previous = json.loads(json_path.read_text())
        metadata = {**metadata, **previous.get("metadata", {})}
    metadata["rows_in_csv"] = len(rows)

    payload = {
        "metadata": metadata,
        "summary": summary(rows),
        "rows": rows,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(format_summary(payload["summary"]))
    print(f"\nWrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
