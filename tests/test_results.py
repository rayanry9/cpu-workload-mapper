"""Consistency checks for the committed benchmark artifacts."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from workload_mapper.config import PROJECT_ROOT
from workload_mapper.evaluate import SUITES

RESULTS = PROJECT_ROOT / "results"
CSV_PATH = RESULTS / "all_test_results.csv"
JSON_PATH = RESULTS / "summary.json"

pytestmark = pytest.mark.skipif(
    not (CSV_PATH.is_file() and JSON_PATH.is_file()),
    reason="benchmark results not generated",
)

NUMERIC_FIELDS = (
    "rand_mean",
    "rand_min",
    "greedy",
    "rl_mean",
    "rl_std",
    "gain_vs_rand",
    "gain_vs_greedy",
    "infer_ms",
)


def _read_rows() -> list[dict]:
    with CSV_PATH.open() as handle:
        return list(csv.DictReader(handle))


def test_csv_has_one_row_per_floorplan_and_suite():
    rows = _read_rows()
    floorplans = {row["flp"] for row in rows}
    assert len(rows) == len(floorplans) * len(SUITES)
    assert len(floorplans) == 23
    assert {row["suite"] for row in rows} == set(SUITES)
    assert all(int(row["cores"]) == 8 for row in rows)


def test_numeric_values_are_valid_and_consistent():
    for row in _read_rows():
        values = {key: float(row[key]) for key in NUMERIC_FIELDS}
        assert all(np.isfinite(value) for value in values.values())
        assert values["rand_min"] <= values["rand_mean"]
        assert values["rl_std"] >= 0.0
        assert values["infer_ms"] > 0.0
        assert np.isclose(
            values["gain_vs_rand"],
            values["rand_mean"] - values["rl_mean"],
            atol=1e-6,
        )
        assert np.isclose(
            values["gain_vs_greedy"],
            values["greedy"] - values["rl_mean"],
            atol=1e-6,
        )


def test_summary_matches_csv():
    payload = json.loads(JSON_PATH.read_text())
    rows = _read_rows()
    stats = payload["summary"]
    assert stats["rows"] == len(rows)
    assert stats["floorplans"] == len({row["flp"] for row in rows})
    assert sum(entry["rows"] for entry in stats["by_suite"].values()) == len(rows)
    assert payload["metadata"]["checkpoint_sha256"]
    assert len(payload["rows"]) == len(rows)


def test_policy_beats_random_on_every_row():
    rows = _read_rows()
    wins = sum(float(row["gain_vs_rand"]) > 0 for row in rows)
    assert wins == len(rows)
