"""End-to-end checks: released checkpoint, CLI tools, and quick benchmark."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from workload_mapper.config import DEFAULT_CHECKPOINT, HOTSPOT_BIN, WORKLOAD_BANK
from workload_mapper.evaluate import infer_mapping, mapping_to_block_powers
from workload_mapper.model import load_policy
from workload_mapper.thermal import HotSpotSolver

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run_script(*args: str, timeout: float = 300.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_cli_lists_floorplans_and_checkpoints():
    result = run_script(str(SCRIPTS / "predict.py"), "--list-floorplans")
    assert result.returncode == 0, result.stderr
    assert "Style_1/fp_001" in result.stdout
    assert "Style_4/fp_010" in result.stdout
    assert sum(line.startswith("Style_") for line in result.stdout.splitlines()) == 23

    result = run_script(str(SCRIPTS / "predict.py"), "--list-checkpoints")
    assert result.returncode == 0, result.stderr
    assert "best_hotspot_mapper.pt" in result.stdout


def test_cli_requires_a_floorplan():
    result = run_script(str(SCRIPTS / "predict.py"))
    assert result.returncode == 2
    assert "--floorplan is required" in result.stderr


def test_cli_rejects_unknown_floorplan():
    result = run_script(
        str(SCRIPTS / "predict.py"), "--floorplan", "Style_9/fp_999"
    )
    assert result.returncode == 2
    assert "Unknown floorplan" in result.stderr


@pytest.mark.skipif(not DEFAULT_CHECKPOINT.is_file(), reason="no checkpoint")
def test_released_checkpoint_maps_a_floorplan(catalog, fake_solver):
    policy = load_policy(DEFAULT_CHECKPOINT, device="cpu")
    flp = catalog["Style_3/fp_001"]
    workloads = WORKLOAD_BANK[: flp.n_cores]
    mapping, t_max = infer_mapping(policy, flp, workloads, fake_solver, device="cpu")
    assert sorted(row[1] for row in mapping) == sorted(flp.core_names)
    assert np.isfinite(t_max)
    assert len(fake_solver.calls) == 1


@pytest.mark.skipif(
    not (DEFAULT_CHECKPOINT.is_file() and HOTSPOT_BIN.is_file()),
    reason="checkpoint or HotSpot missing",
)
def test_predict_cli_end_to_end(tmp_path):
    output = tmp_path / "mapping.json"
    result = run_script(
        str(SCRIPTS / "predict.py"),
        "--floorplan",
        "Style_1/fp_002",
        "--workloads",
        "random",
        "--seed",
        "3",
        "--json",
        str(output),
    )
    assert result.returncode == 0, result.stderr
    assert "HotSpot steady-state T_max" in result.stdout
    payload = json.loads(output.read_text())
    assert payload["floorplan"] == "Style_1/fp_002"
    assert len(payload["mapping"]) == 8
    assert len({entry["core"] for entry in payload["mapping"]}) == 8
    assert all(entry["core_type"] in {"P", "E"} for entry in payload["mapping"])


@pytest.mark.skipif(
    not (DEFAULT_CHECKPOINT.is_file() and HOTSPOT_BIN.is_file()),
    reason="checkpoint or HotSpot missing",
)
def test_evaluate_quick_writes_csv_and_json(tmp_path):
    csv_path = tmp_path / "quick.csv"
    json_path = tmp_path / "quick.json"
    result = run_script(
        str(SCRIPTS / "evaluate.py"),
        "--quick",
        "--out-csv",
        str(csv_path),
        "--out-json",
        str(json_path),
        timeout=600.0,
    )
    assert result.returncode == 0, result.stderr
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["flp"] == "Style_1/fp_001"
    payload = json.loads(json_path.read_text())
    assert payload["summary"]["rows"] == 1


@pytest.mark.skipif(not HOTSPOT_BIN.is_file(), reason="HotSpot missing")
def test_thermal_solver_on_catalog_floorplan(catalog):
    flp = catalog["Style_2/fp_004"]
    solver = HotSpotSolver(hotspot_bin=HOTSPOT_BIN)
    powers = {name: 1.0 for name in flp.core_names}
    t_max = solver.solve_mapping(flp, powers)
    assert 280.0 < t_max < 400.0
    assert mapping_to_block_powers(flp, []) == flp.fixed_blocks
