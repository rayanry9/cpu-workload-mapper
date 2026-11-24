from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from workload_mapper.config import WORKLOAD_BANK
from workload_mapper.evaluate import (
    SUITES,
    evaluate_baselines,
    evaluate_floorplan,
    format_summary,
    generate_suite_workloads,
    greedy_mapping,
    infer_mapping,
    load_workloads,
    mapping_to_block_powers,
    random_mapping,
    results_metadata,
    summary,
    write_results,
)
from workload_mapper.model import PointerActorCritic


def _check_permutation(flp, workloads, mapping):
    assert len(mapping) == flp.n_cores
    assert sorted(row[1] for row in mapping) == sorted(flp.core_names)
    assert sorted(row[0] for row in mapping) == list(range(flp.n_cores))
    for workload_idx, core_name, core_type, power in mapping:
        core_idx = flp.core_names.index(core_name)
        expected_type = "P" if flp.core_types[core_idx] == 1 else "E"
        assert core_type == expected_type
        expected_power = workloads[workload_idx, flp.core_types[core_idx]]
        assert np.isclose(power, expected_power)


def test_random_mapping_is_valid_permutation(sample_floorplan):
    workloads = WORKLOAD_BANK[: sample_floorplan.n_cores]
    rng = np.random.default_rng(0)
    mapping = random_mapping(sample_floorplan, workloads, rng)
    _check_permutation(sample_floorplan, workloads, mapping)


def test_greedy_mapping_is_valid_and_deterministic(sample_floorplan):
    workloads = WORKLOAD_BANK[: sample_floorplan.n_cores]
    first = greedy_mapping(sample_floorplan, workloads)
    second = greedy_mapping(sample_floorplan, workloads)
    assert first == second
    _check_permutation(sample_floorplan, workloads, first)


def test_block_powers_include_fixed_blocks(sample_floorplan):
    workloads = WORKLOAD_BANK[: sample_floorplan.n_cores]
    mapping = greedy_mapping(sample_floorplan, workloads)
    block_powers = mapping_to_block_powers(sample_floorplan, mapping)
    assert set(block_powers) == set(sample_floorplan.core_names) | set(
        sample_floorplan.fixed_blocks
    )
    assert all(power == 0.0 for power in sample_floorplan.fixed_blocks.values())


def test_evaluate_baselines_calls_solver(sample_floorplan, fake_solver):
    workloads = WORKLOAD_BANK[: sample_floorplan.n_cores]
    result = evaluate_baselines(
        sample_floorplan, workloads, fake_solver, n_rand=5, seed=1, jobs=2
    )
    assert len(fake_solver.calls) == 6  # 5 random + 1 greedy
    assert result["rand_min"] <= result["rand_mean"]
    assert result["rand_std"] >= 0.0
    assert np.isfinite(result["greedy"])


def test_infer_mapping_returns_valid_permutation(sample_floorplan, fake_solver):
    policy = PointerActorCritic(d_model=32, nhead=4, num_layers=1)
    workloads = WORKLOAD_BANK[: sample_floorplan.n_cores]
    mapping, t_max = infer_mapping(
        policy, sample_floorplan, workloads, fake_solver, device="cpu"
    )
    _check_permutation(sample_floorplan, workloads, mapping)
    expected = fake_solver(
        sample_floorplan, mapping_to_block_powers(sample_floorplan, mapping)
    )
    # The second call is cheap and deterministic; t_max must be that value.
    assert np.isclose(t_max, expected)


def test_infer_mapping_rejects_wrong_workload_count(sample_floorplan, fake_solver):
    policy = PointerActorCritic(d_model=16, nhead=2, num_layers=1)
    with pytest.raises(ValueError, match="expected workloads shape"):
        infer_mapping(policy, sample_floorplan, np.zeros((3, 2)), fake_solver)


@pytest.mark.parametrize("suite", SUITES)
def test_generate_suite_workloads_shapes(sample_floorplan, suite):
    rng = np.random.default_rng(0)
    samples = generate_suite_workloads(sample_floorplan, WORKLOAD_BANK, suite, 3, rng)
    assert len(samples) == 3
    for workloads in samples:
        assert workloads.shape == (sample_floorplan.n_cores, 2)
        assert np.all(workloads >= 0)


def test_order_invariance_suite_reuses_the_same_multiset(sample_floorplan):
    rng = np.random.default_rng(0)
    samples = generate_suite_workloads(
        sample_floorplan, WORKLOAD_BANK, "order_invariance", 4, rng
    )
    reference = sorted(map(tuple, samples[0]))
    assert all(sorted(map(tuple, sample)) == reference for sample in samples)


def test_evaluate_floorplan_and_summary(sample_floorplan, fake_solver):
    policy = PointerActorCritic(d_model=16, nhead=2, num_layers=1)
    rows = evaluate_floorplan(
        policy,
        sample_floorplan,
        fake_solver,
        suites=["mixed", "heavy_stress"],
        n_seeds=1,
        n_rand=3,
        seed=0,
        jobs=2,
    )
    assert len(rows) == 2
    required = {
        "flp",
        "suite",
        "cores",
        "rand_mean",
        "greedy",
        "rl_mean",
        "rl_std",
        "gain_vs_rand",
        "gain_vs_greedy",
        "infer_ms",
        "seeds",
    }
    assert required <= set(rows[0])
    assert rows[0]["flp"] == sample_floorplan.name

    stats = summary(rows)
    assert stats["rows"] == 2
    assert stats["floorplans"] == 1
    assert set(stats["by_suite"]) == {"mixed", "heavy_stress"}
    text = format_summary(stats)
    assert "Gain vs random" in text


def test_write_results_roundtrip(tmp_path, sample_floorplan, fake_solver):
    policy = PointerActorCritic(d_model=16, nhead=2, num_layers=1)
    rows = evaluate_floorplan(
        policy,
        sample_floorplan,
        fake_solver,
        suites=["mixed"],
        n_seeds=1,
        n_rand=2,
        seed=0,
        jobs=1,
    )
    csv_path = tmp_path / "results.csv"
    json_path = tmp_path / "summary.json"
    write_results(
        rows,
        csv_path=csv_path,
        json_path=json_path,
        metadata=results_metadata(None, seed=0, n_seeds=1, n_rand=2),
    )

    with csv_path.open() as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 1
    payload = json.loads(json_path.read_text())
    assert payload["summary"]["rows"] == 1
    assert payload["metadata"]["workload_bank_size"] == len(WORKLOAD_BANK)


def test_load_workloads_formats(tmp_path):
    workloads = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    npy = tmp_path / "wl.npy"
    np.save(npy, workloads)
    assert np.allclose(load_workloads(npy), workloads)

    json_path = tmp_path / "wl.json"
    json_path.write_text(json.dumps({"workloads": workloads.tolist()}))
    assert np.allclose(load_workloads(json_path), workloads)

    csv_path = tmp_path / "wl.csv"
    np.savetxt(csv_path, workloads, delimiter=",")
    assert np.allclose(load_workloads(csv_path), workloads)

    with pytest.raises(ValueError, match="Unsupported"):
        bad = tmp_path / "wl.txt"
        bad.write_text("x")
        load_workloads(bad)

    with pytest.raises(ValueError, match="N x 2"):
        bad_json = tmp_path / "bad.json"
        bad_json.write_text("[[1, 2, 3]]")
        load_workloads(bad_json)
