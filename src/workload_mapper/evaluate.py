"""Policy inference, baselines, benchmark suites, and result I/O."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

from .config import PROJECT_ROOT, WORKLOAD_BANK
from .env import Scenario
from .floorplan import Floorplan
from .model import PointerActorCritic, resolve_device
from .thermal import ThermalSolver

SUITES = ("mixed", "skewed", "heavy_stress", "order_invariance")


# --------------------------------------------------------------------- helpers
def assignments_from_powers(
    flp: Floorplan,
    workload_indices: Sequence[int],
    core_indices: Sequence[int],
    workloads: np.ndarray,
) -> list[tuple[int, str, str, float]]:
    rows = []
    for workload_idx, core_idx in zip(workload_indices, core_indices):
        core_type = int(flp.core_types[core_idx])
        rows.append(
            (
                int(workload_idx),
                flp.core_names[core_idx],
                "P" if core_type == 1 else "E",
                float(workloads[workload_idx, core_type]),
            )
        )
    return rows


def mapping_to_block_powers(
    flp: Floorplan,
    mapping: Iterable[tuple[int, str, str, float]],
) -> dict[str, float]:
    block_powers = dict(flp.fixed_blocks)
    for _, core_name, _, power in mapping:
        block_powers[core_name] = float(power)
    return block_powers


def _core_state(
    flp: Floorplan,
    workloads: np.ndarray,
    step_idx: int,
    occupied: np.ndarray,
    assigned_power: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    core_feats = np.column_stack(
        [
            flp.core_xy_area,
            flp.core_types.astype(np.float32),
            assigned_power,
            occupied.astype(np.float32),
        ]
    ).astype(np.float32)

    if step_idx < flp.n_cores:
        current_e, current_p = workloads[step_idx]
        remaining_p = workloads[step_idx + 1 :, 1]
        rem_mean_p = float(np.mean(remaining_p)) if len(remaining_p) else 0.0
        rem_max_p = float(np.max(remaining_p)) if len(remaining_p) else 0.0
    else:
        current_e = current_p = rem_mean_p = rem_max_p = 0.0

    free = ~occupied
    free_e_frac = float(np.sum(free & (flp.core_types == 0))) / flp.n_cores
    free_p_frac = float(np.sum(free & (flp.core_types == 1))) / flp.n_cores
    global_feats = np.array(
        [current_e, current_p, rem_mean_p, rem_max_p, free_e_frac, free_p_frac],
        dtype=np.float32,
    )
    return core_feats, global_feats


@torch.no_grad()
def infer_mapping(
    policy: PointerActorCritic,
    flp: Floorplan,
    workloads: np.ndarray,
    solver: ThermalSolver,
    device: str | None = None,
) -> tuple[list[tuple[int, str, str, float]], float]:
    """Run the deterministic policy and verify the final mapping with HotSpot.

    Returns ``(mapping, t_max)`` where each mapping row is
    ``(workload_idx, core_name, "P"|"E", power_w)``.
    """
    workloads = np.asarray(workloads, dtype=np.float32)
    if workloads.shape != (flp.n_cores, 2):
        raise ValueError(
            f"{flp.name}: expected workloads shape {(flp.n_cores, 2)}, "
            f"got {workloads.shape}"
        )

    device = resolve_device(device)
    policy.to(device).eval()

    occupied = np.zeros(flp.n_cores, dtype=bool)
    assigned_power = np.zeros(flp.n_cores, dtype=np.float32)
    mapping: list[tuple[int, str, str, float]] = []

    for step_idx in range(flp.n_cores):
        core_feats, global_feats = _core_state(
            flp, workloads, step_idx, occupied, assigned_power
        )
        action_mask = ~occupied
        core_t = torch.as_tensor(core_feats, dtype=torch.float32, device=device).unsqueeze(0)
        global_t = torch.as_tensor(global_feats, dtype=torch.float32, device=device).unsqueeze(0)
        mask_t = torch.as_tensor(action_mask, dtype=torch.bool, device=device).unsqueeze(0)

        dist, _ = policy(core_t, global_t, mask_t)
        action = int(dist.probs.argmax(dim=-1).item())
        core_type = int(flp.core_types[action])

        occupied[action] = True
        assigned_power[action] = workloads[step_idx, core_type]
        mapping.append(
            (
                step_idx,
                flp.core_names[action],
                "P" if core_type == 1 else "E",
                float(assigned_power[action]),
            )
        )

    t_max = float(solver(flp, mapping_to_block_powers(flp, mapping)))
    return mapping, t_max


def random_mapping(
    flp: Floorplan,
    workloads: np.ndarray,
    rng: np.random.Generator,
) -> list[tuple[int, str, str, float]]:
    permutation = rng.permutation(flp.n_cores)
    return assignments_from_powers(
        flp,
        list(range(flp.n_cores)),
        [int(core) for core in permutation],
        workloads,
    )


def greedy_mapping(
    flp: Floorplan,
    workloads: np.ndarray,
) -> list[tuple[int, str, str, float]]:
    """Heuristic: place the workloads with the largest P-E gap on E-cores first."""
    e_cores = [idx for idx, t in enumerate(flp.core_types) if t == 0]
    p_cores = [idx for idx, t in enumerate(flp.core_types) if t == 1]
    order = np.argsort(-(workloads[:, 1] - workloads[:, 0]))
    core_indices = (e_cores + p_cores)[: flp.n_cores]
    return assignments_from_powers(
        flp,
        [int(i) for i in order],
        core_indices,
        workloads,
    )


def _solve_jobs(
    solver: ThermalSolver,
    flp: Floorplan,
    jobs: Sequence[dict[str, float]],
    jobs_count: int | None,
) -> list[float]:
    if len(jobs) == 1:
        return [float(solver(flp, jobs[0]))]
    with ThreadPoolExecutor(max_workers=jobs_count or os.cpu_count()) as pool:
        return list(pool.map(lambda bp: float(solver(flp, bp)), jobs))


def evaluate_baselines(
    flp: Floorplan,
    workloads: np.ndarray,
    solver: ThermalSolver,
    *,
    n_rand: int = 20,
    seed: int = 0,
    jobs: int | None = None,
) -> dict[str, float]:
    """Compute random-mapping statistics and the greedy heuristic temperature."""
    rng = np.random.default_rng(seed)
    random_jobs = [
        mapping_to_block_powers(flp, random_mapping(flp, workloads, rng))
        for _ in range(n_rand)
    ]
    random_temps = _solve_jobs(solver, flp, random_jobs, jobs)
    greedy_t = float(
        solver(flp, mapping_to_block_powers(flp, greedy_mapping(flp, workloads)))
    )
    return {
        "rand_mean": float(np.mean(random_temps)),
        "rand_min": float(np.min(random_temps)),
        "rand_std": float(np.std(random_temps)),
        "greedy": greedy_t,
    }


def estimate_t_baseline(
    flp: Floorplan,
    workloads: np.ndarray,
    solver: ThermalSolver,
    n_samples: int = 10,
    seed: int = 42,
    jobs: int | None = None,
) -> float:
    """Mean ``T_max`` over random valid mappings, used to normalize rewards."""
    rng = np.random.default_rng(seed)
    jobs_list = [
        mapping_to_block_powers(flp, random_mapping(flp, workloads, rng))
        for _ in range(n_samples)
    ]
    return float(np.mean(_solve_jobs(solver, flp, jobs_list, jobs)))


def generate_suite_workloads(
    flp: Floorplan,
    bank: np.ndarray,
    suite: str,
    n_seeds: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Create the workload sets for one benchmark suite."""
    bank = np.asarray(bank, dtype=np.float32)
    bank_sorted = bank[np.argsort(bank[:, 1])]
    n = flp.n_cores

    if suite == "mixed":
        return [
            bank[rng.choice(len(bank), size=n, replace=True)]
            for _ in range(n_seeds)
        ]

    if suite == "skewed":
        n_hot = max(2, n // 4)
        n_cool = n - n_hot
        cool_pool = bank_sorted[: len(bank_sorted) // 2]
        hot_pool = bank_sorted[-n_hot:]
        samples = []
        for _ in range(n_seeds):
            hot = hot_pool[rng.choice(len(hot_pool), size=n_hot, replace=True)]
            cool = cool_pool[rng.choice(len(cool_pool), size=n_cool, replace=True)]
            samples.append(np.vstack([hot, cool])[rng.permutation(n)])
        return samples

    if suite == "heavy_stress":
        heavy_pool = bank_sorted[len(bank_sorted) // 2 :]
        return [
            heavy_pool[rng.choice(len(heavy_pool), size=n, replace=True)]
            for _ in range(n_seeds)
        ]

    if suite == "order_invariance":
        base = bank[rng.choice(len(bank), size=n, replace=True)]
        return [base[rng.permutation(n)] for _ in range(n_seeds)]

    raise ValueError(f"Unknown suite {suite!r}; choose from {SUITES}")


def scenario_workloads(
    floorplans: Sequence[Floorplan],
    bank: np.ndarray = WORKLOAD_BANK,
    *,
    n_seeds: int = 5,
    seed: int = 123,
    suites: Sequence[str] = SUITES,
) -> dict[str, list[Scenario]]:
    """Build ``{floorplan_name: [Scenario, ...]}`` for benchmark runs."""
    rng = np.random.default_rng(seed)
    scenarios: dict[str, list[Scenario]] = {}
    for flp in floorplans:
        flp_scenarios: list[Scenario] = []
        for suite in suites:
            for idx, workloads in enumerate(
                generate_suite_workloads(flp, bank, suite, n_seeds, rng)
            ):
                flp_scenarios.append(
                    Scenario(
                        flp=flp,
                        workload_powers=workloads,
                        suite=suite,
                        seed=seed + idx,
                    )
                )
        scenarios[flp.name] = flp_scenarios
    return scenarios


def evaluate_floorplan(
    policy: PointerActorCritic,
    flp: Floorplan,
    solver: ThermalSolver,
    *,
    bank: np.ndarray = WORKLOAD_BANK,
    suites: Sequence[str] = SUITES,
    n_seeds: int = 5,
    n_rand: int = 20,
    seed: int = 123,
    device: str | None = None,
    jobs: int | None = None,
) -> list[dict]:
    """Evaluate one floorplan over the requested suites and seeds."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for suite in suites:
        workloads_list = generate_suite_workloads(flp, bank, suite, n_seeds, rng)
        rl_temps, rand_mean, rand_min, greedy, infer_ms = [], [], [], [], []

        for sample_idx, workloads in enumerate(workloads_list):
            start = time.perf_counter()
            _, t_rl = infer_mapping(policy, flp, workloads, solver, device=device)
            infer_ms.append((time.perf_counter() - start) * 1000.0)

            baseline = evaluate_baselines(
                flp,
                workloads,
                solver,
                n_rand=n_rand,
                seed=seed + sample_idx,
                jobs=jobs,
            )
            rl_temps.append(float(t_rl))
            rand_mean.append(baseline["rand_mean"])
            rand_min.append(baseline["rand_min"])
            greedy.append(baseline["greedy"])

        rows.append(
            {
                "flp": flp.name,
                "suite": suite,
                "cores": flp.n_cores,
                "rand_mean": float(np.mean(rand_mean)),
                "rand_min": float(np.mean(rand_min)),
                "greedy": float(np.mean(greedy)),
                "rl_mean": float(np.mean(rl_temps)),
                "rl_std": float(np.std(rl_temps)),
                "gain_vs_rand": float(np.mean(rand_mean) - np.mean(rl_temps)),
                "gain_vs_greedy": float(np.mean(greedy) - np.mean(rl_temps)),
                "infer_ms": float(np.mean(infer_ms)),
                "seeds": len(workloads_list),
            }
        )
    return rows


def summary(rows: Sequence[dict]) -> dict:
    """Aggregate benchmark rows for the report and console output."""
    if not rows:
        return {}

    def mean(key: str, subset: Sequence[dict] = rows) -> float:
        return float(np.mean([float(row[key]) for row in subset]))

    by_suite = {}
    for suite in SUITES:
        subset = [row for row in rows if row["suite"] == suite]
        if not subset:
            continue
        by_suite[suite] = {
            "rows": len(subset),
            "rand_mean": mean("rand_mean", subset),
            "greedy": mean("greedy", subset),
            "rl_mean": mean("rl_mean", subset),
            "gain_vs_rand": mean("gain_vs_rand", subset),
            "gain_vs_greedy": mean("gain_vs_greedy", subset),
            "wins_vs_rand": sum(row["gain_vs_rand"] > 0 for row in subset),
            "wins_vs_greedy": sum(row["gain_vs_greedy"] > 0 for row in subset),
            "infer_ms": mean("infer_ms", subset),
        }

    return {
        "rows": len(rows),
        "floorplans": len({row["flp"] for row in rows}),
        "rand_mean": mean("rand_mean"),
        "greedy": mean("greedy"),
        "rl_mean": mean("rl_mean"),
        "gain_vs_rand": mean("gain_vs_rand"),
        "gain_vs_greedy": mean("gain_vs_greedy"),
        "wins_vs_rand": sum(row["gain_vs_rand"] > 0 for row in rows),
        "wins_vs_greedy": sum(row["gain_vs_greedy"] > 0 for row in rows),
        "infer_ms": mean("infer_ms"),
        "by_suite": by_suite,
    }


def _sha256(path: str | Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def results_metadata(
    checkpoint: str | Path | None = None,
    *,
    seed: int = 123,
    n_seeds: int = 5,
    n_rand: int = 20,
) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_sha256": _sha256(checkpoint) if checkpoint else None,
        "seed": seed,
        "seeds_per_suite": n_seeds,
        "random_samples": n_rand,
        "workload_bank_size": int(len(WORKLOAD_BANK)),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "project_root": str(PROJECT_ROOT),
    }


def write_results(
    rows: Sequence[dict],
    *,
    csv_path: str | Path | None,
    json_path: str | Path | None = None,
    metadata: dict | None = None,
) -> None:
    if csv_path is not None:
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if json_path is not None:
        json_path = Path(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": metadata or results_metadata(),
            "summary": summary(rows),
            "rows": list(rows),
        }
        json_path.write_text(json.dumps(payload, indent=2) + "\n")


def format_summary(summary_dict: dict) -> str:
    if not summary_dict:
        return "No results."
    lines = [
        f"Rows: {summary_dict['rows']} | floorplans: {summary_dict['floorplans']}",
        f"Mean T_max: random {summary_dict['rand_mean']:.3f} K | "
        f"greedy {summary_dict['greedy']:.3f} K | "
        f"RL {summary_dict['rl_mean']:.3f} K",
        f"Gain vs random: {summary_dict['gain_vs_rand']:+.3f} K "
        f"({summary_dict['wins_vs_rand']}/{summary_dict['rows']} rows)",
        f"Gain vs greedy: {summary_dict['gain_vs_greedy']:+.3f} K "
        f"({summary_dict['wins_vs_greedy']}/{summary_dict['rows']} rows)",
        f"Mean inference: {summary_dict['infer_ms']:.1f} ms",
        "",
        f"{'suite':16s} {'rand':>8s} {'greedy':>8s} {'rl':>8s} "
        f"{'gain_r':>8s} {'gain_g':>8s} {'wins_g':>7s}",
    ]
    for suite, stats in summary_dict["by_suite"].items():
        lines.append(
            f"{suite:16s} {stats['rand_mean']:8.3f} {stats['greedy']:8.3f} "
            f"{stats['rl_mean']:8.3f} {stats['gain_vs_rand']:+8.3f} "
            f"{stats['gain_vs_greedy']:+8.3f} "
            f"{stats['wins_vs_greedy']:3d}/{stats['rows']:<3d}"
        )
    return "\n".join(lines)


def load_workloads(path: str | Path) -> np.ndarray:
    """Load an ``N x 2`` ``[E_power, P_power]`` table from JSON, NPY or CSV."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Workload file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        workloads = np.load(path)
    elif suffix == ".csv":
        workloads = np.loadtxt(path, delimiter=",", ndmin=2)
    elif suffix == ".json":
        payload = json.loads(path.read_text())
        if isinstance(payload, dict):
            payload = payload.get("workloads")
        if payload is None:
            raise ValueError(f"No 'workloads' entry in {path}")
        workloads = np.asarray(payload, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported workload file type: {path.suffix}")

    workloads = np.asarray(workloads, dtype=np.float32)
    if workloads.ndim != 2 or workloads.shape[1] != 2:
        raise ValueError(
            f"Expected an N x 2 [E_power, P_power] table in {path}, "
            f"got shape {workloads.shape}"
        )
    return workloads


__all__ = [
    "SUITES",
    "assignments_from_powers",
    "mapping_to_block_powers",
    "infer_mapping",
    "random_mapping",
    "greedy_mapping",
    "evaluate_baselines",
    "estimate_t_baseline",
    "generate_suite_workloads",
    "scenario_workloads",
    "evaluate_floorplan",
    "summary",
    "results_metadata",
    "write_results",
    "format_summary",
    "load_workloads",
]
