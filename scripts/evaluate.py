#!/usr/bin/env python3
"""Benchmark a checkpoint against random and greedy mappings.

Examples
--------
    # One floorplan, all suites
    uv run python scripts/evaluate.py --floorplan Style_1/fp_002

    # Selected suites, 3 seeds, 10 random samples
    uv run python scripts/evaluate.py --floorplan Style_2/fp_003 \
        --suite mixed heavy_stress --seeds 3 --n-rand 10

    # Full benchmark used in the report (18 floorplans x 4 suites x 5 seeds)
    uv run python scripts/evaluate.py --all

    # Fast smoke run
    uv run python scripts/evaluate.py --quick
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from workload_mapper.cli import (  # noqa: E402
    add_policy_arguments,
    add_thermal_arguments,
    load_policy_from_args,
    make_solver,
    print_checkpoints,
    print_floorplans,
)
from workload_mapper.config import DEFAULT_RESULTS_DIR, PROJECT_ROOT  # noqa: E402
from workload_mapper.evaluate import (  # noqa: E402
    SUITES,
    evaluate_floorplan,
    format_summary,
    results_metadata,
    summary,
    write_results,
)
from workload_mapper.floorplan import discover_floorplans, resolve_floorplan  # noqa: E402
from workload_mapper.thermal import ThermalError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a policy checkpoint on selected floorplans."
    )
    parser.add_argument(
        "--floorplan",
        nargs="+",
        help="One or more catalog keys / paths (e.g. Style_1/fp_002 fp_003)",
    )
    parser.add_argument("--all", action="store_true", help="Evaluate all 18 sample floorplans")
    parser.add_argument(
        "--suite",
        nargs="+",
        choices=SUITES,
        default=list(SUITES),
        help="Benchmark suites to run (default: all)",
    )
    parser.add_argument("--seeds", type=int, default=5, help="Workloads per suite")
    parser.add_argument(
        "--n-rand", type=int, default=20, help="Random mappings per workload"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Parallel HotSpot processes for random baselines (default: CPU count)",
    )
    parser.add_argument("--seed", type=int, default=123, help="Benchmark RNG seed")
    parser.add_argument(
        "--out-csv",
        default=str(DEFAULT_RESULTS_DIR / "all_test_results.csv"),
        help="CSV output path (default: %(default)s)",
    )
    parser.add_argument(
        "--out-json",
        default=str(DEFAULT_RESULTS_DIR / "summary.json"),
        help="JSON output path (default: %(default)s)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke run: Style_1/fp_001, mixed suite, 1 seed, 5 random samples",
    )
    parser.add_argument(
        "--list-floorplans", action="store_true", help="List catalog floorplans and exit"
    )
    parser.add_argument(
        "--list-checkpoints", action="store_true", help="List checkpoints and exit"
    )
    add_policy_arguments(parser)
    add_thermal_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_checkpoints:
        print_checkpoints()
        return 0

    catalog = discover_floorplans()
    if args.list_floorplans:
        print_floorplans(catalog)
        return 0

    if args.quick:
        if not args.floorplan and not args.all:
            args.floorplan = ["Style_1/fp_001"]
            args.all = False
        args.seeds = 1
        args.n_rand = 5
        if args.suite == list(SUITES):
            args.suite = ["mixed"]
        if args.out_csv == str(DEFAULT_RESULTS_DIR / "all_test_results.csv"):
            args.out_csv = str(DEFAULT_RESULTS_DIR / "quick_results.csv")
        if args.out_json == str(DEFAULT_RESULTS_DIR / "summary.json"):
            args.out_json = str(DEFAULT_RESULTS_DIR / "quick_summary.json")

    if not args.floorplan and not args.all:
        parser.error("choose --floorplan ... or --all (or use --quick)")
    if args.jobs is None:
        args.jobs = min(os.cpu_count() or 1, 16)

    try:
        floorplans = (
            list(catalog.values())
            if args.all
            else [
                resolve_floorplan(spec, catalog=catalog) for spec in args.floorplan
            ]
        )
        policy = load_policy_from_args(args)
        solver = make_solver(args)
        solver.check_available()

        rows: list[dict] = []
        for flp in floorplans:
            flp_rows = evaluate_floorplan(
                policy,
                flp,
                solver,
                suites=args.suite,
                n_seeds=args.seeds,
                n_rand=args.n_rand,
                seed=args.seed,
                device=args.device,
                jobs=args.jobs,
            )
            rows.extend(flp_rows)
            for row in flp_rows:
                print(
                    f"{row['flp']:22s} | {row['suite']:16s} | "
                    f"Rand={row['rand_mean']:.2f} K | Greedy={row['greedy']:.2f} K | "
                    f"RL={row['rl_mean']:.2f}+-{row['rl_std']:.2f} K | "
                    f"Gain(Rand)={row['gain_vs_rand']:+.2f} K | "
                    f"Gain(Greedy)={row['gain_vs_greedy']:+.2f} K"
                )
    except (FileNotFoundError, ValueError, ThermalError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    metadata = results_metadata(
        args.checkpoint, seed=args.seed, n_seeds=args.seeds, n_rand=args.n_rand
    )
    metadata["suites"] = args.suite
    metadata["floorplans"] = [flp.name for flp in floorplans]
    write_results(rows, csv_path=args.out_csv, json_path=args.out_json, metadata=metadata)

    print()
    print(format_summary(summary(rows)))
    print(f"\nSaved CSV to {Path(args.out_csv).resolve()}")
    print(f"Saved JSON to {Path(args.out_json).resolve()}")
    print(f"Project root: {PROJECT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
