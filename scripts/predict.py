#!/usr/bin/env python3
"""Run the trained policy on one floorplan and verify it with HotSpot.

Examples
--------
    uv run python scripts/predict.py --floorplan Style_3/fp_001
    uv run python scripts/predict.py \
        --floorplan Style_1/fp_002 --checkpoint checkpoints/best_hotspot_mapper.pt \
        --workloads random --seed 7 --json out/mapping.json
    uv run python scripts/predict.py --list-floorplans
"""

from __future__ import annotations

import argparse
import json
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
    print_mapping,
    resolve_workloads,
)
from workload_mapper.evaluate import infer_mapping  # noqa: E402
from workload_mapper.floorplan import discover_floorplans, resolve_floorplan  # noqa: E402
from workload_mapper.thermal import ThermalError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Map workloads on one floorplan with a trained checkpoint."
    )
    parser.add_argument(
        "--floorplan",
        help="Catalog key like Style_1/fp_001, bare fp_001, or a path to a .flp file",
    )
    parser.add_argument("--lcf", help="Optional .lcf layer file (normally inferred)")
    parser.add_argument(
        "--workloads",
        default="random",
        help="'random' or a .json/.npy/.csv file with N x [E_power, P_power] rows",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for random workloads")
    parser.add_argument("--json", dest="json_out", help="Write the mapping to a JSON file")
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

    if not args.floorplan:
        parser.error("--floorplan is required (or use --list-floorplans)")

    try:
        flp = resolve_floorplan(args.floorplan, catalog=catalog, lcf_path=args.lcf)
        workloads = resolve_workloads(flp, args.workloads, seed=args.seed)
        policy = load_policy_from_args(args)
        solver = make_solver(args)
        solver.check_available()
        mapping, t_max = infer_mapping(policy, flp, workloads, solver, device=args.device)
    except (FileNotFoundError, ValueError, ThermalError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print_mapping(flp, mapping, workloads, t_max)

    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "floorplan": flp.name,
            "flp_path": str(flp.flp_path),
            "lcf_path": str(flp.lcf_path) if flp.lcf_path else None,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "workloads": workloads.tolist(),
            "mapping": [
                {
                    "workload_idx": int(idx),
                    "core": core_name,
                    "core_type": core_type,
                    "power_w": round(float(power), 6),
                }
                for idx, core_name, core_type, power in mapping
            ],
            "t_max_k": round(float(t_max), 6),
        }
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
