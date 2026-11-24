#!/usr/bin/env python3
"""Train the masked-PPO pointer policy.

The reported checkpoint was produced with the defaults below (200 updates,
512 steps per rollout).  Use ``--updates`` / ``--steps`` for a quick smoke run.

Examples
--------
    uv run python scripts/train.py --all
    uv run python scripts/train.py --floorplan Style_1/fp_001 --updates 5 --steps 64
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from workload_mapper.cli import (  # noqa: E402
    add_thermal_arguments,
    make_solver,
    print_floorplans,
)
from workload_mapper.config import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_TRAIN,
    PROJECT_ROOT,
    WORKLOAD_BANK,
)
from workload_mapper.env import CoreMappingEnv, Scenario, sample_workloads  # noqa: E402
from workload_mapper.evaluate import estimate_t_baseline  # noqa: E402
from workload_mapper.floorplan import discover_floorplans, resolve_floorplan  # noqa: E402
from workload_mapper.model import (  # noqa: E402
    PointerActorCritic,
    load_policy,
    resolve_device,
    save_policy,
)
from workload_mapper.ppo import train_masked_ppo  # noqa: E402
from workload_mapper.thermal import ThermalError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the thermal workload mapper.")
    parser.add_argument(
        "--floorplan",
        nargs="+",
        help="Training floorplans (catalog keys or paths). Default: all",
    )
    parser.add_argument("--all", action="store_true", help="Train on all 18 floorplans")
    parser.add_argument(
        "--baseline-samples",
        type=int,
        default=10,
        help="Random mappings used to estimate each floorplan's t_baseline",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Parallel HotSpot processes while estimating baselines",
    )
    parser.add_argument("--updates", type=int, default=DEFAULT_TRAIN["total_updates"])
    parser.add_argument("--steps", type=int, default=DEFAULT_TRAIN["steps_per_rollout"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAIN["epochs"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAIN["batch_size"])
    parser.add_argument("--lr", type=float, default=DEFAULT_TRAIN["lr"])
    parser.add_argument("--gamma", type=float, default=DEFAULT_TRAIN["gamma"])
    parser.add_argument("--gae-lambda", type=float, default=DEFAULT_TRAIN["gae_lambda"])
    parser.add_argument("--clip-eps", type=float, default=DEFAULT_TRAIN["clip_eps"])
    parser.add_argument("--vf-coef", type=float, default=DEFAULT_TRAIN["vf_coef"])
    parser.add_argument("--ent-coef", type=float, default=DEFAULT_TRAIN["ent_coef"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, ...")
    parser.add_argument(
        "--checkpoint-out",
        default=str(PROJECT_ROOT / "checkpoints" / "hotspot_mapper_policy.pt"),
        help="Final checkpoint path (default: %(default)s)",
    )
    parser.add_argument(
        "--best-checkpoint-out",
        default=str(DEFAULT_CHECKPOINT),
        help="Best-mean-T_max checkpoint path (default: %(default)s)",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Initialise the policy from an existing checkpoint (optimizer is reset)",
    )
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--list-floorplans", action="store_true", help="List catalog floorplans and exit"
    )
    add_thermal_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    catalog = discover_floorplans()
    if args.list_floorplans:
        print_floorplans(catalog)
        return 0

    if not args.floorplan and not args.all:
        args.all = True
    try:
        floorplans = (
            list(catalog.values())
            if args.all
            else [resolve_floorplan(spec, catalog=catalog) for spec in args.floorplan]
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    solver = make_solver(args)
    jobs = args.jobs or min(os.cpu_count() or 1, 16)
    rng = np.random.default_rng(args.seed)

    try:
        solver.check_available()
        scenarios = []
        for flp in floorplans:
            workloads = sample_workloads(WORKLOAD_BANK, flp.n_cores, rng=rng)
            t_baseline = estimate_t_baseline(
                flp,
                workloads,
                solver,
                n_samples=args.baseline_samples,
                seed=args.seed,
                jobs=jobs,
            )
            scenarios.append(
                Scenario(
                    flp=flp,
                    workload_powers=workloads,
                    t_baseline=t_baseline,
                    suite="train",
                    seed=args.seed,
                )
            )
            print(
                f"Prepared {flp.name:22s} N={flp.n_cores} "
                f"t_baseline={t_baseline:.3f} K"
            )
    except ThermalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    policy = PointerActorCritic()
    if args.resume:
        policy = load_policy(args.resume, device="cpu", policy=policy)
        print(f"Resumed policy weights from {args.resume}")

    env = CoreMappingEnv(scenarios, solver, seed=args.seed)
    n_max = max(scenario.flp.n_cores for scenario in scenarios)

    print(
        f"Training on {len(scenarios)} floorplans | N_max={n_max} | "
        f"updates={args.updates} steps={args.steps} device={args.device}"
    )
    start = time.perf_counter()
    history = train_masked_ppo(
        env=env,
        policy=policy,
        n_max=n_max,
        total_updates=args.updates,
        steps_per_rollout=args.steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        device=resolve_device(args.device),
        seed=args.seed,
        checkpoint_path=args.checkpoint_out,
        best_checkpoint_path=args.best_checkpoint_out,
        log_every=args.log_every,
    )
    save_policy(policy, args.checkpoint_out)

    elapsed = time.perf_counter() - start
    print(
        f"\nDone in {elapsed / 60:.1f} min | final checkpoint {args.checkpoint_out}"
    )
    if history["best_update_mean_t_max"] is not None:
        print(
            f"Best update mean T_max: {history['best_update_mean_t_max']:.3f} K "
            f"({args.best_checkpoint_out})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
