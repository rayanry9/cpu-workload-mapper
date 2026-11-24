"""Shared helpers for the command line tools in ``scripts/``."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import DEFAULT_CHECKPOINT, HOTSPOT_BIN, SAMPLE_DATASET_DIR, WORKLOAD_BANK
from .evaluate import load_workloads
from .floorplan import Floorplan, discover_floorplans, resolve_floorplan
from .model import list_checkpoints, load_policy
from .thermal import HotSpotSolver


def add_thermal_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hotspot-bin",
        default=str(HOTSPOT_BIN),
        help="Path to the HotSpot executable (default: %(default)s)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional HotSpot .config file passed with -c",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Directory for temporary HotSpot files (default: /dev/shm)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Per-solve HotSpot timeout in seconds (default: %(default)s)",
    )


def add_policy_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Policy checkpoint to load (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device: auto, cpu, cuda, ... (default: %(default)s)",
    )


def make_solver(args: argparse.Namespace) -> HotSpotSolver:
    return HotSpotSolver(
        hotspot_bin=args.hotspot_bin,
        config_path=args.config,
        work_dir=args.work_dir,
        timeout=args.timeout,
    )


def load_policy_from_args(args: argparse.Namespace):
    return load_policy(args.checkpoint, device=args.device)


def load_catalog(list_only: bool = False) -> dict[str, Floorplan]:
    catalog = discover_floorplans(SAMPLE_DATASET_DIR)
    if list_only:
        print_floorplans(catalog)
    return catalog


def print_floorplans(catalog: dict[str, Floorplan]) -> None:
    print(f"{'floorplan':24s} {'cores':>5s} {'P':>3s} {'E':>3s}  path")
    for key, flp in catalog.items():
        print(
            f"{key:24s} {flp.n_cores:5d} {flp.n_p_cores:3d} "
            f"{flp.n_e_cores:3d}  {flp.flp_path}"
        )


def print_checkpoints() -> None:
    checkpoints = list_checkpoints(Path(DEFAULT_CHECKPOINT).parent)
    if not checkpoints:
        print("No checkpoints found in checkpoints/.")
        return
    print("checkpoints/:")
    for checkpoint in checkpoints:
        print(f"  {checkpoint}")


def resolve_workloads(
    flp: Floorplan,
    spec: str,
    seed: int = 0,
    bank: np.ndarray = WORKLOAD_BANK,
) -> np.ndarray:
    """Resolve ``--workloads`` (``random`` or a JSON/NPY/CSV path)."""
    if spec == "random":
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(bank), size=flp.n_cores, replace=True)
        return np.asarray(bank[indices], dtype=np.float32)

    workloads = load_workloads(spec)
    if workloads.shape != (flp.n_cores, 2):
        raise ValueError(
            f"{flp.name} needs {flp.n_cores} workload rows, but {spec} "
            f"contains {workloads.shape[0]}"
        )
    return workloads


def print_mapping(
    flp: Floorplan,
    mapping,
    workloads: np.ndarray,
    t_max: float,
) -> None:
    print(f"Floorplan: {flp.name} ({flp.n_cores} cores)")
    print(f"{'wl':>3s} {'E_power':>8s} {'P_power':>8s}  "
          f"{'core':12s} {'type':>4s} {'power':>8s}")
    for workload_idx, core_name, core_type, power in mapping:
        e_power, p_power = workloads[workload_idx]
        print(
            f"{workload_idx:3d} {e_power:8.3f} {p_power:8.3f}  "
            f"{core_name:12s} {core_type:>4s} {power:8.3f}"
        )
    print(f"HotSpot steady-state T_max: {t_max:.3f} K ({t_max - 273.15:.2f} C)")


__all__ = [
    "add_thermal_arguments",
    "add_policy_arguments",
    "make_solver",
    "load_policy_from_args",
    "load_catalog",
    "print_floorplans",
    "print_checkpoints",
    "resolve_workloads",
    "print_mapping",
]
