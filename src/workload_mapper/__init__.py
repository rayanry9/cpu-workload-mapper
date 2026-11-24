"""Thermal-aware workload-to-core mapping with reinforcement learning.

The package maps a set of workloads 1-to-1 onto heterogeneous P/E cores of a
HotSpot floorplan, using a set-transformer pointer policy trained with masked
PPO.  See ``README.md`` for the end-to-end usage.
"""

from .config import (
    CORE_DIM,
    DEFAULT_CHECKPOINT,
    GLOBAL_DIM,
    HOTSPOT_BIN,
    PROJECT_ROOT,
    SAMPLE_DATASET_DIR,
    T_AMB,
    WORKLOAD_BANK,
)
from .floorplan import Floorplan, discover_floorplans, parse_flp, resolve_floorplan
from .model import PointerActorCritic, load_policy
from .thermal import HotSpotSolver, ThermalSolver, run_hotspot_steady

__all__ = [
    "CORE_DIM",
    "DEFAULT_CHECKPOINT",
    "GLOBAL_DIM",
    "HOTSPOT_BIN",
    "PROJECT_ROOT",
    "SAMPLE_DATASET_DIR",
    "T_AMB",
    "WORKLOAD_BANK",
    "Floorplan",
    "discover_floorplans",
    "parse_flp",
    "resolve_floorplan",
    "PointerActorCritic",
    "load_policy",
    "HotSpotSolver",
    "ThermalSolver",
    "run_hotspot_steady",
]

__version__ = "0.2.0"
