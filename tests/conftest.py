"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from workload_mapper.config import HOTSPOT_BIN, SAMPLE_DATASET_DIR  # noqa: E402
from workload_mapper.env import Scenario  # noqa: E402
from workload_mapper.floorplan import Floorplan, discover_floorplans  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def catalog() -> dict[str, Floorplan]:
    return discover_floorplans(SAMPLE_DATASET_DIR)


@pytest.fixture(scope="session")
def sample_floorplan(catalog) -> Floorplan:
    return catalog["Style_1/fp_001"]


@pytest.fixture(scope="session")
def hotspot_available() -> bool:
    return HOTSPOT_BIN.is_file()


class FakeSolver:
    """Deterministic stand-in for HotSpot used by fast unit tests."""

    def __init__(self, base: float = 330.0, scale: float = 0.01) -> None:
        self.base = base
        self.scale = scale
        self.calls: list[tuple[str, dict[str, float]]] = []

    def __call__(self, flp: Floorplan, block_powers) -> float:
        self.calls.append((flp.name, dict(block_powers)))
        return self.base + self.scale * float(sum(block_powers.values()))


@pytest.fixture
def fake_solver() -> FakeSolver:
    return FakeSolver()


def make_synthetic_floorplan() -> Floorplan:
    core_names = ["Core_0_L0", "Core_1_L0", "Core_2_L0", "Core_3_L0"]
    return Floorplan(
        name="Synthetic/fp_001",
        flp_path=Path("synthetic_layer_0.flp"),
        lcf_path=Path("synthetic.lcf"),
        core_names=core_names,
        core_xy_area=np.array(
            [
                [0.1, 0.1, 1.0],
                [0.4, 0.1, 1.0],
                [0.7, 0.1, 0.5],
                [0.9, 0.1, 0.5],
            ],
            dtype=np.float32,
        ),
        core_types=np.array([1, 1, 0, 0], dtype=np.int32),
        fixed_blocks={"FILL_0": 0.0},
        all_blocks=core_names + ["FILL_0"],
    )


@pytest.fixture
def synthetic_floorplan() -> Floorplan:
    return make_synthetic_floorplan()


@pytest.fixture
def synthetic_scenario(synthetic_floorplan) -> Scenario:
    workloads = np.array(
        [
            [0.5, 2.0],
            [1.0, 4.0],
            [2.0, 8.0],
            [3.0, 12.0],
        ],
        dtype=np.float32,
    )
    return Scenario(
        flp=synthetic_floorplan,
        workload_powers=workloads,
        t_baseline=332.0,
        suite="unit-test",
    )
