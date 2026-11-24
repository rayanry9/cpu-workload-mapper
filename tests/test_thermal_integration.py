from __future__ import annotations

import numpy as np
import pytest

from workload_mapper.config import HOTSPOT_BIN
from workload_mapper.thermal import HotSpotSolver, ThermalError, run_hotspot_steady

pytestmark = pytest.mark.skipif(
    not HOTSPOT_BIN.is_file(), reason="HotSpot binary not built"
)


def test_steady_state_solve_is_reproducible(sample_floorplan):
    block_powers = dict(sample_floorplan.fixed_blocks)
    block_powers.update({name: 1.0 for name in sample_floorplan.core_names})

    first = run_hotspot_steady(
        sample_floorplan.flp_path,
        block_powers,
        grid_layer_file=sample_floorplan.lcf_path,
        hotspot_bin=HOTSPOT_BIN,
    )
    second = run_hotspot_steady(
        sample_floorplan.flp_path,
        block_powers,
        grid_layer_file=sample_floorplan.lcf_path,
        hotspot_bin=HOTSPOT_BIN,
    )
    assert 280.0 < first < 400.0
    assert first == pytest.approx(second, abs=1e-6)


def test_higher_power_means_higher_temperature(sample_floorplan):
    low = dict(sample_floorplan.fixed_blocks)
    low.update({name: 1.0 for name in sample_floorplan.core_names})
    high = dict(low)
    for name in sample_floorplan.core_names[:2]:
        high[name] = 20.0

    t_low = run_hotspot_steady(
        sample_floorplan.flp_path, low, grid_layer_file=sample_floorplan.lcf_path
    )
    t_high = run_hotspot_steady(
        sample_floorplan.flp_path, high, grid_layer_file=sample_floorplan.lcf_path
    )
    assert t_high > t_low


def test_solver_wrapper_accepts_mapping(sample_floorplan):
    solver = HotSpotSolver(hotspot_bin=HOTSPOT_BIN)
    powers = {name: 1.0 for name in sample_floorplan.core_names}
    direct = run_hotspot_steady(
        sample_floorplan.flp_path,
        {**sample_floorplan.fixed_blocks, **powers},
        grid_layer_file=sample_floorplan.lcf_path,
    )
    assert solver.solve_mapping(sample_floorplan, powers) == pytest.approx(
        direct, abs=1e-6
    )


def test_invalid_inputs_raise_before_running(sample_floorplan, tmp_path):
    with pytest.raises(ThermalError, match="Invalid power"):
        run_hotspot_steady(
            sample_floorplan.flp_path,
            {sample_floorplan.core_names[0]: -1.0},
            grid_layer_file=sample_floorplan.lcf_path,
        )
    with pytest.raises(ThermalError, match="Layer configuration not found"):
        run_hotspot_steady(
            sample_floorplan.flp_path,
            {sample_floorplan.core_names[0]: 1.0},
            grid_layer_file=tmp_path / "missing.lcf",
        )
    with pytest.raises(ThermalError, match="binary not found"):
        run_hotspot_steady(
            sample_floorplan.flp_path,
            {sample_floorplan.core_names[0]: 1.0},
            grid_layer_file=sample_floorplan.lcf_path,
            hotspot_bin=tmp_path / "missing-hotspot",
        )


def test_missing_hotspot_binary_is_reported(sample_floorplan, tmp_path):
    with pytest.raises(ThermalError, match="HotSpot binary not found"):
        HotSpotSolver(hotspot_bin=tmp_path / "missing").check_available()
