from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

from workload_mapper.floorplan import (
    discover_floorplans,
    parse_flp,
    resolve_floorplan,
)


def test_catalog_has_all_23_floorplans(catalog):
    assert len(catalog) == 23
    assert set(catalog) == {
        f"Style_{style}/fp_{idx:03d}"
        for style, count in ((1, 3), (2, 5), (3, 5), (4, 10))
        for idx in range(1, count + 1)
    }


@pytest.mark.parametrize("key", ["Style_1/fp_001", "Style_2/fp_005", "Style_4/fp_010"])
def test_every_floorplan_has_two_p_and_six_e_cores(catalog, key):
    flp = catalog[key]
    assert flp.n_cores == 8
    assert flp.n_p_cores == 2
    assert flp.n_e_cores == 6
    assert flp.core_xy_area.shape == (8, 3)
    assert flp.core_types.shape == (8,)
    assert flp.lcf_path is not None and flp.lcf_path.is_file()


def test_parse_style1_fp001(sample_floorplan):
    flp = sample_floorplan
    assert flp.core_names[:2] == ["Core_0_L0", "Core_1_L0"]
    assert list(flp.core_types) == [1, 1, 0, 0, 0, 0, 0, 0]

    # Coordinates and normalized areas must lie in [0, 1].
    assert np.all(flp.core_xy_area >= 0.0)
    assert np.all(flp.core_xy_area <= 1.0)
    assert np.isclose(flp.core_xy_area[:, 2].max(), 1.0)

    # FILL blocks are fixed (zero-power) and preserved in the file order.
    assert set(flp.fixed_blocks) == {"FILL_0_L0", "FILL_1_L0", "FILL_2_L0"}
    assert len(flp.all_blocks) == 11
    assert all(name in flp.all_blocks for name in flp.core_names)


def test_parse_matches_manual_geometry():
    flp = parse_flp(
        ROOT
        / "Sample_dataset/2D_floorplans/Style_1/fp_001/fp_001_layer_0.flp"
    )
    # Core_0 is a 4x4 mm block at (1 mm, 0); the chip spans x in [0, 9] mm
    # and y in [0, 10] mm (the FILL blocks extend beyond the cores).
    assert np.isclose(flp.core_xy_area[0, 0], 3.0 / 9.0)
    assert np.isclose(flp.core_xy_area[0, 1], 2.0 / 10.0)
    # P-core area is 16 mm^2, E-core area is 4 mm^2 -> 4x ratio.
    raw_area = flp.core_xy_area[:, 2]
    assert np.isclose(raw_area[0] / raw_area[2], 4.0)


def test_resolve_catalog_key_bare_name_and_path(catalog, sample_floorplan):
    by_key = resolve_floorplan("Style_1/fp_001", catalog=catalog)
    assert by_key.flp_path == sample_floorplan.flp_path

    by_path = resolve_floorplan(sample_floorplan.flp_path, catalog=catalog)
    assert by_path.n_cores == 8

    unique = resolve_floorplan("Style_4/fp_010", catalog=catalog)
    assert unique.name == "Style_4/fp_010"


def test_ambiguous_bare_name_is_rejected(catalog):
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_floorplan("fp_001", catalog=catalog)


def test_unknown_floorplan_is_rejected(catalog):
    with pytest.raises(ValueError, match="Unknown floorplan"):
        resolve_floorplan("Style_9/fp_999", catalog=catalog)


def test_missing_and_empty_files_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_flp(tmp_path / "missing.flp")

    empty = tmp_path / "empty.flp"
    empty.write_text("# only a comment\n")
    with pytest.raises(ValueError, match="No valid block lines"):
        parse_flp(empty)

    no_cores = tmp_path / "no_cores.flp"
    no_cores.write_text("FILL_0 0.001 0.001 0 0\n")
    with pytest.raises(ValueError, match="No cores matched"):
        parse_flp(no_cores)


def test_infer_lcf_from_layer_filename(catalog):
    flp = catalog["Style_3/fp_004"]
    assert flp.lcf_path is not None
    assert flp.lcf_path.name == "fp_004.lcf"


def test_summary_string(sample_floorplan):
    text = sample_floorplan.summary()
    assert "8 cores" in text
    assert "2P" in text and "6E" in text


def test_discover_is_sorted_and_deterministic():
    first = discover_floorplans()
    second = discover_floorplans()
    assert list(first) == list(second) == sorted(first)
