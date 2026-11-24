"""Floorplan (``.flp``) parsing and sample-dataset discovery."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .config import E_CORE_PREFIXES, P_CORE_PREFIXES, SAMPLE_DATASET_DIR


@dataclass
class Floorplan:
    """Parsed HotSpot floorplan with normalized core geometry.

    Attributes
    ----------
    name:
        Human readable identifier (``Style_1/fp_001`` for catalog entries).
    flp_path:
        Path to the ``.flp`` file that was parsed.
    lcf_path:
        Path to the matching ``.lcf`` layer configuration, if known.
    core_names:
        Block names of the cores, in file order.
    core_xy_area:
        ``(N, 3)`` array of ``[norm_cx, norm_cy, norm_area]`` in ``[0, 1]``.
    core_types:
        ``(N,)`` array, ``1`` = P-core, ``0`` = E-core.
    fixed_blocks:
        Non-core blocks (fillers, tim, ...) mapped to background power in W.
    all_blocks:
        Every block name in file order (cores and fixed blocks).
    """

    name: str
    flp_path: Path
    lcf_path: Path | None
    core_names: list[str]
    core_xy_area: np.ndarray
    core_types: np.ndarray
    fixed_blocks: dict[str, float] = field(default_factory=dict)
    all_blocks: list[str] = field(default_factory=list)

    @property
    def n_cores(self) -> int:
        return len(self.core_names)

    @property
    def n_p_cores(self) -> int:
        return int(np.sum(self.core_types == 1))

    @property
    def n_e_cores(self) -> int:
        return int(np.sum(self.core_types == 0))

    def with_lcf(self, lcf_path: str | Path) -> "Floorplan":
        return replace(self, lcf_path=Path(lcf_path))

    def summary(self) -> str:
        return (
            f"{self.name}: {self.n_cores} cores "
            f"({self.n_p_cores}P / {self.n_e_cores}E), "
            f"{len(self.fixed_blocks)} fixed blocks"
        )


def parse_flp(
    flp_path: str | Path,
    p_prefixes: Iterable[str] = P_CORE_PREFIXES,
    e_prefixes: Iterable[str] = E_CORE_PREFIXES,
    default_fixed_power: Mapping[str, float] | None = None,
    name: str | None = None,
    lcf_path: str | Path | None = None,
) -> Floorplan:
    """Parse a HotSpot 7.0 ``.flp`` file.

    Block lines have the format ``name width height left-x bottom-y`` (metres);
    lines beginning with ``#`` are comments.  Core centre coordinates are
    normalized to the chip bounding box and core areas are normalized by the
    largest core so every geometric feature lies in ``[0, 1]``.

    Raises
    ------
    FileNotFoundError
        If ``flp_path`` does not exist.
    ValueError
        If no blocks or no cores can be parsed.
    """
    flp_path = Path(flp_path)
    if not flp_path.is_file():
        raise FileNotFoundError(f"Floorplan not found: {flp_path}")

    fixed_power = dict(default_fixed_power or {})
    p_prefixes = tuple(prefix.lower() for prefix in p_prefixes)
    e_prefixes = tuple(prefix.lower() for prefix in e_prefixes)

    blocks: list[tuple[str, float, float, float, float]] = []
    for raw in flp_path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            width, height, left, bottom = map(float, parts[1:5])
        except ValueError:
            continue
        blocks.append((parts[0], width, height, left, bottom))

    if not blocks:
        raise ValueError(f"No valid block lines found in {flp_path}")

    min_x = min(x for _, _, _, x, _ in blocks)
    min_y = min(y for _, _, _, _, y in blocks)
    max_x = max(x + w for _, w, _, x, _ in blocks)
    max_y = max(y + h for _, _, h, x, y in blocks)
    chip_w = max(max_x - min_x, 1e-12)
    chip_h = max(max_y - min_y, 1e-12)

    core_names: list[str] = []
    core_geom: list[list[float]] = []
    core_types: list[int] = []
    fixed_blocks: dict[str, float] = {}

    for block_name, width, height, left, bottom in blocks:
        lname = block_name.lower()
        if any(lname.startswith(prefix) for prefix in p_prefixes):
            core_type = 1
        elif any(lname.startswith(prefix) for prefix in e_prefixes):
            core_type = 0
        else:
            fixed_blocks[block_name] = float(fixed_power.get(block_name, 0.0))
            continue

        cx = (left + 0.5 * width - min_x) / chip_w
        cy = (bottom + 0.5 * height - min_y) / chip_h
        core_names.append(block_name)
        core_geom.append([cx, cy, width * height])
        core_types.append(core_type)

    if not core_names:
        raise ValueError(
            f"No cores matched p_prefixes={p_prefixes} or "
            f"e_prefixes={e_prefixes} in {flp_path}"
        )

    core_xy_area = np.asarray(core_geom, dtype=np.float32)
    core_xy_area[:, 2] /= max(float(core_xy_area[:, 2].max()), 1e-12)

    return Floorplan(
        name=name or flp_path.stem,
        flp_path=flp_path,
        lcf_path=Path(lcf_path) if lcf_path is not None else None,
        core_names=core_names,
        core_xy_area=core_xy_area,
        core_types=np.asarray(core_types, dtype=np.int32),
        fixed_blocks=fixed_blocks,
        all_blocks=[block[0] for block in blocks],
    )


def _infer_lcf(flp_path: Path) -> Path | None:
    """Infer ``fp_001.lcf`` from ``fp_001_layer_0.flp`` in the same folder."""
    stem = flp_path.stem
    if "_layer_" in stem:
        candidate = flp_path.with_name(stem.split("_layer_", 1)[0] + ".lcf")
        if candidate.is_file():
            return candidate
    candidate = flp_path.with_suffix(".lcf")
    if candidate.is_file():
        return candidate
    matches = sorted(flp_path.parent.glob("*.lcf"))
    return matches[0] if len(matches) == 1 else None


def discover_floorplans(
    root: str | Path = SAMPLE_DATASET_DIR,
    include_3d: bool = False,
) -> dict[str, Floorplan]:
    """Load every sample 2D floorplan, keyed by ``Style_X/fp_00Y``.

    The sample dataset is small (18 floorplans), so everything is parsed
    eagerly.  Keys are sorted for deterministic output.
    """
    root = Path(root)
    style_root = root / "2D_floorplans"
    if not style_root.is_dir():
        raise FileNotFoundError(f"Sample dataset not found: {style_root}")

    catalog: dict[str, Floorplan] = {}
    for flp_file in sorted(style_root.glob("*/fp_*/*_layer_0.flp")):
        key = f"{flp_file.parent.parent.name}/{flp_file.parent.name}"
        catalog[key] = parse_flp(
            flp_file,
            name=key,
            lcf_path=_infer_lcf(flp_file),
        )

    if include_3d:
        for flp_file in sorted((root / "3D_floorplans").glob("*/*/fp_*_layer_0.flp")):
            key = f"3D/{flp_file.parent.parent.name}/{flp_file.parent.name}"
            catalog[key] = parse_flp(
                flp_file,
                name=key,
                lcf_path=_infer_lcf(flp_file),
            )

    if not catalog:
        raise FileNotFoundError(f"No floorplans found under {style_root}")
    return catalog


def resolve_floorplan(
    spec: str | Path,
    catalog: Mapping[str, Floorplan] | None = None,
    lcf_path: str | Path | None = None,
) -> Floorplan:
    """Resolve a user supplied floorplan reference.

    Accepted forms:

    * catalog key: ``Style_3/fp_001``
    * bare folder name: ``fp_001`` (must be unique across styles)
    * a filesystem path to a ``.flp`` file
    """
    if catalog is None:
        catalog = discover_floorplans()

    spec_str = str(spec)
    candidate = Path(spec_str).expanduser()

    # A real file path always wins (allows testing custom floorplans).
    if candidate.is_file() and candidate.suffix.lower() == ".flp":
        flp = parse_flp(candidate, lcf_path=lcf_path or _infer_lcf(candidate))
        if lcf_path is not None:
            flp = flp.with_lcf(lcf_path)
        return flp

    if spec_str in catalog:
        flp = catalog[spec_str]
        return flp.with_lcf(lcf_path) if lcf_path is not None else flp

    matches = [key for key in catalog if key == spec_str or key.endswith("/" + spec_str)]
    if len(matches) == 1:
        flp = catalog[matches[0]]
        return flp.with_lcf(lcf_path) if lcf_path is not None else flp
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous floorplan {spec_str!r}; matches: {', '.join(sorted(matches))}"
        )
    raise ValueError(
        f"Unknown floorplan {spec_str!r}. Use --list-floorplans to see the catalog."
    )
