"""HotSpot 7.0 steady-state runner.

The runner writes a one-row power trace, invokes HotSpot in grid mode inside
the floorplan directory, and returns the peak steady-state temperature.  All
temporary files live in a RAM disk by default to keep the many small
subprocess runs fast.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Protocol, runtime_checkable

from .config import HOTSPOT_BIN
from .floorplan import Floorplan


class ThermalError(RuntimeError):
    """Raised when HotSpot cannot produce a valid steady-state result."""


@runtime_checkable
class ThermalSolver(Protocol):
    """Anything that maps a floorplan + per-block powers to ``T_max`` in K."""

    def __call__(self, flp: Floorplan, block_powers: Mapping[str, float]) -> float:
        ...


def _temp_parent(work_dir: str | Path | None) -> str:
    if work_dir is not None:
        candidate = Path(work_dir)
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return str(candidate)
        except OSError:
            pass
    shm = Path("/dev/shm")
    return str(shm) if shm.is_dir() else tempfile.gettempdir()


def _parse_steady_file(path: Path) -> list[float]:
    temps: list[float] = []
    with path.open() as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) == 2:
                try:
                    temps.append(float(parts[1]))
                except ValueError:
                    continue
    return temps


def run_hotspot_steady(
    flp_path: str | Path,
    block_powers: Mapping[str, float],
    *,
    grid_layer_file: str | Path,
    hotspot_bin: str | Path = HOTSPOT_BIN,
    config_path: str | Path | None = None,
    work_dir: str | Path | None = None,
    timeout: float = 300.0,
) -> float:
    """Run HotSpot in steady-state grid mode and return ``T_max`` in Kelvin.

    Parameters
    ----------
    flp_path:
        Floorplan of the power-dissipating layer (usually ``*_layer_0.flp``).
    block_powers:
        Mapping from block name (core *and* fixed blocks) to power in W.
    grid_layer_file:
        ``.lcf`` file describing every layer of the stack.

    Raises
    ------
    ThermalError
        If the binary is missing, HotSpot fails, or the output is unreadable.
    """
    hotspot_bin = Path(hotspot_bin)
    if not hotspot_bin.is_file():
        raise ThermalError(
            f"HotSpot binary not found: {hotspot_bin}. "
            "Run `git submodule update --init --recursive` and "
            "`make -C extern/HotSpot`, or pass --hotspot-bin."
        )
    if not block_powers:
        raise ThermalError("block_powers is empty")

    flp_path = Path(flp_path).resolve()
    lcf_path = Path(grid_layer_file).resolve()
    if not flp_path.is_file():
        raise ThermalError(f"Floorplan not found: {flp_path}")
    if not lcf_path.is_file():
        raise ThermalError(f"Layer configuration not found: {lcf_path}")

    names = list(block_powers)
    for name in names:
        power = float(block_powers[name])
        if not math.isfinite(power) or power < 0.0:
            raise ThermalError(f"Invalid power for {name!r}: {power}")

    with tempfile.TemporaryDirectory(dir=_temp_parent(work_dir)) as tmp:
        tmp_path = Path(tmp)
        ptrace_path = tmp_path / "run.ptrace"
        steady_path = tmp_path / "run.steady"
        with ptrace_path.open("w") as handle:
            handle.write("\t".join(names) + "\n")
            handle.write(
                "\t".join(f"{float(block_powers[name]):.6f}" for name in names)
                + "\n"
            )

        command = [str(hotspot_bin.resolve())]
        if config_path is not None:
            config_path = Path(config_path).resolve()
            if not config_path.is_file():
                raise ThermalError(f"HotSpot config not found: {config_path}")
            command.extend(["-c", str(config_path)])
        command.extend(
            [
                "-grid_layer_file",
                lcf_path.name,
                "-f",
                str(flp_path),
                "-model_type",
                "grid",
                "-p",
                str(ptrace_path),
                "-grid_steady_file",
                str(steady_path),
            ]
        )

        try:
            completed = subprocess.run(
                command,
                cwd=lcf_path.parent,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except FileNotFoundError as exc:  # pragma: no cover - defensive
            raise ThermalError(f"Could not execute HotSpot: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise ThermalError(
                f"HotSpot timed out after {timeout:g}s for {flp_path.name}"
            ) from exc
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or "").strip().splitlines()[-5:]
            raise ThermalError(
                "HotSpot failed for "
                f"{flp_path.name} (exit {exc.returncode}): "
                + " | ".join(stderr)
            ) from exc

        if not steady_path.is_file():
            raise ThermalError(
                "HotSpot produced no steady-state file. "
                f"stdout: {completed.stdout[-400:]!r}"
            )
        temps = _parse_steady_file(steady_path)
        if not temps:
            raise ThermalError(f"Empty steady-state result: {steady_path}")
        return max(temps)


class HotSpotSolver:
    """Callable wrapper around :func:`run_hotspot_steady` for dependency injection."""

    def __init__(
        self,
        hotspot_bin: str | Path = HOTSPOT_BIN,
        config_path: str | Path | None = None,
        work_dir: str | Path | None = None,
        timeout: float = 300.0,
    ) -> None:
        self.hotspot_bin = Path(hotspot_bin)
        self.config_path = Path(config_path) if config_path is not None else None
        self.work_dir = work_dir
        self.timeout = timeout

    def __call__(self, flp: Floorplan, block_powers: Mapping[str, float]) -> float:
        if flp.lcf_path is None:
            raise ThermalError(f"No .lcf layer file associated with {flp.name}")
        return run_hotspot_steady(
            flp.flp_path,
            block_powers,
            grid_layer_file=flp.lcf_path,
            hotspot_bin=self.hotspot_bin,
            config_path=self.config_path,
            work_dir=self.work_dir,
            timeout=self.timeout,
        )

    def solve_mapping(
        self,
        flp: Floorplan,
        assigned_power: Mapping[str, float] | list[float],
    ) -> float:
        """Solve given either a core->power mapping or a per-core power list."""
        if isinstance(assigned_power, Mapping):
            powers = dict(assigned_power)
        else:
            powers = dict(zip(flp.core_names, assigned_power))
        block_powers = dict(flp.fixed_blocks)
        block_powers.update({name: float(p) for name, p in powers.items()})
        return self(flp, block_powers)

    def check_available(self) -> None:
        if not self.hotspot_bin.is_file():
            raise ThermalError(
                f"HotSpot binary not found: {self.hotspot_bin}. Build it with "
                "`make -C extern/HotSpot`."
            )


def default_solver(
    hotspot_bin: str | Path = HOTSPOT_BIN,
    config_path: str | Path | None = None,
    work_dir: str | Path | None = None,
) -> HotSpotSolver:
    return HotSpotSolver(
        hotspot_bin=hotspot_bin,
        config_path=config_path,
        work_dir=work_dir,
    )


__all__ = [
    "ThermalError",
    "ThermalSolver",
    "HotSpotSolver",
    "run_hotspot_steady",
    "default_solver",
]
