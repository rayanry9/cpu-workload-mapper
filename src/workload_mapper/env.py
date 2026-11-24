"""Sequential workload-assignment environment.

One episode assigns ``N`` workloads to ``N`` cores, one workload per step.  The
action space is the set of free cores (masked), so every episode produces a
valid 1-to-1 mapping.  When the last core is filled, the thermal solver is
called once and the negative temperature rise over a per-floorplan reference
is returned as the reward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from .config import T_AMB
from .floorplan import Floorplan
from .thermal import ThermalSolver


@dataclass
class Scenario:
    """A floorplan together with the workloads to place on it."""

    flp: Floorplan
    workload_powers: np.ndarray
    t_baseline: float | None = None
    suite: str = "custom"
    seed: int = 0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.workload_powers = np.asarray(self.workload_powers, dtype=np.float32)
        if self.workload_powers.ndim != 2 or self.workload_powers.shape[1] != 2:
            raise ValueError(
                "workload_powers must have shape (N, 2) as [E_power, P_power]; "
                f"got {self.workload_powers.shape}"
            )
        if self.workload_powers.shape[0] != self.flp.n_cores:
            raise ValueError(
                f"{self.flp.name}: {self.flp.n_cores} cores but "
                f"{self.workload_powers.shape[0]} workloads"
            )
        if np.any(self.workload_powers < 0):
            raise ValueError("Workload powers must be non-negative")


class CoreMappingEnv:
    """Gym-like environment for one or more floorplan scenarios."""

    def __init__(
        self,
        scenarios: list[Scenario] | Scenario,
        solver: ThermalSolver,
        *,
        seed: int = 0,
        t_amb: float = T_AMB,
        cache: dict | None = None,
    ) -> None:
        if isinstance(scenarios, Scenario):
            scenarios = [scenarios]
        if not scenarios:
            raise ValueError("At least one scenario is required")
        self.scenarios = scenarios
        self.solver = solver
        self.t_amb = float(t_amb)
        self.cache: dict = cache if cache is not None else {}
        self.rng = np.random.default_rng(seed)
        self.scenario_idx = 0
        self.current: Scenario = scenarios[0]
        self._load_scenario(0)

    # ------------------------------------------------------------------ state
    def _load_scenario(self, index: int) -> None:
        self.scenario_idx = int(index)
        self.current = self.scenarios[self.scenario_idx]
        self.N = self.current.flp.n_cores
        self.step_idx = 0
        self.occupied = np.zeros(self.N, dtype=bool)
        self.assigned_power = np.zeros(self.N, dtype=np.float32)
        self.assignment_rows: list[tuple[int, str, str, float]] = []

    def action_masks(self) -> np.ndarray:
        """Boolean mask over cores; ``True`` means the core is free."""
        return ~self.occupied

    def _get_obs(self) -> tuple[np.ndarray, np.ndarray]:
        flp = self.current.flp
        core_feats = np.column_stack(
            [
                flp.core_xy_area,
                flp.core_types.astype(np.float32),
                self.assigned_power,
                self.occupied.astype(np.float32),
            ]
        ).astype(np.float32)

        workloads = self.current.workload_powers
        if self.step_idx < self.N:
            current_e, current_p = workloads[self.step_idx]
            remaining_p = workloads[self.step_idx + 1 :, 1]
            rem_mean_p = float(np.mean(remaining_p)) if len(remaining_p) else 0.0
            rem_max_p = float(np.max(remaining_p)) if len(remaining_p) else 0.0
        else:
            current_e = current_p = rem_mean_p = rem_max_p = 0.0

        free = ~self.occupied
        free_e_frac = float(np.sum(free & (flp.core_types == 0))) / self.N
        free_p_frac = float(np.sum(free & (flp.core_types == 1))) / self.N
        global_feats = np.array(
            [
                current_e,
                current_p,
                rem_mean_p,
                rem_max_p,
                free_e_frac,
                free_p_frac,
            ],
            dtype=np.float32,
        )
        return core_feats, global_feats

    # ------------------------------------------------------------------ gym API
    def reset(self, scenario_idx: int | None = None) -> tuple[np.ndarray, dict]:
        if scenario_idx is None:
            scenario_idx = int(self.rng.integers(len(self.scenarios)))
        self._load_scenario(scenario_idx)
        info = {
            "floorplan": self.current.flp.name,
            "scenario_idx": self.scenario_idx,
            "t_baseline": self.current.t_baseline,
        }
        return self._get_obs(), info

    def set_scenario(self, scenario_idx: int) -> tuple[np.ndarray, dict]:
        """Reset deterministically to a specific scenario."""
        return self.reset(int(scenario_idx))

    def _solve(self, mapping: Mapping[str, float]) -> float:
        flp = self.current.flp
        key = (
            str(flp.flp_path),
            tuple(round(float(mapping[name]), 4) for name in flp.core_names),
        )
        if key not in self.cache:
            block_powers = dict(flp.fixed_blocks)
            block_powers.update({name: float(mapping[name]) for name in flp.core_names})
            self.cache[key] = float(self.solver(flp, block_powers))
        return self.cache[key]

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if not 0 <= int(action) < self.N:
            raise ValueError(f"Action {action} outside [0, {self.N})")
        action = int(action)
        if self.occupied[action]:
            raise ValueError(f"Action {action} selects an occupied core")

        flp = self.current.flp
        core_type = int(flp.core_types[action])
        self.occupied[action] = True
        self.assigned_power[action] = self.current.workload_powers[
            self.step_idx, core_type
        ]
        self.assignment_rows.append(
            (
                self.step_idx,
                flp.core_names[action],
                "P" if core_type == 1 else "E",
                float(self.assigned_power[action]),
            )
        )
        self.step_idx += 1
        done = self.step_idx == self.N

        reward = 0.0
        info: dict = {"floorplan": flp.name}
        if done:
            mapping = dict(zip(flp.core_names, self.assigned_power))
            t_max = self._solve(mapping)
            reference = (
                self.current.t_baseline
                if self.current.t_baseline is not None
                else self.t_amb
            )
            reward = -(t_max - float(reference))
            info.update(
                {
                    "t_max": t_max,
                    "t_baseline": float(reference),
                    "mapping": {name: float(p) for name, p in mapping.items()},
                    "workload_assignment": list(self.assignment_rows),
                }
            )

        return self._get_obs(), float(reward), done, False, info

    def assignment(self) -> list[tuple[int, str, str, float]]:
        """Return ``(workload_idx, core_name, type, power)`` rows for the episode."""
        return list(self.assignment_rows)


def sample_workloads(
    bank: np.ndarray,
    n_cores: int,
    rng: np.random.Generator | None = None,
    replace: bool = True,
) -> np.ndarray:
    """Draw ``n_cores`` ``[E_power, P_power]`` rows from the workload bank."""
    rng = rng or np.random.default_rng()
    bank = np.asarray(bank, dtype=np.float32)
    if n_cores <= 0:
        raise ValueError("n_cores must be positive")
    indices = rng.choice(
        len(bank),
        size=n_cores,
        replace=replace or n_cores > len(bank),
    )
    return bank[indices]


__all__ = ["Scenario", "CoreMappingEnv", "sample_workloads"]
