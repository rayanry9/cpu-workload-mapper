from __future__ import annotations

import numpy as np
import pytest

from workload_mapper.env import CoreMappingEnv, Scenario, sample_workloads


def _run_episode(env, pick=lambda masks: int(np.flatnonzero(masks)[0])):
    obs, info = env.reset(0)
    total_reward = 0.0
    steps = 0
    while True:
        action = pick(env.action_masks())
        obs, reward, done, truncated, step_info = env.step(action)
        total_reward += reward
        steps += 1
        assert not truncated
        if done:
            return steps, total_reward, step_info, obs


def test_reset_observation_shapes(synthetic_scenario, fake_solver):
    env = CoreMappingEnv(synthetic_scenario, fake_solver)
    (core_feats, global_feats), info = env.reset(0)
    assert core_feats.shape == (4, 6)
    assert core_feats.dtype == np.float32
    assert global_feats.shape == (6,)
    assert np.all(env.action_masks())
    assert core_feats[:, 4].sum() == 0.0
    assert core_feats[:, 5].sum() == 0.0
    assert info["floorplan"] == "Synthetic/fp_001"


def test_action_mask_removes_selected_core(synthetic_scenario, fake_solver):
    env = CoreMappingEnv(synthetic_scenario, fake_solver)
    env.reset(0)
    before = env.action_masks().copy()
    env.step(2)
    after = env.action_masks()
    assert before[2] and not after[2]
    assert np.sum(after) == np.sum(before) - 1


def test_invalid_actions_are_rejected(synthetic_scenario, fake_solver):
    env = CoreMappingEnv(synthetic_scenario, fake_solver)
    env.reset(0)
    with pytest.raises(ValueError, match="outside"):
        env.step(99)
    with pytest.raises(ValueError, match="outside"):
        env.step(-1)
    env.step(0)
    with pytest.raises(ValueError, match="occupied"):
        env.step(0)


def test_full_episode_returns_thermal_reward(synthetic_scenario, fake_solver):
    env = CoreMappingEnv(synthetic_scenario, fake_solver)
    steps, reward, info, _ = _run_episode(env)
    assert steps == 4
    assert "t_max" in info
    expected_reward = -(info["t_max"] - 332.0)
    assert np.isclose(reward, expected_reward)
    assert len(info["workload_assignment"]) == 4
    assert sorted(row[0] for row in info["workload_assignment"]) == [0, 1, 2, 3]
    assert sorted(row[1] for row in info["workload_assignment"]) == sorted(
        synthetic_scenario.flp.core_names
    )


def test_power_depends_on_core_type(synthetic_scenario, fake_solver):
    env = CoreMappingEnv(synthetic_scenario, fake_solver)
    env.reset(0)
    # Workload 0 has [E=0.5, P=2.0]; core 2 is an E-core.
    env.step(2)
    assert np.isclose(env.assigned_power[2], 0.5)
    # Workload 1 has [E=1.0, P=4.0]; core 0 is a P-core.
    env.step(0)
    assert np.isclose(env.assigned_power[0], 4.0)


def test_results_are_cached_across_identical_episodes(synthetic_scenario, fake_solver):
    cache: dict = {}
    env = CoreMappingEnv(synthetic_scenario, fake_solver, cache=cache)
    _run_episode(env)
    first_calls = len(fake_solver.calls)
    assert first_calls == 1
    _run_episode(env)
    assert len(fake_solver.calls) == first_calls
    assert len(cache) == 1


def test_multi_scenario_reset_is_seeded_and_repeatable(synthetic_scenario, fake_solver):
    scenario_b = Scenario(
        flp=synthetic_scenario.flp,
        workload_powers=synthetic_scenario.workload_powers * 0.5,
        t_baseline=330.0,
        suite="second",
    )
    env_a = CoreMappingEnv([synthetic_scenario, scenario_b], fake_solver, seed=7)
    env_b = CoreMappingEnv([synthetic_scenario, scenario_b], fake_solver, seed=7)
    indices_a = [env_a.reset()[1]["scenario_idx"] for _ in range(10)]
    indices_b = [env_b.reset()[1]["scenario_idx"] for _ in range(10)]
    assert indices_a == indices_b


def test_scenario_validation(synthetic_floorplan):
    with pytest.raises(ValueError, match="shape"):
        Scenario(flp=synthetic_floorplan, workload_powers=np.zeros((4, 3)))
    with pytest.raises(ValueError, match="workloads"):
        Scenario(flp=synthetic_floorplan, workload_powers=np.zeros((3, 2)))
    with pytest.raises(ValueError, match="non-negative"):
        Scenario(flp=synthetic_floorplan, workload_powers=-np.ones((4, 2)))


def test_sample_workloads_shape_and_dtype():
    bank = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    rng = np.random.default_rng(0)
    sample = sample_workloads(bank, 8, rng=rng)
    assert sample.shape == (8, 2)
    assert sample.dtype == np.float32
    assert all(any(np.allclose(row, candidate) for candidate in bank) for row in sample)
