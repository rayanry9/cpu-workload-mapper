from __future__ import annotations

import numpy as np
import pytest

from workload_mapper.env import CoreMappingEnv
from workload_mapper.model import PointerActorCritic, load_policy
from workload_mapper.ppo import compute_gae, pad_step, train_masked_ppo


def test_compute_gae_matches_hand_calculation():
    rewards = np.array([1.0, 1.0], dtype=np.float32)
    values = np.array([0.0, 0.0], dtype=np.float32)
    dones = np.array([False, True])

    advantages, returns = compute_gae(
        rewards, values, dones, next_value=5.0, gamma=1.0, gae_lambda=0.5
    )
    # t=1: delta=1, gae=1
    # t=0: delta=1, gae=1 + 0.5*1 = 1.5
    assert np.allclose(advantages, [1.5, 1.0])
    assert np.allclose(returns, [1.5, 1.0])


def test_compute_gae_discounting_with_bootstrap():
    advantages, returns = compute_gae(
        rewards=np.array([0.0], dtype=np.float32),
        values=np.array([2.0], dtype=np.float32),
        dones=np.array([False]),
        next_value=3.0,
        gamma=0.9,
        gae_lambda=1.0,
    )
    # delta = 0 + 0.9*3 - 2 = 0.7
    assert np.isclose(advantages[0], 0.7)
    assert np.isclose(returns[0], 2.7)


def test_compute_gae_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        compute_gae(np.zeros(2), np.zeros(3), np.zeros(2), 0.0)


def test_pad_step_shapes_and_masks():
    cores = np.ones((4, 6), dtype=np.float32)
    mask = np.ones(4, dtype=bool)
    padded_cores, padded_mask, pad_mask = pad_step(cores, mask, n_max=7)
    assert padded_cores.shape == (7, 6)
    assert padded_mask.shape == (7,)
    assert pad_mask.sum() == 3
    assert not padded_mask[4:].any()
    assert padded_cores[4:].sum() == 0.0

    with pytest.raises(ValueError):
        pad_step(cores, mask, n_max=3)


def test_tiny_training_run_updates_and_saves(tmp_path, synthetic_scenario, fake_solver):
    env = CoreMappingEnv(synthetic_scenario, fake_solver, seed=0)
    policy = PointerActorCritic(d_model=16, nhead=2, num_layers=1)
    best_path = tmp_path / "best.pt"
    final_path = tmp_path / "final.pt"
    logs: list[str] = []

    history = train_masked_ppo(
        env=env,
        policy=policy,
        n_max=synthetic_scenario.flp.n_cores,
        total_updates=2,
        steps_per_rollout=8,  # exactly two 4-step episodes
        epochs=1,
        batch_size=4,
        lr=1e-3,
        device="cpu",
        seed=0,
        checkpoint_path=final_path,
        best_checkpoint_path=best_path,
        log_every=1,
        log_fn=logs.append,
    )

    assert len(history["episode_t_max"]) == 4
    assert len(history["update_mean_t_max"]) == 2
    assert history["best_update_mean_t_max"] is not None
    assert best_path.is_file() and final_path.is_file()
    assert logs and "Update" in logs[0]

    restored = load_policy(final_path, device="cpu")
    assert isinstance(restored, PointerActorCritic)
