"""Masked Proximal Policy Optimisation (PPO) with GAE."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .config import DEFAULT_TRAIN


def pad_step(
    core_feats: np.ndarray,
    action_mask: np.ndarray,
    n_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad ``(N, 6)`` cores and ``(N,)`` mask up to ``n_max``.

    Returns ``(core_feats, action_mask, pad_mask)`` where ``pad_mask`` marks
    dummy cores so the transformer can ignore them.
    """
    n = core_feats.shape[0]
    if n > n_max:
        raise ValueError(f"Step has {n} cores but n_max={n_max}")
    pad_len = n_max - n
    pad_mask = np.zeros(n_max, dtype=bool)
    if pad_len > 0:
        core_feats = np.pad(core_feats, ((0, pad_len), (0, 0)), mode="constant")
        action_mask = np.pad(
            action_mask,
            (0, pad_len),
            mode="constant",
            constant_values=False,
        )
        pad_mask[n:] = True
    return core_feats, action_mask, pad_mask


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_value: float,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalised Advantage Estimation and value targets."""
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=bool)
    if not (len(rewards) == len(values) == len(dones)):
        raise ValueError("rewards, values and dones must have equal length")

    n_steps = len(rewards)
    advantages = np.zeros(n_steps, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(n_steps)):
        non_terminal = 1.0 - float(dones[t])
        next_val = next_value if t == n_steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * non_terminal - values[t]
        gae = delta + gamma * gae_lambda * non_terminal * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def _batch_to_tensors(
    core_feats: np.ndarray,
    global_feats: np.ndarray,
    action_mask: np.ndarray,
    pad_mask: np.ndarray,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(core_feats, dtype=torch.float32, device=device).unsqueeze(0),
        torch.as_tensor(global_feats, dtype=torch.float32, device=device).unsqueeze(0),
        torch.as_tensor(action_mask, dtype=torch.bool, device=device).unsqueeze(0),
        torch.as_tensor(pad_mask, dtype=torch.bool, device=device).unsqueeze(0),
    )


def train_masked_ppo(
    env,
    policy: nn.Module,
    n_max: int,
    total_updates: int = DEFAULT_TRAIN["total_updates"],
    steps_per_rollout: int = DEFAULT_TRAIN["steps_per_rollout"],
    epochs: int = DEFAULT_TRAIN["epochs"],
    batch_size: int = DEFAULT_TRAIN["batch_size"],
    lr: float = DEFAULT_TRAIN["lr"],
    gamma: float = DEFAULT_TRAIN["gamma"],
    gae_lambda: float = DEFAULT_TRAIN["gae_lambda"],
    clip_eps: float = DEFAULT_TRAIN["clip_eps"],
    vf_coef: float = DEFAULT_TRAIN["vf_coef"],
    ent_coef: float = DEFAULT_TRAIN["ent_coef"],
    max_grad_norm: float = 0.5,
    device: str = "cpu",
    seed: int = 0,
    checkpoint_path: str | Path | None = None,
    best_checkpoint_path: str | Path | None = None,
    log_every: int = 10,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """Train the pointer policy with clipped PPO.

    Returns a history dict with per-episode temperatures and per-update mean
    temperatures.  When ``best_checkpoint_path`` is given, the parameters with
    the lowest mean episode ``T_max`` seen so far are saved there.
    """
    log = log_fn or print
    torch.manual_seed(seed)
    np.random.seed(seed)

    policy.to(device)
    optimizer = optim.Adam(policy.parameters(), lr=lr, eps=1e-5)
    best_t_max = float("inf")

    obs, _ = env.reset()
    episode_temps: list[float] = []
    update_temps: list[float] = []

    for update in range(1, total_updates + 1):
        # ---------------------------------------------------------- rollout
        buf_cores, buf_globals, buf_masks, buf_pads = [], [], [], []
        buf_actions, buf_logprobs, buf_rewards, buf_dones, buf_values = (
            [],
            [],
            [],
            [],
            [],
        )
        step_temps: list[float] = []

        for _ in range(steps_per_rollout):
            core_feats, global_feats = obs
            action_mask = env.action_masks()
            padded_cores, padded_mask, pad_mask = pad_step(
                core_feats, action_mask, n_max
            )
            tensors = _batch_to_tensors(
                padded_cores, global_feats, padded_mask, pad_mask, device
            )

            with torch.no_grad():
                dist, value = policy(*tensors)
                action = dist.sample()
                log_prob = dist.log_prob(action)

            next_obs, reward, done, _, info = env.step(int(action.item()))

            buf_cores.append(padded_cores)
            buf_globals.append(global_feats)
            buf_masks.append(padded_mask)
            buf_pads.append(pad_mask)
            buf_actions.append(int(action.item()))
            buf_logprobs.append(float(log_prob.item()))
            buf_rewards.append(float(reward))
            buf_dones.append(bool(done))
            buf_values.append(float(value.item()))

            if done:
                if "t_max" in info:
                    step_temps.append(float(info["t_max"]))
                    episode_temps.append(float(info["t_max"]))
                obs, _ = env.reset()
            else:
                obs = next_obs

        # ------------------------------------------------- bootstrap value
        with torch.no_grad():
            if buf_dones[-1]:
                next_value = 0.0
            else:
                core_feats, global_feats = obs
                padded_cores, padded_mask, pad_mask = pad_step(
                    core_feats, env.action_masks(), n_max
                )
                _, value = policy(
                    *_batch_to_tensors(
                        padded_cores, global_feats, padded_mask, pad_mask, device
                    )
                )
                next_value = float(value.item())

        # ------------------------------------------------------ GAE targets
        advantages, returns = compute_gae(
            np.asarray(buf_rewards, dtype=np.float32),
            np.asarray(buf_values, dtype=np.float32),
            np.asarray(buf_dones, dtype=bool),
            next_value,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        t_cores = torch.as_tensor(np.asarray(buf_cores), dtype=torch.float32, device=device)
        t_globals = torch.as_tensor(
            np.asarray(buf_globals), dtype=torch.float32, device=device
        )
        t_masks = torch.as_tensor(np.asarray(buf_masks), dtype=torch.bool, device=device)
        t_pads = torch.as_tensor(np.asarray(buf_pads), dtype=torch.bool, device=device)
        t_actions = torch.as_tensor(buf_actions, dtype=torch.long, device=device)
        t_old_logprobs = torch.as_tensor(buf_logprobs, dtype=torch.float32, device=device)
        t_adv = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        t_returns = torch.as_tensor(returns, dtype=torch.float32, device=device)

        # -------------------------------------------------- clipped PPO step
        indices = np.arange(steps_per_rollout)
        for _ in range(epochs):
            np.random.shuffle(indices)
            for start in range(0, steps_per_rollout, batch_size):
                mb = indices[start : start + batch_size]
                dist, new_value = policy(
                    t_cores[mb], t_globals[mb], t_masks[mb], pad_mask=t_pads[mb]
                )
                new_logprob = dist.log_prob(t_actions[mb])
                ratio = torch.exp(new_logprob - t_old_logprobs[mb])

                surr1 = ratio * t_adv[mb]
                surr2 = torch.clamp(
                    ratio, 1.0 - clip_eps, 1.0 + clip_eps
                ) * t_adv[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((new_value - t_returns[mb]) ** 2).mean()
                entropy = dist.entropy().mean()

                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                optimizer.step()

        if step_temps:
            mean_t = float(np.mean(step_temps))
            update_temps.append(mean_t)
            if best_checkpoint_path is not None and mean_t < best_t_max:
                best_t_max = mean_t
                from .model import save_policy

                save_policy(policy, best_checkpoint_path)

        if update % log_every == 0 or update == total_updates:
            if step_temps:
                log(
                    f"Update {update:3d} | mean T_max {np.mean(step_temps):8.3f} K | "
                    f"min T_max {np.min(step_temps):8.3f} K | "
                    f"episodes {len(step_temps)}"
                )
            else:
                log(f"Update {update:3d} | no completed episode in this rollout")

    if checkpoint_path is not None:
        from .model import save_policy

        save_policy(policy, checkpoint_path)

    return {
        "episode_t_max": episode_temps,
        "update_mean_t_max": update_temps,
        "best_update_mean_t_max": best_t_max if best_t_max < float("inf") else None,
    }
