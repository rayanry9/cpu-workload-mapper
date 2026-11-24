from __future__ import annotations

import numpy as np
import pytest
import torch

from workload_mapper.config import DEFAULT_CHECKPOINT
from workload_mapper.model import (
    PointerActorCritic,
    list_checkpoints,
    load_policy,
    resolve_device,
    save_policy,
)


def _inputs(n_cores=8, batch=2, dummies=0):
    total = n_cores + dummies
    core_feats = torch.rand(batch, total, 6)
    global_feats = torch.rand(batch, 6)
    action_mask = torch.ones(batch, total, dtype=torch.bool)
    if dummies:
        action_mask[:, n_cores:] = False
    pad_mask = torch.zeros(batch, total, dtype=torch.bool)
    if dummies:
        pad_mask[:, n_cores:] = True
    return core_feats, global_feats, action_mask, pad_mask


def test_forward_shapes_and_masked_probabilities():
    policy = PointerActorCritic(d_model=32, nhead=4, num_layers=1)
    policy.eval()
    core_feats, global_feats, action_mask, pad_mask = _inputs()
    action_mask[0, 3] = False
    with torch.no_grad():
        dist, value = policy(core_feats, global_feats, action_mask)
    assert dist.probs.shape == (2, 8)
    assert value.shape == (2,)
    assert dist.probs[0, 3].item() == 0.0
    assert torch.allclose(dist.probs.sum(dim=1), torch.ones(2), atol=1e-5)


def test_padded_cores_do_not_affect_action_or_value():
    policy = PointerActorCritic(d_model=32, nhead=4, num_layers=1).eval()
    core_feats, global_feats, action_mask, pad_mask = _inputs(dummies=3)
    with torch.no_grad():
        dist_padded, value_padded = policy(
            core_feats, global_feats, action_mask, pad_mask=pad_mask
        )
        dist_plain, value_plain = policy(
            core_feats[:, :8], global_feats, action_mask[:, :8]
        )
    assert torch.allclose(
        dist_padded.probs[:, :8], dist_plain.probs, atol=1e-5
    )
    assert torch.allclose(value_padded, value_plain, atol=1e-4)


def test_variable_core_counts_share_one_policy():
    policy = PointerActorCritic(d_model=32, nhead=4, num_layers=1).eval()
    with torch.no_grad():
        for n_cores in (4, 8, 16):
            dist, value = policy(*_inputs(n_cores=n_cores)[:3])
            assert dist.probs.shape == (2, n_cores)
            assert value.shape == (2,)


def test_save_load_roundtrip_is_deterministic(tmp_path):
    torch.manual_seed(0)
    policy = PointerActorCritic(d_model=32, nhead=4, num_layers=1)
    path = save_policy(policy, tmp_path / "policy.pt")
    assert path.is_file()

    restored = load_policy(path, device="cpu")
    assert restored.training is False
    core_feats, global_feats, action_mask, _ = _inputs()
    with torch.no_grad():
        expected, _ = policy.eval()(core_feats, global_feats, action_mask)
        actual, _ = restored(core_feats, global_feats, action_mask)
    assert torch.allclose(expected.probs, actual.probs, atol=1e-6)


def test_released_checkpoint_loads_and_has_expected_size():
    if not DEFAULT_CHECKPOINT.is_file():
        pytest.skip("released checkpoint not available")
    policy = load_policy(DEFAULT_CHECKPOINT, device="cpu")
    assert sum(p.numel() for p in policy.parameters()) > 300_000
    core_feats, global_feats, action_mask, _ = _inputs()
    with torch.no_grad():
        dist, value = policy(core_feats, global_feats, action_mask)
    assert torch.isfinite(dist.logits).all()
    assert torch.isfinite(value).all()


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_policy(tmp_path / "nope.pt")


def test_resolve_device_and_listing(tmp_path):
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "cuda"}
    save_policy(PointerActorCritic(d_model=16, nhead=2, num_layers=1), tmp_path / "a.pt")
    save_policy(PointerActorCritic(d_model=16, nhead=2, num_layers=1), tmp_path / "b.pt")
    assert [p.name for p in list_checkpoints(tmp_path)] == ["a.pt", "b.pt"]
    assert list_checkpoints(tmp_path / "missing") == []
