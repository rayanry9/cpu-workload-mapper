"""Set-transformer pointer policy and checkpoint helpers."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions import Categorical

from .config import CORE_DIM, D_MODEL, DEFAULT_CHECKPOINT, GLOBAL_DIM, N_HEAD, NUM_LAYERS


class PointerActorCritic(nn.Module):
    """Permutation-equivariant actor-critic with a pointer action head.

    Parameters
    ----------
    core_dim:
        Size of the per-core feature vector (default 6).
    global_dim:
        Size of the global state feature vector (default 6).
    d_model, nhead, num_layers:
        Transformer width, attention heads, and encoder depth.

    The actor scores every free core from a query built from the current
    workload and the remaining-workload summary (``q . k_j``), and masks
    occupied or padded cores before sampling.  The critic mean-pools the
    encoded cores together with the query to estimate ``V(s)``.
    """

    def __init__(
        self,
        core_dim: int = CORE_DIM,
        global_dim: int = GLOBAL_DIM,
        d_model: int = D_MODEL,
        nhead: int = N_HEAD,
        num_layers: int = NUM_LAYERS,
    ) -> None:
        super().__init__()
        self.core_dim = core_dim
        self.global_dim = global_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers

        # 1. Embed each core [x, y, area, is_p_core, assigned_power, is_occupied]
        self.core_embed = nn.Sequential(
            nn.Linear(core_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # 2. Self-attention across cores (spatial / thermal neighbourhoods)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 3. Pointer head: query from workload state, keys from encoded cores
        self.query_proj = nn.Sequential(
            nn.Linear(global_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        self.key_proj = nn.Linear(d_model, d_model, bias=False)

        # 4. Critic head
        self.critic = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        core_feats: torch.Tensor,
        global_feats: torch.Tensor,
        action_mask: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor]:
        """Return the masked action distribution and the state value.

        ``core_feats`` is ``(B, N, core_dim)``, ``global_feats`` is
        ``(B, global_dim)``, ``action_mask`` is ``(B, N)`` with ``True`` for
        valid free cores, and ``pad_mask`` marks padded dummy cores in mixed
        core-count batches.
        """
        hidden = self.core_embed(core_feats)
        hidden = self.encoder(hidden, src_key_padding_mask=pad_mask)

        query = self.query_proj(global_feats).unsqueeze(1)
        keys = self.key_proj(hidden)
        logits = torch.bmm(query, keys.transpose(1, 2)).squeeze(1)
        logits = logits / math.sqrt(self.d_model)

        # Mask occupied and padded cores to -inf before the softmax.
        logits = logits.masked_fill(~action_mask, -1e8)
        dist = Categorical(logits=logits)

        if pad_mask is not None:
            valid = (~pad_mask).unsqueeze(-1).float()
            pooled = (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden.mean(dim=1)
        value = self.critic(torch.cat([pooled, query.squeeze(1)], dim=-1)).squeeze(-1)
        return dist, value

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def resolve_device(device: str | torch.device | None = None) -> str:
    if device is None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(device) == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(device)


def save_policy(policy: PointerActorCritic, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), path)
    return path


def _infer_policy(state: dict) -> PointerActorCritic:
    """Reconstruct the architecture from a plain state dict."""
    try:
        d_model = int(state["core_embed.0.weight"].shape[0])
        core_dim = int(state["core_embed.0.weight"].shape[1])
        global_dim = int(state["query_proj.0.weight"].shape[1])
        num_layers = (
            max(
                int(key.split(".")[2])
                for key in state
                if key.startswith("encoder.layers.")
            )
            + 1
        )
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError("Checkpoint does not look like a PointerActorCritic") from exc
    # The number of attention heads does not change the parameter shapes; the
    # released checkpoints use four.
    nhead = 4 if d_model % 4 == 0 else 1
    return PointerActorCritic(
        core_dim=core_dim,
        global_dim=global_dim,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
    )


def load_policy(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    device: str | torch.device | None = None,
    policy: PointerActorCritic | None = None,
) -> PointerActorCritic:
    """Load a policy checkpoint and switch it to evaluation mode.

    Both a plain ``state_dict`` and a ``{"state_dict": ...}`` wrapper are
    accepted.  When ``policy`` is omitted the architecture is inferred from
    the checkpoint tensor shapes.
    """
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Train one with "
            "`uv run python scripts/train.py` or pass --checkpoint."
        )
    device = resolve_device(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    policy = policy or _infer_policy(state)
    policy.load_state_dict(state)
    policy.to(device)
    policy.eval()
    return policy


def list_checkpoints(directory: str | Path = "checkpoints") -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(directory.glob("*.pt"))
