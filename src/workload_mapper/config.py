"""Project-wide constants and default paths.

All paths are resolved relative to the repository root so the command line
tools work from any current working directory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DATASET_DIR = PROJECT_ROOT / "Sample_dataset"
HOTSPOT_BIN = PROJECT_ROOT / "extern" / "HotSpot" / "hotspot"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "best_hotspot_mapper.pt"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

#: Ambient temperature used for HotSpot initial conditions and reward offsets.
T_AMB = 318.15

#: Core naming conventions in the sample floorplans.  Note that ``Core_0_`` and
#: ``Core_1_`` are the large P-cores while ``Core_2_`` ... are E-cores, so the
#: P-core prefixes must be checked first.
P_CORE_PREFIXES = ("core_0_", "core_1_", "pcore", "p_core", "big")
E_CORE_PREFIXES = ("core_", "ecore", "e_core", "little")

#: Observation layout.
CORE_DIM = 6  # [x, y, normalized_area, is_p_core, assigned_power, is_occupied]
GLOBAL_DIM = 6  # [cur_e, cur_p, rem_mean_p, rem_max_p, free_e_frac, free_p_frac]

#: Policy defaults (must match the released checkpoint).
D_MODEL = 128
N_HEAD = 4
NUM_LAYERS = 2

#: Synthetic workload bank.  Each row is ``[E_core_power, P_core_power]`` in W.
#: The entries are grouped from light/memory-bound workloads up to heavy
#: floating point / thermal-stress kernels.
WORKLOAD_BANK = np.array(
    [
        # Light / idle / memory-bound (low P-core penalty)
        [0.35, 0.90],  # idle / background daemon
        [0.55, 1.45],  # pointer-chasing / memory-bound
        [0.75, 2.10],  # streaming I/O / cache-miss heavy
        [0.95, 2.80],  # lightweight web / event loop
        [1.15, 3.50],  # light compression (zstd -1)
        [1.30, 4.10],  # database lookup / B-tree scan
        # Moderate / mixed integer & branch-heavy
        [1.55, 5.00],  # compiler frontend / parsing
        [1.80, 5.90],  # JSON/protobuf serialization
        [2.05, 6.85],  # integer sorting / graph traversal
        [2.25, 7.60],  # WebAssembly / JS JIT workload
        [2.50, 8.50],  # video decode (mixed scalar/SIMD)
        [2.75, 9.40],  # encryption / AES-GCM stream
        # Compute-intensive (moderate-high P-core spike)
        [3.00, 10.60],  # sparse linear algebra
        [3.20, 11.50],  # physics / collision step
        [3.45, 12.60],  # ray-tracing / BVH traversal
        [3.65, 13.80],  # high-ratio compression (xz)
        [3.90, 14.90],  # audio/video encode (x265)
        [4.10, 16.00],  # ML inference (INT8 GEMM)
        # Heavy FP / SIMD / thermal-stress (steepest P-core spike)
        [4.30, 17.20],  # dense FP32 matrix multiply
        [4.50, 18.40],  # FFT / signal processing
        [4.70, 19.60],  # molecular dynamics / stencil
        [4.90, 20.80],  # Monte Carlo simulation
        [5.10, 22.00],  # AVX2/AVX-512 GEMM kernel
        [5.35, 23.50],  # prime / cryptographic stress
    ],
    dtype=np.float32,
)

#: Training defaults (used by ``scripts/train.py``).
DEFAULT_TRAIN = {
    "total_updates": 200,
    "steps_per_rollout": 512,
    "epochs": 4,
    "batch_size": 64,
    "lr": 3e-4,
    "gamma": 1.0,
    "gae_lambda": 0.95,
    "clip_eps": 0.2,
    "vf_coef": 0.5,
    "ent_coef": 0.01,
}
