# Thermal Workload Mapper

Reinforcement-learning based placement of `N` workloads onto the `N`
heterogeneous cores (2 P-cores + 6 E-cores) of a HotSpot floorplan, with the
thermal response evaluated by **HotSpot 7.0** in steady-state grid mode.

The policy is a permutation-equivariant **set-transformer pointer network**
trained with **masked PPO**. At every step it chooses one free core for the
next workload (`N!` assignments collapse to an `N`-step masked decision
process), and the final mapping is scored by its peak temperature `T_max`.

```
.flp + .lcf ──► floorplan parser ──► (core geometry, P/E tag, occupancy)
                                               │
workload bank ──► [E_power, P_power] ──► pointer policy ──► core
                                               │
                                               ▼
                                      HotSpot grid solve
                                               │
                                 reward = -(T_max - t_baseline)
```

## Repository layout

```
src/workload_mapper/       importable Python package
  config.py                workload bank, paths, constants
  floorplan.py             .flp parsing and sample-dataset catalog
  thermal.py               HotSpot steady-state runner (cached by the env)
  env.py                   sequential assignment environment (Gym-like API)
  model.py                 set-transformer pointer actor-critic
  ppo.py                   masked PPO + GAE trainer
  evaluate.py              inference, random/greedy baselines, benchmark suites
  cli.py                   shared CLI helpers
scripts/                   command line entry points
  predict.py               map workloads on one chosen floorplan + checkpoint
  evaluate.py              benchmark one/all floorplans against baselines
  train.py                 train a new policy
  package_submission.sh    build and validate the submission zip
tests/                     pytest unit, integration, and CLI tests
report/                    full Typst report + PDF (+ archived status report)
results/                   benchmark CSV/JSON produced by scripts/evaluate.py
checkpoints/               trained policy weights
Sample_dataset/            2D/3D HotSpot floorplans and power traces
extern/HotSpot/            HotSpot 7.0 sources and prebuilt binaries
```

The 2D sample dataset contains **23 floorplans** (`Style_1`: 3,
`Style_2`: 5, `Style_3`: 5, `Style_4`: 10). The released checkpoint was
trained on the first 18 (`Style_4/fp_001` … `fp_005`); the remaining
`Style_4/fp_006` … `fp_010` are therefore a held-out zero-shot
generalisation set. All 23 are included in the evaluation.

## Requirements

- Linux (the HotSpot run uses `/dev/shm` when available)
- Python 3.11
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- A C compiler + `make` only if you want to rebuild HotSpot
- ~2 GB disk for the Python environment (PyTorch); CPU is sufficient

## Setup

```bash
git clone <this-repository>
cd workload-mapper
git submodule update --init --recursive   # only needed for a fresh git clone
uv sync                                   # creates .venv and installs deps
```

If HotSpot is not already built:

```bash
make -C extern/HotSpot
ls extern/HotSpot/hotspot                 # executable
```

The submission zip already contains the HotSpot sources and prebuilt
`hotspot`/`libhotspot.a`, so no network access or build is required there.
With plain `pip`, use `pip install -r requirements.txt` and run the scripts
with `PYTHONPATH=src python scripts/...`.

## Quick start: choose a floorplan and a checkpoint

List the available floorplans and checkpoints:

```bash
uv run python scripts/predict.py --list-floorplans
uv run python scripts/predict.py --list-checkpoints
```

Run one floorplan with the released checkpoint:

```bash
uv run python scripts/predict.py \
  --floorplan Style_3/fp_001 \
  --checkpoint checkpoints/best_hotspot_mapper.pt
```

`--floorplan` accepts a catalog key (`Style_3/fp_001`), a bare folder name
(`fp_001`, if unambiguous), or a path to any `.flp`; the matching `.lcf` is
inferred, or pass `--lcf`. The command prints the workload→core table, the
per-core power, and the verified steady-state `T_max`. Use `--json out.json`
to save the mapping.

### Choosing the workloads

By default, `N` workload profiles are sampled from the built-in synthetic
bank (`src/workload_mapper/config.py`, `[E_power, P_power]` in W):

```bash
uv run python scripts/predict.py --floorplan Style_1/fp_002 --seed 7
```

To supply your own `N x 2` table (rows `[E_power, P_power]`), use JSON, NPY,
or CSV:

```bash
uv run python scripts/predict.py \
  --floorplan Style_1/fp_002 \
  --workloads my_workloads.json
```

```json
{
  "workloads": [
    [1.0, 4.0],
    [2.0, 8.0]
  ]
}
```

The number of rows must equal the number of cores (8 for every 2D sample
floorplan).

## Evaluate a checkpoint

One floorplan, all four suites (mixed, skewed, heavy stress, order
invariance), 5 sampled workloads per suite, 20 random mappings per workload:

```bash
uv run python scripts/evaluate.py --floorplan Style_1/fp_002
```

A fast smoke run (1 floorplan, mixed suite, 1 workload, 5 random samples):

```bash
uv run python scripts/evaluate.py --quick
```

Full benchmark used in the report (23 floorplans × 4 suites × 5 seeds):

```bash
uv run python scripts/evaluate.py --all
```

The benchmark compares the policy against:

- **random**: the mean peak temperature over 20 random valid mappings;
- **greedy**: place the workloads with the largest `P_power - E_power` gap on
  E-cores first, the rest on P-cores.

Results are written to `results/all_test_results.csv` and
`results/summary.json`. Use `--checkpoint`, `--floorplan`, `--suite`,
`--seeds`, `--n-rand`, `--seed`, and `--jobs` to vary the run.

## Train a new policy

```bash
# Full run used for the released checkpoint (200 updates, 512 steps)
uv run python scripts/train.py --all

# Fast smoke run on one floorplan
uv run python scripts/train.py \
  --floorplan Style_1/fp_001 --updates 5 --steps 64 \
  --baseline-samples 3
```

Training samples one workload set per floorplan, estimates its random-mapping
`t_baseline` with 10 parallel HotSpot solves, and normalizes the terminal
reward as `-(T_max - t_baseline)`. Checkpoints are written to
`checkpoints/`; use `--checkpoint-out` / `--best-checkpoint-out` to change
them and `--resume` to start from existing weights.

The released checkpoint was trained on the first 18 floorplans
(`Style_1`, `Style_2`, `Style_3`, and `Style_4/fp_001` … `fp_005`). To
reproduce that exact training set instead of all 23, pass them explicitly:

```bash
uv run python scripts/train.py \
  --floorplan Style_1/fp_001 Style_1/fp_002 Style_1/fp_003 \
              Style_2/fp_001 Style_2/fp_002 Style_2/fp_003 \
              Style_2/fp_004 Style_2/fp_005 \
              Style_3/fp_001 Style_3/fp_002 Style_3/fp_003 \
              Style_3/fp_004 Style_3/fp_005 \
              Style_4/fp_001 Style_4/fp_002 Style_4/fp_003 \
              Style_4/fp_004 Style_4/fp_005
```

## Verification

```bash
uv run pytest                       # 64 tests (unit + HotSpot integration + CLI + results)
uv run python scripts/evaluate.py --quick
```

The test suite covers:

- parsing all 23 floorplans, core typing, coordinate/area normalization, and
  path resolution;
- environment masks, invalid actions, per-core-type power, reward, and caching;
- policy shapes, masking, padding, variable core counts, checkpoint round-trip;
- GAE against a hand-computed example and a 2-update training smoke test;
- real HotSpot integration (skipped automatically if the binary is missing);
- end-to-end CLI runs (`predict`, `evaluate`, list commands);
- consistency of the committed benchmark CSV/JSON.

## Results

The released checkpoint beats the random baseline in **92/92** benchmark rows
(23 floorplans × 4 suites) by **5.35 K** on average. It matches the strong
greedy heuristic on average (RL 333.75 K vs greedy 333.65 K, −0.10 K) and
wins **38/92** rows; the greedy schedule is a good thermal heuristic, so the
learned policy's main advantage is that it is layout-agnostic and produces a
mapping in about **0.64 s** without heuristic tuning.

On the five held-out `Style_4` floorplans (`fp_006` … `fp_010`) the policy
still beats random in 20/20 rows by 2.70 K and trails greedy by only 0.25 K,
so the mapping generalises without retraining. See
`results/summary.json` and `report/report.pdf` for the full tables (per suite
and per floorplan) and the discussion of this result.

## Report

The full project report is `report/report.pdf` (source: `report/report.typ`).
See `report/README.md` for how to rebuild it and where its tables/figures come
from.

Common tasks are also available through `make`:

```bash
make setup      # uv sync
make hotspot    # build HotSpot
make test       # pytest
make quick      # fast benchmark
make eval       # full benchmark
make report     # typst PDF
make package    # submission zip
```

## Building the submission zip

```bash
bash scripts/package_submission.sh
# -> dist/workload-mapper-submission.zip (+ SHA-256 and manifest)
```

The zip contains the report, implementation, tests, scripts, README, sample
dataset, HotSpot sources/prebuilt binaries, trained checkpoint, and results.
It excludes `.venv`, build directories, caches, and `.git`; the script also
extracts the archive to a temporary directory, checks the required files, and
runs the test suite from the extracted copy. To keep the upload small, the
dataset preview PNGs are palette-compressed inside the archive (the source
files in the repository are untouched). If ImageMagick/Pillow is unavailable,
only the 3D preview images are omitted; all 2D floorplan previews remain.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `HotSpot binary not found` | `make -C extern/HotSpot` or pass `--hotspot-bin`. |
| `HotSpot failed` with a layer error | Check that the `.lcf` file matches the `.flp`; pass `--lcf` explicitly. |
| `/dev/shm` unavailable | Pass `--work-dir /tmp` (the runner falls back automatically). |
| CUDA not available | Everything works on CPU (`--device cpu`; the default `auto` picks CPU). |
| `Checkpoint not found` | Run `scripts/train.py`, or pass `--checkpoint` to the released weights. |
| Checkpoint architecture error | The loader infers the architecture; checkpoints from the original pipeline are compatible. |

## Attribution and licence

HotSpot is © its authors and distributed under its own licence
(`extern/HotSpot/LICENSE`); it is included as a git submodule. The sample
floorplans were provided as course material. This repository's code is
released under the MIT licence.

LLM assistance was used for code drafting, refactoring, and report
preparation; see the disclosure section in `report/report.typ`.
