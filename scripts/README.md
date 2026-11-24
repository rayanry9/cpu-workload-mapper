# Command line tools

All scripts bootstrap `src/` themselves, so they can be run directly with
`uv run python scripts/<name>.py` (or `PYTHONPATH=src python ...`).

| Script | Purpose | Key arguments |
| --- | --- | --- |
| `predict.py` | Map workloads on one floorplan with a chosen checkpoint | `--floorplan`, `--checkpoint`, `--lcf`, `--workloads`, `--seed`, `--json` |
| `evaluate.py` | Compare a checkpoint with random/greedy baselines | `--floorplan`/`--all`, `--checkpoint`, `--suite`, `--seeds`, `--n-rand`, `--out-csv`, `--out-json`, `--quick` |
| `train.py` | Train a new policy | `--floorplan`/`--all`, `--updates`, `--steps`, `--device`, `--resume`, `--checkpoint-out` |
| `summarize_results.py` | Rebuild `results/summary.json` from a benchmark CSV | `--csv`, `--json` |
| `package_submission.sh` | Build and validate the submission zip | none |

## Common examples

```bash
# What can I run?
uv run python scripts/predict.py --list-floorplans
uv run python scripts/predict.py --list-checkpoints

# One floorplan with an explicit checkpoint
uv run python scripts/predict.py \
  --floorplan Style_1/fp_002 \
  --checkpoint checkpoints/best_hotspot_mapper.pt \
  --seed 4 --json /tmp/mapping.json

# One floorplan, selected suites, custom checkpoint
uv run python scripts/evaluate.py \
  --floorplan Style_2/fp_003 \
  --checkpoint checkpoints/best_hotspot_mapper.pt \
  --suite mixed heavy_stress --seeds 3 --n-rand 10

# Full benchmark
uv run python scripts/evaluate.py --all

# Train (fast smoke)
uv run python scripts/train.py \
  --floorplan Style_1/fp_001 --updates 5 --steps 64 --baseline-samples 3
```

`--floorplan` accepts a catalog key (`Style_3/fp_001`), a bare folder name
(`fp_001`), or a path to any `.flp`. `--workloads` accepts `random` or a
`.json`/`.npy`/`.csv` file with `N` rows of `[E_power, P_power]`.
