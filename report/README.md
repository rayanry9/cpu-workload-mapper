# Project report

This folder contains the final project report for the thermal workload
mapper, plus the earlier status report for reference.

| File | Description |
| --- | --- |
| `report.typ` | Final report source (Typst 0.14+) |
| `report.pdf` | Compiled final report |
| `archive/report2.typ` | Earlier status report source |
| `archive/report2.pdf` | Earlier status report PDF |

## Build

From the repository root (the report reads `../results/summary.json`, so the
project root must be the repository root):

```bash
typst compile --root . report/report.typ report/report.pdf
# or
make report
```

To rebuild on every save:

```bash
typst watch --root . report/report.typ report/report.pdf
```

From inside `report/`, use:

```bash
typst compile --root .. report.typ report.pdf
```

No external Typst packages are required; the report uses only the standard
library. The figures/tables are plain Typst and are computed from the
benchmark results committed under `../results/`.

## Where the numbers come from

The report's results section is derived from:

- `../results/all_test_results.csv` — one row per floorplan × suite, with
  random, greedy, and RL mean `T_max` (K), gains, and inference time.
- `../results/summary.json` — the same rows plus metadata (checkpoint hash,
  seed, library versions) and aggregate statistics.

Both are produced by the CLI from the released checkpoint:

```bash
cd ..
uv run python scripts/evaluate.py --all
```

The evaluation uses 23 sample floorplans (18 seen during the original
training, 5 held-out `Style_4` floorplans) × 4 workload suites × 5 sampled
workload sets, with 20 random mappings per workload.

## Content outline

1. Abstract and introduction
2. Background: HotSpot thermal model, P/E cores, RL/PPO, pointer networks
3. Problem formulation: sequential assignment MDP, action masking, reward
4. Implementation: parser, thermal runner, environment, policy, PPO, baselines
5. Experimental setup and verification method
6. Results: overall and per-suite tables, held-out floorplans, discussion
7. Limitations and future work
8. LLM-assistance disclosure, references

## Checklist before packaging

- [ ] Re-run `uv run python scripts/evaluate.py --all` if the checkpoint
      changed.
- [ ] Rebuild `report.pdf` after editing `report.typ`.
- [ ] Confirm the numbers in the report match `results/summary.json`.
- [ ] Run `bash ../scripts/package_submission.sh` to include the PDF.
