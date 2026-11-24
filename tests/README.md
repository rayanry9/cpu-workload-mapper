# Test suite

Run everything:

```bash
uv run pytest
```

The suite is split into fast unit tests and integration tests that use the
real HotSpot binary (skipped automatically if `extern/HotSpot/hotspot` is
missing).

| File | What it verifies |
| --- | --- |
| `test_floorplan.py` | All 23 floorplans parse, 2 P + 6 E cores, normalization, LCF inference, catalog resolution, malformed files |
| `test_env.py` | Action masks, invalid actions, P/E power selection, terminal reward, observation shapes, caching, scenario validation |
| `test_model.py` | Forward shapes, masking, padding, variable core counts, save/load determinism, released checkpoint |
| `test_ppo.py` | GAE against a hand-computed example, padding, tiny end-to-end training/checkpoint |
| `test_evaluate.py` | Valid permutations, greedy/random baselines, suite construction, inference, summary/CSV/JSON I/O, workload files |
| `test_thermal_integration.py` | Real HotSpot solves, reproducibility, monotonicity with power, error handling |
| `test_cli_end_to_end.py` | `predict`/`evaluate` CLIs, list commands, JSON output, released checkpoint, `--quick` benchmark |
| `test_results.py` | Committed benchmark CSV/JSON are complete and internally consistent |

Useful targeted commands:

```bash
uv run pytest tests/test_env.py -q
uv run pytest -k "not thermal and not cli" -q      # no HotSpot needed
uv run pytest tests/test_thermal_integration.py -v
```

The release packaging script extracts the zip into a temporary directory and
runs this suite from the extracted copy.
