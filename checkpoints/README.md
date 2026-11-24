# Checkpoints

| File | Description |
| --- | --- |
| `best_hotspot_mapper.pt` | Released policy: lowest mean episode `T_max` seen during the reported training run (200 PPO updates). Plain `state_dict`; the loader infers the architecture. |
| `hotspot_mapper_policy.pt` | Optional final weights written by `scripts/train.py` after the last update. Not included by default. |

Load with:

```python
from workload_mapper.model import load_policy
policy = load_policy("checkpoints/best_hotspot_mapper.pt", device="cpu")
```

or test it from the command line:

```bash
uv run python scripts/predict.py \
  --checkpoint checkpoints/best_hotspot_mapper.pt \
  --floorplan Style_3/fp_001
```
