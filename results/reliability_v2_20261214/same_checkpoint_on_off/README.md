# KITTI reliability guidance on/off

Same epoch-20 checkpoints, seed 0, and 3,769 validation frames per condition. Scores are overall moderate 3D AP40. Δ is guidance **on minus off**, in AP points.

| Condition | Severity | Guided training (off → on) | Δ | Unguided training (off → on) | Δ |
|---|---:|---:|---:|---:|---:|
| Clean | 0.00 | 41.45 → 41.54 | +0.09 | 40.97 → 41.01 | +0.04 |
| Camera dim | 0.25 | 41.64 → 41.63 | -0.01 | 40.76 → 40.80 | +0.03 |
| Camera dim | 0.50 | 41.72 → 41.74 | +0.02 | 40.80 → 40.77 | -0.03 |
| Camera dim | 0.75 | 41.72 → 41.72 | 0.00 | 40.88 → 40.86 | -0.02 |
| Camera blur | 0.25 | 41.24 → 41.29 | +0.05 | 40.03 → 40.33 | +0.30 |
| Camera blur | 0.50 | 40.65 → 40.71 | +0.06 | 40.20 → 39.81 | -0.39 |
| Camera blur | 0.75 | 40.52 → 40.55 | +0.03 | 40.02 → 39.57 | -0.45 |
| LiDAR dropout | 0.25 | 40.15 → 40.12 | -0.04 | 39.62 → 39.60 | -0.02 |
| LiDAR dropout | 0.50 | 36.28 → 36.46 | +0.19 | 35.77 → 35.69 | -0.08 |
| LiDAR dropout | 0.75 | 28.36 → 29.20 | +0.83 | 28.42 → 28.15 | -0.26 |
| LiDAR noise | 0.25 | 37.31 → 37.46 | +0.15 | 36.98 → 37.02 | +0.04 |
| LiDAR noise | 0.50 | 26.51 → 26.90 | +0.39 | 26.35 → 26.46 | +0.11 |
| LiDAR noise | 0.75 | 15.89 → 16.33 | +0.44 | 16.01 → 16.00 | -0.02 |

**Mean change across 13 conditions** was **+0.17 AP** after guided training (10 improved) and **−0.06 AP** after unguided training (5 improved). Deltas use unrounded scores.

[Exact metrics](comparison.json) · [Protocol](plan.json) · [Preflight](preflight.json) · [Completion record](queue_status.json)
