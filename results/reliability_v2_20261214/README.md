# KITTI reliability V2 results

Full validation: **3,769 frames**. Moderate 3D AP40 averaged over Car, Pedestrian and Cyclist.
Both arms: seed 0, 40 epochs; best clean-validation checkpoint **epoch 20**, fixed across conditions.

| Condition | Severity | LiDAR-only | Unguided | Guided |
|---|---:|---:|---:|---:|
| Clean | 0.00 | 38.69 | 40.97 | 41.54 |
| Camera dim | 0.25 | 38.69 | 40.76 | 41.63 |
| Camera dim | 0.50 | 38.69 | 40.80 | 41.74 |
| Camera dim | 0.75 | 38.69 | 40.88 | 41.72 |
| Camera blur | 0.25 | 38.69 | 40.03 | 41.29 |
| Camera blur | 0.50 | 38.69 | 40.20 | 40.71 |
| Camera blur | 0.75 | 38.69 | 40.02 | 40.55 |
| LiDAR dropout | 0.25 | 37.33 | 39.62 | 40.12 |
| LiDAR dropout | 0.50 | 32.28 | 35.77 | 36.46 |
| LiDAR dropout | 0.75 | 23.93 | 28.42 | 29.20 |
| LiDAR noise | 0.25 | 33.13 | 36.98 | 37.46 |
| LiDAR noise | 0.50 | 21.75 | 26.35 | 26.90 |
| LiDAR noise | 0.75 | 12.30 | 16.01 | 16.33 |

Guided exceeds unguided in **13/13 conditions** (mean **+0.68 AP points** across this grid).
Under severe LiDAR noise, predicted LiDAR quality falls **0.98 → 0.25** and the mean camera gate rises **0.24 → 0.35**.
Camera dimming remains weakly estimated: quality **0.88 → 0.79** at severity 0.75 (synthetic target 0.25).

LiDAR-only camera-corruption entries reuse the identical clean input. Single seed; synthetic corruptions only.

[Same-checkpoint guidance on/off](same_checkpoint_on_off/README.md) compares both settings on each epoch-20 checkpoint.

[Reliability follow-up](../reliability_v2_followup_20261230/README.md) covers score controls, new training seeds and held-out LiDAR noise.

[Exact 3D/BEV, per-class and quality metrics](evaluation/comparison.json) · [Training histories](training/) · [Resolved configs](configs/) · [Hashes](provenance.json) · [Implementation and reproduction](../../docs/RELIABILITY_V2.md)
