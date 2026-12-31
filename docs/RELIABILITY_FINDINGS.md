# What ABFuse shows about sensor reliability

ABFuse combines camera and LiDAR updates through shared bottleneck tokens. Reliability V2 adds predicted sensor-quality scores to the learned gate that mixes those updates. When the LiDAR score falls relative to the camera score, the gate gives the camera update more weight. A separate fallback bypasses fusion when an availability flag marks every camera as missing. [Architecture](RELIABILITY_V2.md)

| What we tested | What it shows |
|---|---|
| **Known camera absence on nuScenes.** Marked every camera unavailable on all 6,019 validation frames. | The gated model returned the original LiDAR features and matched LiDAR-only detection scores. The fallback depends on the supplied flag. [Camera results](../results/part_b_20261109/README.md#nuscenes-transfusionswin-gated-fusion) |
| **Adaptive weighting on KITTI.** Trained matched guided and unguided models across three seeds. On each guided checkpoint, compared frame-by-frame scores with a fixed adjustment, using the same corrupted frames. | For the original independent LiDAR noise, predicted scores beat the fixed adjustment on all three seeds at moderate and severe levels, averaging **+0.17** and **+0.11** moderate 3D AP₄₀ points. Point dropout gave mixed results. [KITTI results](../results/reliability_v2_followup_20261230/README.md) |
| **Held-out correlated LiDAR noise on KITTI.** Compared predicted scores, fixed adjustment, and guidance off on the same checkpoints. | All three performed about the same. Relative to guidance off, predicted scored **−0.020 AP₄₀** and fixed scored **+0.008** on average. Guidance off retains the learned bottleneck gate. [Held-out comparison](../results/reliability_v2_followup_20261230/heldout_guidance_off/comparison.json) |

The evidence supports explicit camera-loss fallback and a modest detection benefit from adaptive weighting for the original noise pattern. The held-out result limits that claim to the tested condition.
