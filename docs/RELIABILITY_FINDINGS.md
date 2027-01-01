# ABFuse reliability tests and results

## nuScenes: Known camera absence

- **Test:** Mark all cameras unavailable on 6,019 validation frames.
- **Result:** ABFuse returned the original LiDAR features exactly. Its **64.43% mAP and 69.24% NDS** matched the LiDAR-only baseline within tolerance.
- **Limit:** The bypass requires a supplied availability flag. Black and shuffled images remained marked available and scored below LiDAR-only. [nuScenes results](../results/part_b_20261109/README.md#nuscenes-transfusionswin-gated-fusion)

## KITTI: Quality-guided fusion

- **Training:** Three guided/unguided pairs, 40 epochs each. Each pair shared its initializer and corruption recipe (camera dimming/blur and LiDAR dropout/independent coordinate noise). Both learned quality targets of 1 for a clean sensor and `1 − severity` for a degraded sensor. The LiDAR backbone and detection head stayed frozen. Only the guided model added `log(q_camera / q_lidar)` to the learned gate's logit. [Training records](../results/reliability_v2_followup_20261230/multiseed_training/)
- **Testing:** Best clean checkpoint per run, fixed across corruptions on 3,769 validation frames. Compared predicted per-frame scores with a **fixed** adjustment (mean log-quality ratio per condition), **guidance off** (ordinary gate retained), **shuffled** score pairs within each condition, and scores from **known synthetic severity**. [Protocol and results](../results/reliability_v2_followup_20261230/README.md)

**Moderate 3D AP₄₀ differences.** Guided − unguided compares separately trained models. Predicted − fixed keeps the guided checkpoint unchanged.

| Seed | Guided − unguided, six LiDAR cases | Predicted − fixed, six LiDAR cases | Predicted − fixed, moderate independent noise | Predicted − fixed, severe independent noise |
|---|---:|---:|---:|---:|
| 0 | +0.552 | +0.108 | +0.257 | +0.147 |
| 1 | −1.026 | +0.008 | +0.190 | +0.128 |
| 2 | +0.545 | +0.009 | +0.070 | +0.050 |

- **Gate response:** Seed 0 mean LiDAR quality fell from **0.98 to 0.25** under severe independent noise. Camera weight rose from **0.24 to 0.35**. [Seed 0 scores](../results/reliability_v2_20261214/evaluation/comparison.json)
- **Score controls:** Seed 0 guided predicted scores beat shuffled and known-severity scores by **0.12 AP points each** on average across 13 conditions. The five-shuffle LiDAR repeat gave **+0.18** over the shuffled mean. [Score controls and repeat](../results/reliability_v2_followup_20261230/README.md)
- **Independent noise:** Predicted scores beat the fixed adjustment on all three seeds at moderate and severe levels, averaging **+0.17** and **+0.11** points. Point dropout and guided-versus-unguided results were mixed. [Multi-seed results](../results/reliability_v2_followup_20261230/lidar_multiseed/comparison.json)
- **Held-out correlated range noise:** Nearby returns shifted together along their beams. Averaged over three seeds and two severities, predicted guidance scored **−0.020** and fixed guidance **+0.008** relative to guidance off. Detection accuracy was effectively tied. [Held-out results](../results/reliability_v2_followup_20261230/heldout_guidance_off/comparison.json)
