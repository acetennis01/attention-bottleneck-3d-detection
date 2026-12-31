# KITTI reliability V2 follow-up

All evaluations used the 3,769-frame KITTI validation split and the best clean checkpoint for each training run. Scores below are moderate 3D AP₄₀ points. Predicted and fixed comparisons use the same checkpoint and inputs.

| Experiment | New passes | Result |
|---|---:|---|
| Predicted vs. shuffled and synthetic severity scores ([guided](score_controls/guided.json), [unguided](score_controls/unguided.json)) | 52 | Guided predicted scores beat each control by **0.12** AP points on average. |
| [Five-shuffle LiDAR repeat](shuffle_repeat/comparison.json) | 36 | Seed 0 predicted scores gained **0.18** over the shuffled mean and **0.108** over the fixed adjustment. |
| [LiDAR replication](lidar_multiseed/comparison.json) | 36 | Predicted minus fixed averaged **+0.008** for seed 1 and **+0.009** for seed 2. |
| [Held-out correlated range noise](heldout_range_noise/comparison.json) | 12 | Predicted minus fixed averaged **−0.028** across three seeds and two severities. |
| [Held-out guidance-off control](heldout_guidance_off/comparison.json) | 6 | Relative to guidance off, predicted averaged **−0.020** and fixed averaged **+0.008**. |

Under the original independent noise, predicted scores beat the fixed adjustment on all three seeds at moderate and severe levels, by **+0.17** and **+0.11** points on average. The held-out experiment does not support a general detection gain from adaptive weighting.

[Training records and resolved configs](multiseed_training/) · [Report hashes](provenance.json) · [Original V2 results](../reliability_v2_20261214/README.md)
