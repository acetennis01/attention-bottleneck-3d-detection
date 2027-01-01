# What ABFuse shows about sensor reliability

ABFuse handles **known camera absence** with a LiDAR bypass. The **Reliability V2 follow-up** tests a different question: whether estimating sensor quality from the input helps ABFuse adjust its fusion when both sensors are still supplying data. The camera-absence evidence comes from nuScenes. The learned quality results come from KITTI.

## How reliability fits into ABFuse

At each fusion layer, the camera and LiDAR branches propose updates to a shared set of bottleneck tokens. The learned gate sets the camera's share of each token update. LiDAR reads the fused tokens back into its bird's-eye-view (BEV) features before detection.

Reliability V2 predicts one quality score per sensor and frame. It reads camera feature statistics and LiDAR feature statistics plus point and voxel density. Each token's gate receives an extra bias proportional to `log(q_camera / q_lidar)`. If LiDAR quality falls relative to camera quality, that bias gives the camera update more weight. The ordinary learned gate remains active when reliability guidance is off. The detector still uses LiDAR as its reference modality. [Architecture and training details](RELIABILITY_V2.md)

## Known camera absence on nuScenes

We evaluated one gated checkpoint on **6,019 validation frames** with all cameras explicitly marked unavailable. ABFuse bypassed the fusion update and returned the original LiDAR BEV features exactly on every frame. Its **64.43 mAP and 69.24 NDS** matched the LiDAR-only baseline within the reported tolerance. Black and shuffled images remained marked available, and their detection scores fell below the LiDAR-only baseline. The bypass therefore establishes fallback given a supplied availability flag. It does not measure automatic failure detection. [nuScenes evaluation](../results/part_b_20261109/README.md#nuscenes-transfusionswin-gated-fusion)

## Learned quality guidance on KITTI

We trained **six models**, a guided and unguided pair for each of three seeds. Within a pair, the models shared an initializer, a 40-epoch budget, and the same corruption recipe: camera dimming and blur, LiDAR point dropout, and independent noise on the LiDAR coordinates. Both models learned quality scores using targets of 1 for a clean sensor and `1 − severity` for the degraded sensor. The guided model fed the scores into its gate during training. The unguided model trained with the guidance strength set to zero. LiDAR backbone and detection-head weights stayed frozen. [Training records](../results/reliability_v2_followup_20261230/multiseed_training/)

We selected each model by its best clean validation score, then held that checkpoint fixed across corruptions on all **3,769 KITTI validation frames**. The inference controls answer different questions:

| Control | What it tests |
|---|---|
| **Guidance off** | Does the quality adjustment help beyond the same checkpoint's learned bottleneck gate? |
| **Shuffled scores** | Does it matter which frame gets which scores? Shuffling within each corruption condition preserves the score distribution and keeps each camera/LiDAR score pair together. |
| **Fixed adjustment** | Does frame-level adaptation help beyond one bias for the whole condition? Every frame gets the mean predicted log-quality ratio for its condition. |
| **Known synthetic severity** | How do predicted scores compare with the training target applied directly at inference? |

[Same-checkpoint on/off results](../results/reliability_v2_20261214/same_checkpoint_on_off/README.md) · [Score controls and replication](../results/reliability_v2_followup_20261230/README.md)

## Detection results and interpretation

All differences below are in **KITTI moderate 3D AP₄₀ points**. The guided-versus-unguided column compares separately trained models. The predicted-versus-fixed columns compare settings on the **same guided checkpoint**.

| Seed | Guided − unguided, six LiDAR conditions | Predicted − fixed, six LiDAR conditions | Predicted − fixed, moderate independent noise | Predicted − fixed, severe independent noise |
|---|---:|---:|---:|---:|
| 0 | +0.552 | +0.108 | +0.257 | +0.147 |
| 1 | −1.026 | +0.008 | +0.190 | +0.128 |
| 2 | +0.545 | +0.009 | +0.070 | +0.050 |

Guided training was mixed across seeds. Frame-level guidance did help for **moderate and severe independent LiDAR noise** on every seed, averaging **+0.17** and **+0.11** points over the fixed adjustment. Point dropout gave mixed results. The gate responded in the expected direction: for seed 0, severe independent noise reduced the mean LiDAR quality score from **0.98 to 0.25** and raised the mean camera gate weight from **0.24 to 0.35**. [Seed 0 scores](../results/reliability_v2_20261214/evaluation/comparison.json) · [Multi-seed comparison](../results/reliability_v2_followup_20261230/lidar_multiseed/comparison.json)

Under **held-out correlated range noise**, nearby returns shifted together along their beams. Across three seeds and two severities, predicted guidance averaged **−0.020** points relative to guidance off, and the fixed adjustment averaged **+0.008**. This experiment found little detection benefit from either adjustment under that new noise pattern. [Held-out comparison](../results/reliability_v2_followup_20261230/heldout_guidance_off/comparison.json)

## Suggested wording for the paper

> When all cameras were explicitly marked unavailable on nuScenes, ABFuse preserved the original LiDAR features and matched LiDAR-only detection performance. In a separate KITTI study, quality-guided fusion improved moderate 3D AP₄₀ over a fixed per-condition adjustment under moderate and severe independent LiDAR noise on all three training seeds. Its gains did not carry over to held-out correlated range noise, where predicted guidance, fixed guidance, and guidance off produced similar detection accuracy.
