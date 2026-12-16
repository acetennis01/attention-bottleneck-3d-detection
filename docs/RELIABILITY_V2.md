# Reliability V2: KITTI architecture and matched retraining

Updated December 15, 2026. Both seed-zero KITTI arms completed 40 epochs and
33 full-validation evaluations. [Compact results and exact reports](../results/reliability_v2_20261214/README.md).
This research configuration is separate from the submitted gated model and
November's six-epoch pilot.

## Changes

| Part | November pilot | V2 |
|---|---|---|
| Camera quality input | Aligned, normalized token mean/std | Camera feature mean/std before alignment |
| LiDAR quality input | Projected token mean/std | Original BEV feature mean/std plus five observed density descriptors |
| Descriptor scale | No separate standardization | Checkpointed running training mean/variance; frozen in validation/prediction |
| Initial quality | 0.9 | Neutral 0.5 for both sensors |
| Quality supervision | L1 severity regression | Stable soft-target BCE with fixed pristine/degraded mixture weights |
| Detection gradients into quality heads | Enabled | Detached by default; heads learn from their quality supervision |
| Encoder gradients from quality supervision | Enabled through descriptors | Detached descriptors; sensor learning still uses detection and camera auxiliary losses |

Density descriptors are log(1+point count), log(1+nonempty voxel count),
voxel occupancy mean/std, and nonempty-voxel/point ratio. They are computed
from actual inputs before PillarFeatureNet can modify voxel values in place.
Neither density extraction nor prediction reads corruption labels or severity.

Each layer keeps its learned token gate and adds the predicted quality bias:

```text
g = sigmoid(learned_gate_logit + strength * log(q_camera / q_lidar))
b_next = g * camera_bottleneck_update + (1-g) * lidar_bottleneck_update
```

Scores are bounded away from zero for the logarithm. Equal scores reproduce
ordinary gated exchange; strength zero disables reliability guidance. Semantic
camera content still travels through the bottleneck. No direct camera-to-head
shortcut, new residual-weight gate, or camera-only detector is added.

## Training objective and controls

The existing augmentation uses 25% clean frames; otherwise one of four
camera/LiDAR corruptions is selected uniformly, with Beta(2,2) severity.
Quality targets remain synthetic degradation scores, `1-severity` for the
affected sensor and 1 for the other. They are not calibrated probabilities
of correct detection. Per sensor, 62.5% of targets equal 1. BCE uses weights
0.8 for pristine targets and 4/3 for degraded targets, giving the two groups
equal expected weight under this specified mixture. If augmentation sampling
changes, `clean_target_probability` must be updated accordingly.

Both fresh arms start from the same pretrained LiDAR-only initializer and
ImageNet camera weights, with new camera-FPN/fusion/quality optimization:

- `configs/kitti_reliability_v2.py`: predicted quality guides bottleneck gates.
- `configs/kitti_reliability_v2_unguided.py`: same architecture, quality loss,
  initialization and corruptions; only guidance strength is zero.

Both retain R50/FPN, E256/B8/L4/H8, seed 0, 40 epochs, physical batch 6 and
accumulation 8. LiDAR/head parameters and normalization buffers remain frozen.
Camera/FPN, fusion and quality heads train; image-backbone stage/BN constraints
are inherited from the original recipe. Validation/test pipelines stay clean
and contain no quality labels. Use one selected clean-validation checkpoint
per arm across corruption evaluations; multiple seeds and held-out
corruption types remain planned experiments, not completed results.

## Execution

Run from the installed MMDetection3D root with this repository at
`projects/myfusion`. The inherited `load_from` must resolve to the verified
LiDAR epoch-28 checkpoint; do not initialize from the old reliability pilot.
Use a separate output directory for each run and seed.

```bash
# Bounded execution checks only; each uses 16 microbatches / 2 updates.
python projects/myfusion/tools/preflight_reliability_v2.py \
  --arm guided --work-dir work_dirs/reliability_v2_guided_preflight
python projects/myfusion/tools/preflight_reliability_v2.py \
  --arm unguided --work-dir work_dirs/reliability_v2_unguided_preflight

# Matched fresh training: unique output root; common full initializer.
python projects/myfusion/tools/run_reliability_v2_training.py plan \
  --root work_dirs/reliability_v2_new_seed0
python projects/myfusion/tools/run_reliability_v2_training.py queue \
  --root work_dirs/reliability_v2_new_seed0

# After both arms finish: pin best clean checkpoints, check inference, evaluate.
python projects/myfusion/tools/evaluate_reliability_v2.py plan \
  --training-root work_dirs/reliability_v2_new_seed0 \
  --output work_dirs/reliability_v2_new_corruptions
python projects/myfusion/tools/evaluate_reliability_v2.py smoke \
  --output work_dirs/reliability_v2_new_corruptions
python projects/myfusion/tools/evaluate_reliability_v2.py queue \
  --output work_dirs/reliability_v2_new_corruptions
```

The training queue runs guided then unguided, with preflights, an epoch-4
score-collapse probe and accumulation-aligned recovery checkpoints every four
epochs. Reusing `queue` resumes completed stages and aligned checkpoints;
it does not silently restart a crashed run without a recovery checkpoint.

Evaluation pins each arm's best clean overall moderate 3D AP40 checkpoint
(epoch 20 for both completed arms), then runs clean and four corruptions at
severities 0.25, 0.50 and 0.75 over all 3,769 validation frames. Seven matched
LiDAR-only cases bring the total to 33. Corruption randomness is fixed by sample
ID and seed 0. Targets and condition/severity metadata are excluded from model
inputs; scores are assessed externally. Reports include 3D/BEV AP, quality MAE,
mean camera gate, unchanged buffers and checkpoint/config/source hashes.
Completed cases are skipped on queue recovery; partial attempts are preserved.

The old `ReliabilityGatedMBTBEVFusion` and `ReliabilityMBTDetector` are preserved
for historical checkpoint reproduction. V2 is opt-in under new registry names;
its extra quality parameters and statistics require a V2 checkpoint for strict
reload. Normal old gated checkpoints continue to use their original classes.

## Verification

The completed-run source passed **239 regression tests, zero skips** before
publication. Both production preflights passed 32 microbatches / 4 disposable
updates. Evaluation preflight strictly loaded all three checkpoints and checked
66 predictions across the full condition grid, with no quality labels supplied
and no buffer updates. All 33 full-split reports and selected checkpoint hashes
were verified. [Publication checks](../results/reliability_v2_20261214/publication_checks.json).

The isolated proposed release passed **233 regression tests, zero skips**,
and both real-KITTI preflights passed 16 microbatches / 2 disposable updates.
Checks include frozen LiDAR tensors, strict reload, input-only prediction,
quality/detection gradient separation and exact explicit-absence fallback.
[Verification record](reliability_v2_validation_20261214.json). These checks
are not production training or benchmark AP.

## Limits

This implementation is single-camera KITTI only. The completed comparison uses
one seed and synthetic corruption types also seen during training. Camera
dimming scores remain poorly matched to the synthetic severity targets.
Better degradation prediction does not automatically imply better detection.
The existing known-camera-absence flag
still selects the exact LiDAR bypass; quality scores are not an automatic
availability signal. LiDAR must remain available, and complete LiDAR failure,
simultaneous sensor failures and a nuScenes V2 port are outside this change.
