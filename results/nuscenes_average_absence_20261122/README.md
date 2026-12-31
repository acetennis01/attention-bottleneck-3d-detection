# nuScenes averaged-model camera absence

Completed **November 22, 2026**: full **6,019-frame validation**, fixed best-NDS microbatch-110,000 averaged checkpoint; **zero training updates**.

| Camera condition | Averaged mAP / NDS (%) | Gated mAP / NDS (%) |
|---|---:|---:|
| Clean | 64.79 / 69.39 | 64.79 / 69.40 |
| Black pixels | 61.84 / 67.69 | 62.44 / 67.93 |
| Shuffled bundles | 63.37 / 68.67 | 63.75 / 68.83 |
| Explicit camera absence (new averaged result) | 63.62 / 68.86 | 64.43 / 69.24 |

**Missing averaged-model bar: 63.62 mAP** (NDS: **68.86**). Gated absence is higher by 0.81 mAP / 0.38 NDS points under the respective protocols.

**Protocol:** the averaged model has no native missing-camera bypass. All six view/height candidates are excluded, and aligned camera content is set to zero after normalization. Its trained arithmetic averaging, transformer branches, positional/modality embeddings and LiDAR residual remain active. The gated result uses its native explicit-availability bypass. This comparison includes different training and absence handling; it does **not** isolate gating. Both pipelines still load images; neither result establishes support for missing image files or automatic failure detection.

**Checks:** 225 regression tests passed; real-sample camera independence and exact clean-feature restoration passed. All 6,019 evaluation batches had zero camera content, with no added LiDAR bypass. The trained averaged residual remained nonzero; checkpoint bytes were unchanged. The evaluation exited successfully, and training queues remain stopped and disabled.

[Full comparison and precise scores](comparison.json) · [Evaluation report](metrics.json) · [Official devkit summary](metrics_summary.json) · [Preflight](preflight.json) · [Reproduction protocol](../../docs/NUSCENES_AVERAGE_ABSENCE.md) · [Checksums](provenance.json)

Clean/black/shuffled and gated absence scores are reused from the [November 9 comparison](../part_b_20261109/README.md); only the averaged absence entry is new. Raw predictions and checkpoints remain on the PC.
