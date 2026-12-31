# Averaged nuScenes camera-absence evaluation

Protocol prepared November 22, 2026 to fill the unevaluated averaged-model
camera-absence entry. This is inference only, with no retraining.

Completed on all 6,019 validation frames: **63.61872939 mAP / 68.85660919 NDS (%)**. [Results and checksummed evidence](../results/nuscenes_average_absence_20261122/README.md).

## Fixed model and intervention

Use the historical TransFusion-L / nuImages Swin-Tiny averaged B8 model,
selected at microbatch 110,000 by validation NDS. Its checkpoint SHA-256 is
`e87fb58195ed7ef692eb9b3f6193727a6c811de73c3125bd03c0ffe5bca8156e`.
The archived resolved config is
`results/saved_configs/nuscenes_transfusion_swint_b8.py`, SHA-256
`481151d36551249cadc862c4dd99ea9683a828f231806fc05563e2b835da8a2e`.
Its previously measured clean mAP/NDS are 64.79498295 / 69.38973585 percent.

`--mode missing --missing-policy zero_camera_content` marks all six camera
views unavailable at the geometric sampler, excludes all view/height candidates,
and sets aligned camera content to zero after normalization (including its
learned bias). Positional/modality embeddings, both transformer branches,
arithmetic averaging and the trained LiDAR residual update remain unchanged.
The temporary intervention changes no parameters or state-dictionary keys.

This differs from black pixels: camera encoder responses to black images are
not generally zero. It also differs from adding the gated model's bypass to
the averaged model: no new bypass is added. Image files are still loaded and
encoded, as in the existing gated absence evaluation; missing files are not
supported by either evaluation pipeline.

## Verification and execution

The regression suite checks camera independence, zero candidate weights, retained
residuals, unchanged state tensors, exact restoration of clean computation and
separation from the gated model's native fallback. A one-real-sample preflight
checks the same properties before full validation. All 6,019 validation frames
must pass the intervention checks, preserve LiDAR masking-disabled evaluation,
and produce the exact expected sample-token set. Checkpoint bytes are verified
before and after evaluation. Optimizer updates remain zero.

Run from an isolated MMDetection3D root with this project at `projects/myfusion`,
using a new output directory for each attempt:

```bash
python projects/myfusion/tools/evaluate_nuscenes_camera_case.py \
  --config projects/myfusion/results/saved_configs/nuscenes_transfusion_swint_b8.py \
  --checkpoint '/path/to/averaged-best-NDS-iter-110000.pth' \
  --mode missing --missing-policy zero_camera_content \
  --preflight-only --work-dir work_dirs/average_absence_preflight

python projects/myfusion/tools/evaluate_nuscenes_camera_case.py \
  --config projects/myfusion/results/saved_configs/nuscenes_transfusion_swint_b8.py \
  --checkpoint '/path/to/averaged-best-NDS-iter-110000.pth' \
  --mode missing --missing-policy zero_camera_content \
  --work-dir work_dirs/average_absence_full_validation
```

The existing `--mode missing` default remains the gated model's native fallback.
The averaged model requires the explicitly named zero-content policy above.
Comparison with gated absence evaluates the respective absence handling together
with the trained models; any gap cannot be attributed to bottleneck gating alone.
Do not substitute an assumed LiDAR-baseline or black-image score for the measured
averaged absence result.
