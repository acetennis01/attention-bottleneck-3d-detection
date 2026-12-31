"""Evaluation-only camera-content removal for the historical averaged model.

No parameters, bottleneck arithmetic, or LiDAR residual paths are changed.
This intervention is separate from the gated model's explicit LiDAR bypass.
The normal image-loading pipeline still runs; absent files are not supported.
"""

import torch


class AverageCameraAbsence:
    """Temporarily remove all view candidates and their aligned content."""

    def __init__(self, fusion):
        if type(fusion).__name__ != 'NuScenesCameraFocusedMBTBEVFusionV2':
            raise ValueError('Expected the historical averaged six-view V2 model')
        if fusion.training:
            raise ValueError('Camera absence intervention is evaluation-only')
        self.fusion = fusion
        self.original = fusion._aligned_image_tokens
        self.had_override = '_aligned_image_tokens' in fusion.__dict__
        self.calls = 0
        self.active = True
        fusion._aligned_image_tokens = self.sample

    def sample(self, image_features, lidar2img, image_shapes, padded_image_shape,
               return_sampling_weights=False):
        if self.fusion.training:
            raise RuntimeError('Camera absence intervention cannot run during training')
        tokens, valid, weights = self.original(
            torch.zeros_like(image_features), lidar2img,
            torch.zeros_like(image_shapes), padded_image_shape,
            return_sampling_weights=True)
        if valid.any() or weights.any():
            raise RuntimeError('Unavailable camera views retained sampling weight')
        # Remove learned LayerNorm bias as well as image-dependent content.
        # Positional/modality embeddings and trained transformer updates remain.
        tokens = torch.zeros_like(tokens)
        self.calls += 1
        return (tokens, valid, weights) if return_sampling_weights else (tokens, valid)

    def remove(self):
        if self.active:
            if self.had_override:
                self.fusion._aligned_image_tokens = self.original
            else:
                del self.fusion._aligned_image_tokens
            self.active = False
