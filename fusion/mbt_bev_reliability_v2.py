"""Opt-in KITTI reliability architecture; old models/checkpoints are unchanged."""

import math

import torch
from mmdet3d.registry import MODELS

from .mbt_bev_gated import GatedCameraMBTBEVFusion
from .reliability_features import StandardizedQualityHead, spatial_statistics


@MODELS.register_module()
class ReliabilityGatedMBTBEVFusionV2(GatedCameraMBTBEVFusion):
    """Quality from pre-alignment camera features and LiDAR features+density.

    Only predicted input-degradation scores influence bottleneck gates. By
    default detection gradients cannot distort the quality scores, and quality
    supervision cannot distort sensor encoders. Semantic camera content still
    passes through the bottleneck; quality does not add a detector shortcut.
    """

    def __init__(self, reliability_strength=1., detach_quality_guidance=True, **kwargs):
        if not math.isfinite(reliability_strength) or reliability_strength < 0:
            raise ValueError('reliability_strength must be finite and nonnegative')
        if kwargs.get('camera_drop_prob', 0) != 0:
            raise ValueError('Use supervised sensor corruption instead of hidden camera dropout')
        if not kwargs.get('use_bottleneck_gate', True):
            raise ValueError('Reliability guidance requires the bottleneck gate')
        kwargs['camera_drop_prob'] = 0.
        super().__init__(**kwargs)
        self.reliability_strength = float(reliability_strength)
        self.detach_quality_guidance = bool(detach_quality_guidance)
        self.camera_reliability = StandardizedQualityHead(2 * self.image_projection.in_channels)
        self.lidar_reliability = StandardizedQualityHead(2 * self.lidar_projection.in_channels + 5)

    def forward(self, image_features, lidar_features, lidar2img=None,
                image_shapes=None, scale_factors=None, padded_image_shape=None,
                return_attention=False, camera_available=None, lidar_density=None):
        if image_features.ndim != 4 or lidar_features.ndim != 4:
            raise ValueError('KITTI reliability V2 requires BCHW sensor features')
        batch = len(lidar_features)
        if len(image_features) != batch or lidar_density is None or lidar_density.shape != (batch, 5):
            raise ValueError('Matching sensor batches and observed (B, 5) LiDAR density required')
        if any(x is None for x in (lidar2img, image_shapes, scale_factors, padded_image_shape)):
            raise ValueError('Calibration and image-size metadata required')
        available = torch.ones(batch, dtype=torch.bool, device=lidar_features.device)
        if camera_available is not None:
            if camera_available.dtype != torch.bool or camera_available.shape != (batch,):
                raise ValueError('camera_available must be Boolean shape (B,)')
            available = camera_available.to(available.device)
        if self.camera_mode == 'missing':
            available = torch.zeros_like(available)
        images = torch.where(available[:, None, None, None], image_features,
                              torch.zeros_like(image_features))
        camera_descriptor = spatial_statistics(images)
        lidar_descriptor = torch.cat((spatial_statistics(lidar_features),
                                       lidar_density.detach().float().to(lidar_features.device)), -1)
        quality_logits = torch.cat((self.camera_reliability(camera_descriptor),
                                    self.lidar_reliability(lidar_descriptor)), -1)
        quality = quality_logits.sigmoid()
        guidance = quality.detach() if self.detach_quality_guidance else quality
        aligned, valid, weights = self._aligned_image_tokens(
            images, lidar2img, image_shapes, scale_factors,
            padded_image_shape, return_sampling_weights=True)
        aligned = self.aligned_camera_norm(aligned)
        aligned = torch.where(available[:, None, None], aligned, torch.zeros_like(aligned))
        valid = valid & available[:, None, None]
        weights = torch.where(available.reshape(batch, *([1] * (weights.ndim - 1))),
                               weights, torch.zeros_like(weights))
        output = self._fuse_aligned_features(
            lidar_features, aligned, valid, weights, return_attention=return_attention,
            modality_quality=guidance)
        if self.bypass_missing:
            output['bev_features'] = torch.where(available[:, None, None, None],
                                                 output['bev_features'], lidar_features)
        output.update(modality_quality=quality, modality_quality_logits=quality_logits,
                      camera_available=available)
        return output

    def _combine_bottlenecks(self, image, lidar, layer_index, modality_quality=None):
        logits = self.bottleneck_gates[layer_index](torch.cat((lidar, image), -1))
        if self.reliability_strength == 0:
            gate = logits.sigmoid()
        else:
            if modality_quality is None or modality_quality.shape != (len(image), 2):
                raise ValueError('Predicted camera/LiDAR quality required')
            quality = modality_quality.clamp(1e-4, 1 - 1e-4)
            bias = quality[:, 0].log() - quality[:, 1].log()
            gate = (logits + self.reliability_strength * bias[:, None, None]).sigmoid()
        return gate * image + (1 - gate) * lidar
