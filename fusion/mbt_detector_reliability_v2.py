"""KITTI reliability V2: observed density at inference, labels only in loss."""

import math

import torch
from mmdet3d.registry import MODELS

from .mbt_detector_camera_v2 import CameraFocusedMBTBEVFusionDetectorV2
from .reliability_features import balanced_quality_bce, lidar_density_statistics


@MODELS.register_module()
class ReliabilityMBTDetectorV2(CameraFocusedMBTBEVFusionDetectorV2):
    def __init__(self, reliability_loss_weight=.1, clean_target_probability=.625, **kwargs):
        super().__init__(**kwargs)
        if not math.isfinite(reliability_loss_weight) or reliability_loss_weight < 0:
            raise ValueError('reliability_loss_weight must be finite and nonnegative')
        if not math.isfinite(clean_target_probability) or not 0 < clean_target_probability < 1:
            raise ValueError('Invalid clean target probability')
        self.reliability_loss_weight = float(reliability_loss_weight)
        self.clean_target_probability = float(clean_target_probability)

    def extract_feat(self, batch_inputs_dict, batch_data_samples=None, return_fusion_output=False):
        images, voxels = batch_inputs_dict.get('imgs'), batch_inputs_dict.get('voxels')
        points = batch_inputs_dict.get('points')
        if images is None or voxels is None or points is None:
            raise KeyError('Reliability V2 requires images, voxels and observed points')
        if len(points) != len(images):
            raise ValueError('Point and image batch sizes must match')
        # PillarFeatureNet can modify voxel values in place. Inspect density first.
        density = lidar_density_statistics(points, voxels)
        image_features = self.extract_img_feat(images)
        lidar_features = self.extract_pts_feat(voxels, len(images))
        output = self.fusion_module(image_features, lidar_features,
                                    lidar_density=density,
                                    **self._projection_metadata(batch_data_samples, images))
        features = (output['bev_features'],)
        return (features, output) if return_fusion_output else features

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        features, output = self.extract_feat(batch_inputs_dict, batch_data_samples,
                                             return_fusion_output=True)
        losses = self.bbox_head.loss(features, batch_data_samples)
        if self.camera_aux_loss_weight > 0:
            losses['loss_camera_aux'] = self.camera_aux_loss_weight * self._camera_auxiliary_loss(
                output, batch_data_samples)
        logits = output['modality_quality_logits']
        targets = logits.new_tensor([sample.metainfo['modality_quality_target']
                                     for sample in batch_data_samples])
        losses['loss_reliability'] = self.reliability_loss_weight * balanced_quality_bce(
            logits, targets, self.clean_target_probability)
        return losses
