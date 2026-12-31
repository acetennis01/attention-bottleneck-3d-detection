"""Absent camera content must not silently turn averaging into LiDAR fallback."""

import pytest
import torch
from torch import nn

from projects.myfusion.tools.camera_absence import AverageCameraAbsence
from test_nuscenes_camera_v2 import build, inputs


def test_absence_is_image_independent_but_retains_the_trained_residual():
    torch.manual_seed(19)
    model = build().eval()
    nn.init.normal_(model.bev_residual.weight, std=.03)
    nn.init.constant_(model.aligned_camera_norm.bias, .4)
    image, lidar, meta = inputs()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    clean = model(image, lidar, **meta)['bev_features']
    intervention = AverageCameraAbsence(model)
    try:
        out = model(image, lidar, **meta)
        other = model(image * 9 + 7, lidar, **meta)
        attention = model(image, lidar, **meta, return_attention=True)['attention']
        assert torch.equal(out['bev_features'], other['bev_features'])
        assert not torch.equal(out['bev_features'], lidar)
        assert not out['image_valid_mask'].any()
        assert out['aligned_image_rms'].item() == 0
        assert not attention['image_view_height_weights'].any()
        assert out['lidar_token_keep_mask'].all()
        assert intervention.calls == 3
        for key, value in model.state_dict().items():
            assert torch.equal(value, before[key]), key
    finally:
        intervention.remove()
    assert '_aligned_image_tokens' not in model.__dict__
    assert torch.equal(model(image, lidar, **meta)['bev_features'], clean)


def test_absence_is_evaluation_only_and_removal_is_idempotent():
    model = build().train()
    with pytest.raises(ValueError, match='evaluation-only'):
        AverageCameraAbsence(model)
    model.eval()
    intervention = AverageCameraAbsence(model)
    model.train()
    image, lidar, meta = inputs()
    with pytest.raises(RuntimeError, match='during training'):
        model(image, lidar, **meta)
    intervention.remove()
    intervention.remove()
