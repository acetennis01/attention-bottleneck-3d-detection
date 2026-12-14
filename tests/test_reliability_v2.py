"""Reliability must see input degradation without target leakage or shortcuts."""

from copy import deepcopy
import math

import pytest
import torch
from torch import nn
from mmengine.config import Config

from projects.myfusion.fusion.mbt_bev_gated import GatedCameraMBTBEVFusion
from projects.myfusion.fusion.mbt_bev_reliability_v2 import ReliabilityGatedMBTBEVFusionV2
from projects.myfusion.fusion.reliability_features import (
    RunningFeatureStandardizer, StandardizedQualityHead, balanced_quality_bce,
    lidar_density_statistics, spatial_statistics)
from test_sensor_reliability import build, inputs
from pathlib import Path


def density(batch=1):
    return torch.tensor([[9., 7., 8., 2., .25]]).repeat(batch, 1)


def test_running_standardizer_matches_population_statistics_and_freezes_in_eval():
    norm = RunningFeatureStandardizer(2).train()
    data = torch.tensor([[1., 5.], [3., 9.], [8., 2.]])
    norm(data[:2])
    norm(data[2:])
    torch.testing.assert_close(norm.mean, data.mean(0))
    torch.testing.assert_close(norm.variance, data.var(0, unbiased=False))
    assert norm.count.item() == 3
    state = deepcopy(norm.state_dict())
    norm.eval()
    norm(torch.full((1, 2), 10000.))
    assert all(torch.equal(norm.state_dict()[key], value) for key, value in state.items())
    reloaded = RunningFeatureStandardizer(2).eval()
    reloaded.load_state_dict(state, strict=True)
    assert torch.equal(reloaded(data), norm(data))


def test_quality_head_starts_neutral_and_soft_bce_resists_all_good_collapse():
    head = StandardizedQualityHead(8).eval()
    assert torch.equal(head(torch.randn(4, 8)).sigmoid(), torch.full((4, 1), .5))
    # A distribution with 62.5% pristine targets does not have BCE optimum q=1.
    targets = torch.ones(8, 2)
    targets[:3] = .25
    bad = torch.full((8, 2), 10., requires_grad=True)
    high_loss = balanced_quality_bce(bad, targets)
    neutral_loss = balanced_quality_bce(torch.zeros_like(bad), targets)
    assert high_loss > neutral_loss
    high_loss.backward()
    assert torch.isfinite(bad.grad).all() and bad.grad.sum() > 0


def test_density_uses_observed_points_and_voxels_and_handles_empty_statistics():
    points = [torch.zeros(8, 4), torch.zeros(4, 4), torch.zeros(0, 4)]
    voxels = dict(num_points=torch.tensor([2, 3, 1]),
                  coors=torch.tensor([[0, 0, 1, 1], [0, 0, 2, 1], [1, 0, 0, 0]]))
    values = lidar_density_statistics(points, voxels)
    assert values.shape == (3, 5) and torch.isfinite(values).all()
    torch.testing.assert_close(values[0], torch.tensor([math.log(9), math.log(3), 2.5, .5, .25]))
    assert values[2].eq(0).all()
    reduced = lidar_density_statistics([points[0][:2]],
                                       dict(num_points=torch.tensor([1]),
                                            coors=torch.tensor([[0, 0, 0, 0]])))
    assert reduced[0, 0] < values[0, 0]


def test_neutral_v2_preserves_a_gated_checkpoint_and_exact_missing_fallback():
    original = build(GatedCameraMBTBEVFusion, camera_drop_prob=0).eval()
    nn.init.normal_(original.bev_residual.weight, std=.03)
    nn.init.normal_(original.bottleneck_gates[0].weight, std=.01)
    model = build(ReliabilityGatedMBTBEVFusionV2).eval()
    loaded = model.load_state_dict(original.state_dict(), strict=False)
    assert not loaded.unexpected_keys
    assert loaded.missing_keys and all(key.startswith(('camera_reliability.', 'lidar_reliability.'))
                                       for key in loaded.missing_keys)
    image, lidar, meta = inputs()
    with torch.no_grad():
        expected = original(image, lidar, **meta)['bev_features']
        out = model(image, lidar, lidar_density=density(), **meta)
        assert torch.equal(out['bev_features'], expected)
        assert torch.equal(out['modality_quality'], torch.full((1, 2), .5))
        model.camera_mode = 'missing'
        missing = model(torch.full_like(image, float('nan')), lidar,
                        lidar_density=density(), return_attention=True, **meta)
    assert torch.equal(missing['bev_features'], lidar)
    assert not missing['image_valid_mask'].any()
    assert not missing['attention']['image_height_weights'].any()


def test_guidance_moves_toward_the_better_sensor_and_control_disables_it():
    model = build(ReliabilityGatedMBTBEVFusionV2)
    camera, lidar = torch.ones(2, 4, 16), torch.zeros(2, 4, 16)
    quality = torch.tensor([[.1, .9], [.9, .1]])
    result = model._combine_bottlenecks(camera, lidar, 0, quality)
    torch.testing.assert_close(result[:, 0, 0], torch.tensor([.1, .9]))
    model.reliability_strength = 0
    assert model._combine_bottlenecks(camera, lidar, 0, quality).eq(.5).all()


def test_quality_supervision_and_detection_have_separate_gradient_paths():
    model = build(ReliabilityGatedMBTBEVFusionV2).eval()
    nn.init.normal_(model.bev_residual.weight, std=.03)
    image, lidar, meta = inputs()
    image.requires_grad_()
    out = model(image, lidar, lidar_density=density(), **meta)
    out['bev_features'].square().mean().backward()
    assert image.grad is not None and image.grad.abs().sum() > 0
    assert model.bottleneck_gates[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for head in (model.camera_reliability, model.lidar_reliability)
               for p in head.parameters())
    model.zero_grad(set_to_none=True)
    image.grad = None
    out = model(image, lidar, lidar_density=density(), **meta)
    balanced_quality_bce(out['modality_quality_logits'], torch.tensor([[.25, 1.]])).backward()
    assert image.grad is None
    assert all(head.layers[-1].bias.grad.abs().sum() > 0
               for head in (model.camera_reliability, model.lidar_reliability))
    assert spatial_statistics(image).requires_grad is False


def test_fresh_configs_differ_only_in_guidance_and_output_paths():
    root = Path(__file__).resolve().parents[1]/'configs'
    guided = Config.fromfile(root/'kitti_reliability_v2.py')
    control = Config.fromfile(root/'kitti_reliability_v2_unguided.py')
    assert guided.model.type == 'ReliabilityMBTDetectorV2'
    assert guided.model.fusion_module.reliability_strength == 1
    assert control.model.fusion_module.reliability_strength == 0
    a, b = guided.to_dict(), control.to_dict()
    b['model']['fusion_module']['reliability_strength'] = 1
    for cfg in (a, b):
        for name in ('work_dir', 'val_evaluator', 'test_evaluator'):cfg.pop(name)
    assert a == b
    assert guided.resume is False and 'pointpillars_lidar_control' in guided.load_from
    assert guided.train_cfg.max_epochs == guided.custom_hooks[0].freeze_epochs == 40
    assert guided.train_dataloader.batch_size == 6
    assert guided.optim_wrapper.accumulative_counts == 8
    assert guided.model.fusion_module.camera_drop_prob == 0
    pipeline = guided.train_dataloader.dataset.dataset.pipeline
    assert pipeline[-2].type == 'SensorReliabilityCorruption'
    assert 'modality_quality_target' in pipeline[-1].meta_keys
    assert not any(step.type == 'SensorReliabilityCorruption'
                   for step in guided.test_dataloader.dataset.pipeline)


@pytest.mark.parametrize('kwargs', [dict(reliability_strength=-1),
                                   dict(reliability_strength=float('nan')),
                                   dict(camera_drop_prob=.2), dict(use_bottleneck_gate=False)])
def test_invalid_reliability_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):build(ReliabilityGatedMBTBEVFusionV2, **kwargs)
