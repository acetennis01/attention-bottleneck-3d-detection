"""Quality diagnostics must not unfreeze models or miss the old collapse."""

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from projects.myfusion.hooks.reliability_training_monitor import (
    collapse_sensors, evaluation_modes)


def test_diagnostic_modes_restore_frozen_children_even_after_error():
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2)).train()
    model[1].eval()
    expected = [module.training for module in model.modules()]
    with pytest.raises(RuntimeError):
        with evaluation_modes(model):
            assert not any(module.training for module in model.modules())
            raise RuntimeError('probe failed')
    assert [module.training for module in model.modules()] == expected


def test_guard_detects_the_archived_pilot_lidar_collapse():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root/'results/sensor_reliability_20261120/comparison.json').read_text())
    cases = [row for row in data['results'] if row['arm'] == 'guided']
    assert len(cases) == 13
    assert 'lidar' in collapse_sensors(cases)


def test_guard_accepts_scores_that_follow_the_degradation():
    cases = []
    for condition in ('clean', 'camera_dim', 'camera_blur', 'lidar_dropout', 'lidar_noise'):
        for severity in ([0.] if condition == 'clean' else [.25, .5, .75]):
            quality = [1., 1.]
            if condition != 'clean':
                quality[0 if condition.startswith('camera_') else 1] = 1-severity
            cases.append(dict(condition=condition, mean_quality=quality, quality_mae=[0., 0.]))
    assert collapse_sensors(cases) == []
