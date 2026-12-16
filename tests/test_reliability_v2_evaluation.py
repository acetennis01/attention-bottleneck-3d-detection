"""Evaluation selects clean checkpoints and keeps corruption labels out of inference."""

from mmengine.config import Config
import pytest

from projects.myfusion.tools.evaluate_reliability_v2 import best_clean, config_for, jobs, planned_jobs


def test_checkpoint_selection_uses_clean_peak_not_last_epoch():
    lines = [f'Epoch(val) [{e}][3769/3769] KITTI/Overall_3D_AP40_moderate: '
             f'{42.5 if e == 20 else 38.0}' for e in range(2, 41, 2)]
    assert best_clean('\n'.join(lines)) == (20, 42.5)
    with pytest.raises(ValueError):
        best_clean('\n'.join(lines[:-1]))


def test_both_models_cover_full_grid_with_independent_lidar_reference():
    work = jobs()
    assert len(set(work)) == 33
    for arm in ('guided', 'unguided'):
        assert len([j for j in work if j[0] == arm]) == 13
    assert len([j for j in work if j[0] == 'lidar']) == 7
    assert not any(a == 'lidar' and c.startswith('camera_') for a, c, s in work)


def test_eval_pipeline_strips_labels_and_keeps_guidance_arm(tmp_path):
    path = tmp_path/'trained.py'
    cfg = Config(dict(
        model=dict(img_backbone=dict(init_cfg=None), fusion_module=dict(
            camera_drop_prob=0., reliability_strength=1., camera_mode='present')),
        test_dataloader=dict(dataset=dict(pipeline=[dict(type='LoadPointsFromFile'),
            dict(type='Pack3DDetInputs', meta_keys=('sample_idx', 'lidar2img'))]),
            sampler=dict(shuffle=False)),
        default_hooks=dict(logger=dict(interval=100)), test_evaluator=dict(),
    ))
    cfg.dump(path)
    record = dict(arms={a: dict(config=str(path), checkpoint='/not/loaded.pth')
                         for a in ('guided', 'lidar')})
    result = config_for(record, 'guided', 'camera_dim', .75, tmp_path/'output')
    pipeline = result.test_dataloader.dataset.pipeline
    assert pipeline[-2].condition == 'camera_dim' and pipeline[-2].severity == .75
    assert pipeline[-1].meta_keys == ('sample_idx', 'lidar2img')
    assert result.model.fusion_module.reliability_strength == 1.
    assert result.model.fusion_module.camera_mode == 'present'
    assert result.custom_hooks == []
    assert Config.fromfile(path).to_dict() == cfg.to_dict()
    bypass = config_for(record, 'lidar', 'lidar_noise', .5, tmp_path/'baseline')
    assert bypass.model.fusion_module.camera_mode == 'missing'


@pytest.mark.parametrize('arm,native,switched', [('guided', 1., 0.), ('unguided', 0., 1.)])
def test_switch_changes_only_guidance_strength_not_checkpoint_or_inputs(tmp_path, arm, native, switched):
    path = tmp_path/'trained.py'
    Config(dict(model=dict(img_backbone=dict(init_cfg=None), fusion_module=dict(
        camera_drop_prob=0., reliability_strength=native, camera_mode='present')),
        test_dataloader=dict(dataset=dict(pipeline=[dict(type='LoadPointsFromFile'),
            dict(type='Pack3DDetInputs', meta_keys=('sample_idx', 'lidar2img'))]),
            sampler=dict(shuffle=False)), default_hooks=dict(logger=dict(interval=100)),
        test_evaluator=dict())).dump(path)
    entry = dict(config=str(path), checkpoint='/same/weights.pth')
    record = dict(arms={arm: entry})
    original = config_for(record, arm, 'lidar_noise', .75, tmp_path/'output').to_dict()
    entry.update(native_reliability_strength=native, evaluation_reliability_strength=switched)
    candidate = config_for(record, arm, 'lidar_noise', .75, tmp_path/'output').to_dict()
    assert original['model']['fusion_module'].pop('reliability_strength') == native
    assert candidate['model']['fusion_module'].pop('reliability_strength') == switched
    assert original == candidate


def test_switch_queue_covers_both_crossed_arms_without_baseline_or_duplicate_jobs():
    record = dict(jobs=[dict(arm=a, condition=c, severity=s) for a, c, s in jobs() if a != 'lidar'])
    assert len(planned_jobs(record)) == 26
    record['jobs'].append(record['jobs'][0])
    with pytest.raises(ValueError):
        planned_jobs(record)
