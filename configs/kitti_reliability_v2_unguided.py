"""Matched control: identical quality heads/loss, with gate guidance disabled."""

_base_ = ['./kitti_reliability_v2.py']

model = dict(fusion_module=dict(reliability_strength=0.))
work_dir = 'work_dirs/kitti_reliability_v2_unguided_seed0'
val_evaluator = dict(pklfile_prefix=work_dir + '/val_predictions')
test_evaluator = dict(pklfile_prefix=work_dir + '/test_predictions')
