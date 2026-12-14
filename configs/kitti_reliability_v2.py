"""Fresh 40-epoch KITTI reliability V2 experiment; not the six-epoch pilot."""

_base_ = ['./kitti_gated_b8.py']

custom_imports = dict(imports=_base_.custom_imports.imports + [
    'projects.myfusion.fusion.mbt_bev_reliability_v2',
    'projects.myfusion.fusion.mbt_detector_reliability_v2',
    'projects.myfusion.transforms.sensor_reliability'], allow_failed_imports=False)

model = dict(
    type='ReliabilityMBTDetectorV2', reliability_loss_weight=.1,
    clean_target_probability=.625,
    fusion_module=dict(type='ReliabilityGatedMBTBEVFusionV2', camera_drop_prob=0.,
                       reliability_strength=1., detach_quality_guidance=True))

# Keep calibration metadata and add training-only synthetic severity targets.
# Test/validation pipelines stay clean and do not supply targets to prediction.
train_pipeline = _base_.train_pipeline[:-1] + [
    dict(type='SensorReliabilityCorruption', condition='random'),
    dict(type='Pack3DDetInputs', keys=['img', 'points', 'gt_bboxes_3d', 'gt_labels_3d'],
         meta_keys=('img_path', 'ori_shape', 'img_shape', 'lidar2img', 'depth2img',
                    'cam2img', 'pad_shape', 'scale_factor', 'flip',
                    'pcd_horizontal_flip', 'pcd_vertical_flip', 'box_mode_3d',
                    'box_type_3d', 'img_norm_cfg', 'num_pts_feats', 'pcd_trans',
                    'sample_idx', 'pcd_scale_factor', 'pcd_rotation',
                    'pcd_rotation_angle', 'lidar_path', 'transformation_3d_flow',
                    'trans_mat', 'affine_aug', 'modality_quality_target',
                    'sensor_condition', 'sensor_severity'))]
train_dataloader = dict(dataset=dict(dataset=dict(pipeline=train_pipeline)))

# Inherit ImageNet camera initialization, the matched LiDAR-only initializer,
# 40 epochs, batch 6 x accumulation 8, seed 0, and permanently frozen LiDAR/head.
# Both matched arms train their camera/FPN, fusion and quality heads afresh.
resume = False
work_dir = 'work_dirs/kitti_reliability_v2_guided_seed0'
val_evaluator = dict(pklfile_prefix=work_dir + '/val_predictions')
test_evaluator = dict(pklfile_prefix=work_dir + '/test_predictions')
