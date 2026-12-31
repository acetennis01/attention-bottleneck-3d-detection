"""Strict, full-validation camera corruption of a trained nuScenes detector.

No training hooks, optimizer, weight conversion, or architecture changes are
allowed. Black means zero RGB/BGR pixels BEFORE normalization, not zero features.
Shuffling replaces the complete six-camera bundle while retaining target-scene
LiDAR, annotations, and calibration. This is an OOD dependence test. Missing
uses an explicitly selected absence protocol, not an automatic black detector.
"""
import argparse
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from mmengine.config import Config
from mmengine.dataset import Compose, pseudo_collate
from mmengine.runner import Runner, set_random_seed
from mmengine.utils import import_modules_from_strings
from mmdet3d.utils import register_all_modules

from projects.myfusion.tools.camera_absence import AverageCameraAbsence


CORRUPTIONS = {'BlackImage', 'ShuffleNuScenesImagePaths'}


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def camera_pipeline(pipeline, mode, info_file, seed=0):
    result = deepcopy(pipeline)
    if any(step['type'] in CORRUPTIONS for step in result):
        raise ValueError('Use a clean source config, not an ablation config')
    if mode not in ('correct', 'black', 'shuffled', 'missing'):
        raise ValueError(mode)
    load = next((i for i, step in enumerate(result)
                 if step['type'].split('.')[-1] == 'LoadMultiViewImageFromFiles'), None)
    if load is None:
        raise ValueError('Six-camera image loader not found')
    if mode == 'shuffled':
        result.insert(load, dict(type='ShuffleNuScenesImagePaths',
                                info_file=str(info_file), seed=seed))
    elif mode == 'black':
        index = load + 1
        while index < len(result) and result[index]['type'] in ('MultiViewWrapper', 'Resize'):
            index += 1
        result.insert(index, dict(type='BlackImage'))
    return result


def configure_availability(fusion, mode, missing_policy='native_fallback'):
    """Keep corruption and known-absence interventions distinct."""
    if fusion.get('camera_mode', 'present') != 'present':
        raise ValueError('Use a source config with camera_mode=present')
    if mode == 'missing':
        if missing_policy == 'zero_camera_content':
            if fusion.get('type') != 'NuScenesCameraFocusedMBTBEVFusionV2':
                raise ValueError('Zero-content absence requires the historical averaged model')
            return
        if 'camera_mode' not in fusion or fusion.get('bypass_missing') is not True:
            raise ValueError('Missing mode requires explicit gated-model fallback')
        fusion['camera_mode'] = 'missing'


def check_availability(mode, inputs, result, missing_policy='native_fallback'):
    if mode == 'missing':
        if missing_policy == 'zero_camera_content':
            if result['image_valid_mask'].any() or result['aligned_image_rms'].item() != 0:
                raise RuntimeError('Missing-camera evaluation retained camera content')
            return
        if result['camera_available'].any():
            raise RuntimeError('Explicit missing mode retained an available camera')
        if not torch.equal(inputs[1], result['bev_features']):
            raise RuntimeError('Missing mode did not preserve the exact LiDAR BEV')
    elif 'camera_available' in result and not result['camera_available'].all():
        raise RuntimeError('Corruption evaluation unexpectedly triggered fallback')


def check_camera_inputs(dataset, clean_pipeline, info_file):
    """Check actual pixels and unchanged points/calibration on one real sample."""
    info = dataset.get_data_info(0)
    reference = Compose(clean_pipeline)(deepcopy(info))
    reference_meta = reference['data_samples'].metainfo
    assert torch.count_nonzero(reference['inputs']['img']) > 0
    for mode in ('black', 'shuffled'):
        example = Compose(camera_pipeline(clean_pipeline, mode, info_file))(deepcopy(info))
        meta = example['data_samples'].metainfo
        assert torch.equal(reference['inputs']['points'], example['inputs']['points'])
        assert meta['sample_idx'] == reference_meta['sample_idx']
        for key in ('cam2img', 'lidar2cam', 'img_shape'):
            np.testing.assert_array_equal(np.asarray(meta[key]), np.asarray(reference_meta[key]))
        if mode == 'black':
            assert torch.count_nonzero(example['inputs']['img']) == 0
            assert meta['img_path'] == reference_meta['img_path']
        else:
            assert len(meta['img_path']) == 6
            assert all(a != b and Path(a).parent == Path(b).parent
                       for a, b in zip(meta['img_path'], reference_meta['img_path']))
    return dict(actual_black_pixels_zero=True, six_shuffled_paths_changed=True,
                same_lidar_and_calibration=True, shuffle_seed=0)


def preflight_average_absence(model, dataset):
    """Verify the intervention on real cached features, then restore clean use."""
    model.eval()
    captured = []
    handle = model.fusion_module.register_forward_hook(
        lambda module, inputs, kwargs, result: captured.append((inputs, kwargs)),
        with_kwargs=True)
    try:
        with torch.no_grad():
            batch = model.data_preprocessor(pseudo_collate([dataset[0]]), training=False)
            model(**batch, mode='predict')
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError('Expected one real-sample fusion call')
    inputs, kwargs = captured[0]
    fusion = model.fusion_module
    with torch.no_grad():
        clean = fusion(*inputs, **kwargs)['bev_features']
        absence = AverageCameraAbsence(fusion)
        try:
            output = fusion(*inputs, **kwargs)
            different = (-inputs[0] * 3 + 2, *inputs[1:])
            other = fusion(*different, **kwargs)['bev_features']
            if not torch.equal(output['bev_features'], other):
                raise RuntimeError('Absent output still depends on camera content')
            check_availability('missing', inputs, output, 'zero_camera_content')
            attention = fusion(*inputs, **kwargs, return_attention=True)['attention']
            if attention['image_view_height_weights'].any():
                raise RuntimeError('Absent view retained a sampling weight')
            delta = (output['bev_features'] - inputs[1]).abs().max().item()
            if not np.isfinite(delta) or delta == 0:
                raise RuntimeError('Expected a finite, retained trained fusion residual')
        finally:
            absence.remove()
        if not torch.equal(fusion(*inputs, **kwargs)['bev_features'], clean):
            raise RuntimeError('Intervention changed clean-model computation')
    return dict(real_sample_camera_independence=True, all_view_weights_zero=True,
                clean_features_exactly_restored=True, trained_residual_retained=True,
                real_sample_max_abs_residual=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--mode', choices=('correct', 'black', 'shuffled', 'missing'), required=True)
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--missing-policy', choices=('native_fallback', 'zero_camera_content'),
                        default='native_fallback',
                        help='zero_camera_content evaluates the averaged model without adding a bypass')
    parser.add_argument('--preflight-only', action='store_true',
                        help='Check one real sample without measuring full-validation AP')
    args = parser.parse_args()
    if args.mode != 'missing' and args.missing_policy != 'native_fallback':
        parser.error('--missing-policy applies only to --mode missing')
    if args.preflight_only and (args.mode != 'missing' or args.missing_policy != 'zero_camera_content'):
        parser.error('--preflight-only requires averaged-model missing-camera evaluation')
    output = Path(args.work_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = dict(status='running', mode=args.mode,
                  source_config=str(Path(args.config).resolve()),
                  checkpoint=str(Path(args.checkpoint).resolve()),
                  checkpoint_sha256=digest(args.checkpoint), optimizer_updates=0)
    handle = absence = None
    try:
        torch.set_num_threads(4)
        set_random_seed(0)
        register_all_modules(init_default_scope=True)
        cfg = Config.fromfile(args.config)
        imports = list(cfg.get('custom_imports', {}).get('imports', []))
        name = 'projects.myfusion.transforms.image_ablation'
        if name not in imports:
            imports.append(name)
        cfg.custom_imports = dict(imports=imports, allow_failed_imports=False)
        import_modules_from_strings(**cfg.custom_imports)
        configure_availability(cfg.model.fusion_module, args.mode, args.missing_policy)
        report['explicit_camera_absence'] = args.mode == 'missing'
        report['source_config_sha256'] = digest(args.config)
        if args.mode == 'missing':
            report['missing_policy'] = args.missing_policy
            report['absence_protocol'] = (
                'All six views excluded; zero aligned camera content after normalization; '
                'original averaged bottlenecks and trained residual retained; no LiDAR bypass added.'
                if args.missing_policy == 'zero_camera_content' else
                'Gated model native availability signal selects exact LiDAR feature bypass.')
        report['evaluator_sha256'] = digest(__file__)
        clean = deepcopy(cfg.test_dataloader.dataset.pipeline)
        if cfg.test_dataloader.dataset.get('indices') is not None:
            raise ValueError('Full validation is required, not a subset')
        if cfg.test_dataloader.sampler.get('shuffle', False):
            raise ValueError('Validation sample order must not be shuffled')
        for step in clean:
            if step['type'].split('.')[-1] == 'LoadPointsFromMultiSweeps' and not step.get('test_mode', False):
                raise ValueError('Sweep selection must already be deterministic in the source config')
        info_file = cfg.test_evaluator.ann_file
        report['annotation_sha256'] = digest(info_file)
        cfg.test_dataloader.dataset.pipeline = camera_pipeline(clean, args.mode, info_file)
        cfg.test_dataloader.update(batch_size=1, num_workers=2,
                                   persistent_workers=False, pin_memory=False)
        cfg.work_dir = str(output)
        cfg.load_from = args.checkpoint
        cfg.resume = False
        cfg.launcher = 'none'
        cfg.custom_hooks = []
        for key in ('train_cfg', 'train_dataloader', 'optim_wrapper', 'param_scheduler',
                    'val_cfg', 'val_dataloader', 'val_evaluator'):
            cfg[key] = None
        cfg.test_evaluator.jsonfile_prefix = str(output / 'results')
        cfg.test_evaluator.format_only = False
        cfg.randomness = dict(seed=0, deterministic=False)
        cfg.default_hooks.logger.interval = 250
        runner = Runner.from_cfg(cfg)
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        runner.model.load_state_dict(checkpoint['state_dict'], strict=True)
        report['strict_checkpoint_load_passed'] = True
        del checkpoint
        dataset = runner.test_dataloader.dataset
        if len(dataset) != 6019:
            raise RuntimeError(f'Expected 6019 validation frames, found {len(dataset)}')
        report['validation_samples'] = len(dataset)
        report['input_preflight'] = check_camera_inputs(dataset, clean, info_file)
        if args.mode == 'missing' and args.missing_policy == 'zero_camera_content':
            report['average_absence_preflight'] = preflight_average_absence(runner.model, dataset)
            if args.preflight_only:
                report.update(status='preflight_passed',
                              note='One real sample only; no full-validation metrics measured.')
                return
            absence = AverageCameraAbsence(runner.model.fusion_module)
            report['absence_intervention_sha256'] = digest(
                Path(__file__).with_name('camera_absence.py'))
        gc.collect()
        checked = [0]
        residual_identity_batches = [0]
        max_residual = [0.0]

        def check_eval(module, inputs, result):
            if module.training:
                raise RuntimeError('Fusion is not in eval mode')
            check_availability(args.mode, inputs, result, args.missing_policy)
            if absence is not None:
                delta = result['bev_features'] - inputs[1]
                if not torch.isfinite(delta).all():
                    raise RuntimeError('Non-finite averaged-model residual')
                residual_identity_batches[0] += int(torch.equal(inputs[1], result['bev_features']))
                max_residual[0] = max(max_residual[0], delta.abs().max().item())
            if checked[0] % 250 == 0:
                if not result['lidar_token_keep_mask'].all():
                    raise RuntimeError('LiDAR masking active at evaluation')
                if not torch.isfinite(result['bev_features']).all():
                    raise RuntimeError('Non-finite BEV features')
            checked[0] += 1

        handle = runner.model.fusion_module.register_forward_hook(check_eval)
        (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
        runner.test()
        summary_path = output / 'results/pred_instances_3d/metrics_summary.json'
        summary = json.loads(summary_path.read_text())
        predictions = output / 'results/pred_instances_3d/results_nusc.json'
        tokens = set(json.loads(predictions.read_text())['results'])
        expected_tokens = {dataset.get_data_info(i)['token'] for i in range(len(dataset))}
        if len(tokens) != 6019 or tokens != expected_tokens:
            raise RuntimeError('Persisted prediction tokens do not match the validation split')
        values = dict(mAP=summary['mean_ap'], NDS=summary['nd_score'])
        if not all(np.isfinite(value) for value in values.values()):
            raise RuntimeError('Non-finite aggregate metric')
        if digest(args.checkpoint) != report['checkpoint_sha256']:
            raise RuntimeError('Checkpoint file changed during evaluation')
        report.update(status='passed', metrics=values,
                      metrics_summary=str(summary_path), predictions=str(predictions),
                      fusion_eval_batches_checked=checked[0])
        if checked[0] != len(dataset):
            raise RuntimeError('Fusion intervention was not verified on the entire split')
        if absence is not None:
            if absence.calls != len(dataset):
                raise RuntimeError('Camera sampler intervention missed validation frames')
            report.update(zero_camera_content_batches=absence.calls,
                          exact_lidar_feature_identity_batches=residual_identity_batches[0],
                          max_abs_trained_fusion_residual=max_residual[0],
                          added_lidar_bypass=False)
        elif args.mode == 'missing':
            report['exact_lidar_feature_identity_batches'] = checked[0]
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        if handle is not None:
            handle.remove()
        if absence is not None:
            absence.remove()
        report['elapsed_seconds'] = time.monotonic() - started
        (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print('CAMERA EVALUATION PASSED', args.mode, report['metrics'], flush=True)


if __name__ == '__main__':
    main()
