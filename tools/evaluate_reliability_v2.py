"""Pinned full-KITTI corruption queue for the completed reliability V2 pair."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ARMS = ('guided', 'unguided')
RANGE_NOISE = 'lidar_correlated_range_noise'
RANGE_SEVERITIES = (.50, .75)
CASES = [('clean', 0.)] + [(name, severity) for name in
        ('camera_dim', 'camera_blur', 'lidar_dropout', 'lidar_noise')
        for severity in (.25, .5, .75)]
FROZEN = ('voxel_encoder.', 'middle_encoder.', 'backbone.', 'neck.', 'bbox_head.')
METRIC = 'Kitti metric/pred_instances_3d/KITTI/Overall_3D_AP40_moderate'


def configure_cuda_memory():
    """For shared GPUs, cap allocator memory and check headroom before inference."""
    import torch

    limit = os.environ.get('ABFUSE_EVAL_MAX_VRAM_MIB')
    if limit is None:
        torch.cuda.set_per_process_memory_fraction(.55)
        return
    cap_mib = int(limit)
    free_floor_mib = int(os.environ.get('ABFUSE_EVAL_MIN_FREE_VRAM_MIB', limit))
    if cap_mib <= 0 or free_floor_mib < cap_mib:
        raise ValueError('Require 0 < ABFUSE_EVAL_MAX_VRAM_MIB <= ABFUSE_EVAL_MIN_FREE_VRAM_MIB')
    mib = 1024**2
    free, total = torch.cuda.mem_get_info()
    if free < free_floor_mib * mib:
        raise RuntimeError(f'GPU has {free // mib} MiB free; evaluation requires '
                           f'{free_floor_mib} MiB before starting (allocator cap {cap_mib} MiB)')
    torch.cuda.set_per_process_memory_fraction(cap_mib * mib / total)
    print(f'CUDA memory before evaluation: {free // mib} MiB free; allocator cap {cap_mib} MiB',
          flush=True)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def jobs():
    # The LiDAR-only input is identical across camera severities: reuse clean.
    return [(arm, condition, severity) for condition, severity in CASES
            for arm in (*ARMS, 'lidar')
            if arm != 'lidar' or not condition.startswith('camera_')]


def planned_jobs(record):
    selected = [(row['arm'], row['condition'], row['severity']) for row in record['jobs']]
    allowed = set(jobs())
    if record.get('study') == 'heldout_range_noise':
        allowed = {('guided', RANGE_NOISE, severity) for severity in RANGE_SEVERITIES}
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= allowed:
        raise ValueError('Invalid or duplicate evaluation cases')
    return selected


def best_clean(log):
    entries = re.findall(
        r'Epoch\(val\) \[(\d+)\]\[3769/3769\].*?'
        r'KITTI/Overall_3D_AP40_moderate: ([\d.]+)', log)
    if len(entries) != 20:
        raise ValueError('Expected all twenty full-split validations')
    epoch, score = max(entries, key=lambda row: float(row[1]))
    return int(epoch), float(score)


def sources():
    project = Path(__file__).resolve().parents[1]
    return {str(p.relative_to(project)): sha(p) for p in sorted(project.rglob('*.py'))
            if p.relative_to(project).parts[0] in
            ('fusion', 'transforms', 'hooks', 'tools')}


def plan(training, output, lidar_pair_only=False):
    from mmengine.config import Config
    if output.exists():
        raise FileExistsError('Use a fresh evaluation root')
    recipe = json.loads((training/'plan.json').read_text())
    arms = {}
    for arm in ARMS:
        cfg_path = training/'configs'/f'{arm}.py'
        assert sha(cfg_path) == recipe['configs'][arm]
        progress = json.loads((training/arm/'study_progress.json').read_text())
        assert progress['status'] == 'complete' and progress['completed_epochs'] == 40
        assert progress['optimizer_updates'] == 6190
        assert progress['frozen_lidar_and_head_unchanged']
        epoch, score = best_clean((training/f'{arm}.log').read_text())
        checkpoint, = (training/arm).glob(f'best_*epoch_{epoch}.pth')
        arms[arm] = dict(config=str(cfg_path), config_sha256=sha(cfg_path),
                         checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                         selected_epoch=epoch, clean_validation_3d_ap40=score)
    cfg = Config.fromfile(arms['guided']['config'])
    initializer = training/'initializer.pth'
    assert sha(initializer) == recipe['initializer_sha256']
    # The common initializer contains the verified native LiDAR/head tensors.
    arms['lidar'] = dict(config=arms['guided']['config'],
                         config_sha256=arms['guided']['config_sha256'],
                         checkpoint=str(initializer), checkpoint_sha256=sha(initializer),
                         original_lidar_sha256=recipe['lidar_initializer_sha256'],
                         exact_feature_bypass=True)
    assert cfg.model.type == 'ReliabilityMBTDetectorV2'
    selected = jobs()
    if lidar_pair_only:
        selected = [(a, c, s) for a, c, s in selected if a in ARMS and c.startswith('lidar_')]
    record = dict(training_root=str(training), created_at=datetime.now(timezone.utc).isoformat(),
                  selection='Best clean overall moderate 3D AP40, fixed across corruptions',
                  seed=recipe['seed'], validation_samples=3769, arms=arms, sources=sources(),
                  jobs=[dict(arm=a, condition=c, severity=s) for a, c, s in selected],
                  corruption_rng='SeedSequence([0, sample_idx]); identical inputs for all arms',
                  quality_order=['camera', 'lidar'],
                  quality_targets='Synthetic degradation: 1-severity for affected sensor',
                  camera_baseline='Reuse LiDAR clean; camera changes cannot affect LiDAR input',
                  inference='Quality targets and condition/severity are not packed as model metadata')
    output.mkdir(parents=True)
    write(output/'plan.json', record)
    return record


def verified_plan(output):
    record = json.loads((output/'plan.json').read_text())
    assert record['sources'] == sources(), 'Evaluation source changed'
    for entry in record['arms'].values():
        assert sha(entry['config']) == entry['config_sha256']
        assert sha(entry['checkpoint']) == entry['checkpoint_sha256']
    if 'reference_evaluation' in record:
        reference = record['reference_evaluation']
        assert sha(reference['plan']) == reference['plan_sha256']
        assert sha(reference['comparison']) == reference['comparison_sha256']
    return record


def switch_plan(reference, output):
    if output.exists():
        raise FileExistsError('Use a fresh evaluation root')
    original = json.loads((reference/'plan.json').read_text())
    comparison = json.loads((reference/'comparison.json').read_text())
    assert comparison['plan'] == original
    assert json.loads((reference/'queue_status.json').read_text())['status'] == 'complete'
    # Preserve the executed sensor/model code and corruption protocol.
    current = sources()
    for name, digest in original['sources'].items():
        if name != 'tools/evaluate_reliability_v2.py':
            assert current[name] == digest, name
    record = deepcopy(original)
    record.update(created_at=datetime.now(timezone.utc).isoformat(), sources=current,
                  study='Same checkpoint, reliability guidance switched at inference only',
                  reference_evaluation=dict(plan=str(reference/'plan.json'),
                      plan_sha256=sha(reference/'plan.json'),
                      comparison=str(reference/'comparison.json'),
                      comparison_sha256=sha(reference/'comparison.json')),
                  reference_cases={})
    for arm in ARMS:
        record['arms'][arm]['native_reliability_strength'] = 1. if arm == 'guided' else 0.
        record['arms'][arm]['evaluation_reliability_strength'] = 0. if arm == 'guided' else 1.
    record['jobs'] = [row for row in original['jobs'] if row['arm'] in ARMS]
    assert len(planned_jobs(record)) == 26
    for arm, condition, severity in planned_jobs(record):
        _, native = completed(reference, arm, condition, severity)
        assert native['checkpoint_sha256'] == record['arms'][arm]['checkpoint_sha256']
        match = [row for row in comparison['results'] if
                 (row['arm'], row['condition'], row['severity']) == (arm, condition, severity)]
        assert match == [native]
        path, _ = completed(reference, arm, condition, severity)
        scores = path.with_name('quality_scores.npz')
        key = f'{arm}/{condition}_{severity:.2f}'
        record['reference_cases'][key] = dict(report=str(path), report_sha256=sha(path),
                                             scores=str(scores), scores_sha256=sha(scores))
    output.mkdir(parents=True)
    write(output/'plan.json', record)
    return verified_plan(output)


def config_for(record, arm, condition, severity, destination):
    from mmengine.config import Config
    from projects.myfusion.tools.run_sensor_reliability import pipeline_with_corruption
    entry = record['arms'][arm]
    cfg = Config.fromfile(entry['config'])
    assert cfg.test_dataloader.dataset.get('indices') is None
    pipeline = pipeline_with_corruption(cfg.test_dataloader.dataset.pipeline, condition, severity)
    # Scoring targets are derived by the observer, never passed to the model.
    excluded = ('modality_quality_target', 'sensor_condition', 'sensor_severity')
    pipeline[-1]['meta_keys'] = tuple(k for k in pipeline[-1]['meta_keys'] if k not in excluded)
    cfg.test_dataloader.dataset.pipeline = pipeline
    cfg.test_dataloader.batch_size = 1
    cfg.test_dataloader.num_workers = 1
    cfg.test_dataloader.persistent_workers = False
    cfg.test_dataloader.sampler.shuffle = False
    cfg.work_dir, cfg.launcher, cfg.resume = str(destination), 'none', False
    cfg.load_from = entry['checkpoint']
    cfg.train_cfg = cfg.train_dataloader = cfg.optim_wrapper = cfg.param_scheduler = None
    cfg.val_cfg = cfg.val_dataloader = cfg.val_evaluator = None
    cfg.custom_hooks = []
    cfg.default_hooks.checkpoint = None
    cfg.default_hooks.logger.interval = 500
    cfg.test_evaluator.pklfile_prefix = str(destination/'predictions')
    cfg.randomness = dict(seed=0, deterministic=False)
    cfg.model.img_backbone.init_cfg = None
    cfg.model.fusion_module.camera_mode = 'missing' if arm == 'lidar' else 'present'
    assert cfg.model.fusion_module.camera_drop_prob == 0
    assert cfg.model.fusion_module.reliability_strength == (0. if arm == 'unguided' else 1.)
    if 'evaluation_reliability_strength' in entry:
        strength = entry['evaluation_reliability_strength']
        if arm not in ARMS or strength not in (0., 1.):
            raise ValueError('Guidance-switch evaluation requires a model arm and strength 0 or 1')
        cfg.model.fusion_module.reliability_strength = strength
    return cfg


class Observer:
    def __init__(self, model, lidar=False):
        import torch
        self.model, self.lidar, self.scores, self.gates, self.logits = model, lidar, [], [], []
        self.identities = []
        self.buffers = {k: v.detach().cpu().clone() for k, v in model.named_buffers()}
        self.handles = [gate.register_forward_hook(self.capture_logit)
                        for gate in model.fusion_module.bottleneck_gates]
        self.handles.append(model.fusion_module.register_forward_hook(self.capture))

    def capture_logit(self, module, inputs, output):
        self.logits.append(output.detach().cpu())

    def capture(self, module, inputs, output):
        import torch
        q = output['modality_quality'].detach().cpu()
        assert q.shape == (1, 2) and torch.isfinite(q).all()
        self.scores.append(q[0])
        assert len(self.logits) == len(module.bottleneck_gates)
        bias = q.clamp(1e-4, 1-1e-4).log()
        bias = bias[:, 0] - bias[:, 1]
        self.gates.append(torch.stack([
            (v + module.reliability_strength*bias[:, None, None]).sigmoid().mean()
            for v in self.logits]).mean())
        self.logits.clear()
        if self.lidar:
            self.identities.append(torch.equal(inputs[1], output['bev_features']))

    def close(self):
        import torch
        for handle in self.handles:
            handle.remove()
        current = dict(self.model.named_buffers())
        assert all(torch.equal(current[k].detach().cpu(), v) for k, v in self.buffers.items()), \
            'Inference mutated checkpoint buffers'
        if self.lidar:
            assert self.identities and all(self.identities)

    def result(self, condition, severity, expected):
        import torch
        scores, gates = torch.stack(self.scores), torch.stack(self.gates)
        assert scores.shape == (expected, 2) and len(gates) == expected
        targets = torch.ones_like(scores)
        if condition != 'clean':
            targets[:, 0 if condition.startswith('camera_') else 1] = 1-severity
        return dict(mean_quality=scores.mean(0).tolist(),
                    quality_mae=(scores-targets).abs().mean(0).tolist(),
                    mean_camera_gate=float(gates.mean()),
                    normalization_buffers_unchanged=True,
                    exact_lidar_feature_identity=all(self.identities) if self.lidar else None)


def smoke(output):
    import torch
    from mmengine.dataset import pseudo_collate
    from mmengine.utils import import_modules_from_strings
    from mmdet3d.registry import MODELS, DATASETS
    record = verified_plan(output)
    results = []
    work = planned_jobs(record)
    for arm in dict.fromkeys(a for a, c, s in work):
        cfg = config_for(record, arm, 'clean', 0., output/'smoke')
        import_modules_from_strings(**cfg.custom_imports)
        model = MODELS.build(cfg.model).cuda().eval()
        state = torch.load(cfg.load_from, map_location='cpu')['state_dict']
        model.load_state_dict(state, strict=True)
        baseline = torch.load(record['arms']['lidar']['checkpoint'], map_location='cpu')['state_dict']
        protected = [k for k in state if k.startswith(FROZEN)]
        assert len(protected) == 126
        assert all(torch.equal(state[k], baseline[k]) for k in protected)
        observer = Observer(model, arm == 'lidar')
        arm_cases = [(c, s) for a, c, s in work if a == arm]
        switching = 'evaluation_reliability_strength' in record['arms'][arm]
        original_parameters = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
        paired_gates = []
        try:
            for condition, severity in arm_cases:
                case = config_for(record, arm, condition, severity, output/'smoke')
                dataset = DATASETS.build(deepcopy(case.test_dataloader.dataset))
                assert len(dataset) == 3769
                for index in (0, 2132):
                    strengths = ([record['arms'][arm]['native_reliability_strength'],
                                  record['arms'][arm]['evaluation_reliability_strength']]
                                 if switching else [model.fusion_module.reliability_strength])
                    for strength in strengths:
                        model.fusion_module.reliability_strength = strength
                        # Preprocessing/voxel encoding mutates tensors: rebuild each input.
                        raw = dataset[index]
                        assert 'modality_quality_target' not in raw['data_samples'].metainfo
                        batch = model.data_preprocessor(pseudo_collate([raw]), training=False)
                        with torch.no_grad():
                            predictions = model(**batch, mode='predict')
                        assert len(predictions) == 1
                    if switching:
                        assert torch.equal(observer.scores[-2], observer.scores[-1])
                        paired_gates.append([float(v) for v in observer.gates[-2:]])
            assert len(observer.scores) == 2*len(arm_cases)*(2 if switching else 1)
            assert all(torch.equal(value.detach().cpu(), original_parameters[name])
                       for name, value in model.named_parameters())
            if switching:
                assert any(abs(a-b) > 1e-6 for a, b in paired_gates), 'Guidance switch had no effect'
        finally:
            observer.close()
        results.append(dict(arm=arm, strict_load=True, frozen_tensors_identical=len(protected),
                            cases=len(arm_cases), samples=len(observer.scores),
                            label_free_prediction=True, buffers_unchanged=True,
                            all_parameters_unchanged=True,
                            paired_quality_identical=True if switching else None,
                            paired_gate_values=paired_gates if switching else None))
        del model, observer, state, baseline
        torch.cuda.empty_cache()
    write(output/'preflight.json', dict(status='passed', results=results,
                                        plan_sha256=sha(output/'plan.json')))


def evaluate(output, arm, condition, severity, destination):
    import numpy as np
    import torch
    from mmengine import load
    from mmengine.hooks import Hook
    from mmengine.runner import Runner
    record = verified_plan(output)
    assert (arm, condition, severity) in planned_jobs(record)
    destination.mkdir(parents=True, exist_ok=False)
    cfg = config_for(record, arm, condition, severity, destination)
    cfg.dump(destination/'resolved_config.py')
    report = dict(status='running', arm=arm, condition=condition, severity=severity,
                  plan_sha256=sha(output/'plan.json'), **record['arms'][arm],
                  started_at=datetime.now(timezone.utc).isoformat())
    write(destination/'metrics.json', report)
    class Progress(Hook):
        def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            if (batch_idx+1) % 100 == 0:
                write(output/'case_progress.json', dict(arm=arm, condition=condition,
                      severity=severity, samples=batch_idx+1, total=3769,
                      updated_at=datetime.now(timezone.utc).isoformat()))
    try:
        runner = Runner.from_cfg(cfg)
        state = torch.load(cfg.load_from, map_location='cpu')['state_dict']
        runner.model.load_state_dict(state, strict=True)
        assert len(runner.test_dataloader.dataset) == 3769
        assert len(load(cfg.test_evaluator.ann_file)['data_list']) == 3769
        observer = Observer(runner.model, arm == 'lidar')
        runner.register_hook(Progress())
        try:
            metrics = runner.test()
        finally:
            observer.close()
        assert len(load(destination/'predictions/pred_instances_3d.pkl')) == 3769
        report.update(observer.result(condition, severity, 3769))
        switched = 'evaluation_reliability_strength' in record['arms'][arm]
        if arm != 'lidar' and condition == 'clean' and not switched:
            assert abs(metrics[METRIC]-record['arms'][arm]['clean_validation_3d_ap40']) < .02, \
                'Selected checkpoint clean AP failed to reproduce'
        if switched:
            reference = record['reference_cases'][f'{arm}/{condition}_{severity:.2f}']
            assert sha(reference['report']) == reference['report_sha256']
            assert sha(reference['scores']) == reference['scores_sha256']
            native = json.loads(Path(reference['report']).read_text())
            assert native['checkpoint_sha256'] == report['checkpoint_sha256']
            quality = torch.stack(observer.scores).numpy()
            with np.load(reference['scores']) as saved:
                assert np.allclose(quality, saved['quality'], rtol=1e-6, atol=1e-6), \
                    'Pre-fusion quality changed despite identical checkpoint and inputs'
            difference = metrics[METRIC] - native['metrics'][METRIC]
            report.update(native_metrics=native['metrics'],
                          switched_minus_native_3d_ap40=difference,
                          guidance_on_minus_off_3d_ap40=(difference if arm == 'unguided' else -difference),
                          same_checkpoint_quality_verified=True)
        np.savez_compressed(destination/'quality_scores.npz',
                            quality=torch.stack(observer.scores).numpy(),
                            camera_gate=torch.stack(observer.gates).numpy())
        report.update(status='complete', validation_samples=3769,
                      peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
                      metrics={k: float(v) for k, v in metrics.items()},
                      completed_at=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        write(destination/'metrics.json', report)


def completed(output, arm, condition, severity):
    base = output/'evaluations'/arm/f'{condition}_{severity:.2f}'
    for path in sorted(base.glob('attempt_*/metrics.json')):
        data = json.loads(path.read_text())
        if data.get('status') == 'complete':
            assert data['plan_sha256'] == sha(output/'plan.json')
            assert data['validation_samples'] == 3769
            return path, data
    return None


def queue(output):
    record = verified_plan(output)
    assert json.loads((output/'preflight.json').read_text())['plan_sha256'] == sha(output/'plan.json')
    assert json.loads((output/'preflight.json').read_text())['status'] == 'passed'
    lock = (output/'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    work = planned_jobs(record)
    status = dict(status='running', total_cases=len(work), completed_cases=0)
    try:
        for arm, condition, severity in work:
            if completed(output, arm, condition, severity):
                status['completed_cases'] += 1
                continue
            status.update(arm=arm, condition=condition, severity=severity,
                          reliability_strength=record['arms'][arm].get(
                              'evaluation_reliability_strength', 0. if arm == 'unguided' else 1.),
                          updated_at=datetime.now(timezone.utc).isoformat())
            write(output/'queue_status.json', status)
            base = output/'evaluations'/arm/f'{condition}_{severity:.2f}'
            attempt = 1
            while (base/f'attempt_{attempt:02d}').exists():
                attempt += 1
            destination = base/f'attempt_{attempt:02d}'
            with (output/'evaluation.log').open('a') as log:
                subprocess.run([sys.executable, __file__, 'evaluate', '--output', str(output),
                                '--arm', arm, '--condition', condition, '--severity', str(severity),
                                '--destination', str(destination)], stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            assert completed(output, arm, condition, severity)
            status['completed_cases'] += 1
            write(output/'queue_status.json', status)
        rows = [completed(output, a, c, s)[1] for a, c, s in work]
        write(output/'comparison.json', dict(plan=record, results=rows))
        status.update(status='complete', completed_at=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        status.update(status='failed', error=repr(error))
        raise
    finally:
        write(output/'queue_status.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'plan-switch', 'smoke', 'queue', 'evaluate'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training-root', type=Path)
    parser.add_argument('--reference-evaluation', type=Path)
    parser.add_argument('--arm', choices=(*ARMS, 'lidar'))
    parser.add_argument('--condition')
    parser.add_argument('--severity', type=float)
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    import torch
    from mmdet3d.utils import register_all_modules
    torch.set_num_threads(2)
    if args.mode in ('smoke', 'evaluate'):
        configure_cuda_memory()
    register_all_modules(init_default_scope=True)
    if args.mode == 'plan':
        if args.training_root is None:
            parser.error('plan requires --training-root')
        plan(args.training_root.resolve(), args.output.resolve())
    elif args.mode == 'plan-switch':
        if args.reference_evaluation is None:
            parser.error('plan-switch requires --reference-evaluation')
        switch_plan(args.reference_evaluation.resolve(), args.output.resolve())
    elif args.mode == 'smoke':
        smoke(args.output.resolve())
    elif args.mode == 'queue':
        queue(args.output.resolve())
    else:
        if any(v is None for v in (args.arm, args.condition, args.severity, args.destination)):
            parser.error('evaluate requires arm, condition, severity and fresh destination')
        evaluate(args.output.resolve(), args.arm, args.condition, args.severity, args.destination.resolve())


if __name__ == '__main__':
    main()
