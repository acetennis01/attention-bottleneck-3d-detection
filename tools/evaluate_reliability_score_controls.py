"""Compare predicted, within-condition shuffled, and synthetic severity scores."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
from unittest.mock import patch

from projects.myfusion.tools.evaluate_reliability_v2 import (
    ARMS, CASES, METRIC, Observer, completed, config_for, configure_cuda_memory,
    planned_jobs, sha, sources, write,
)


CONTROLS = ('shuffled', 'severity')
FRAMES = 3769
SEED = 0


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def key_for(arm, condition, severity):
    return f'{arm}/{condition}_{severity:.2f}'


def reference_files(root):
    assert read(root/'queue_status.json')['status'] == 'complete'
    report = read(root/'comparison.json')
    assert read(root/'plan.json') == report['plan']
    return report, {str(root/name): sha(root/name) for name in ('plan.json', 'comparison.json')}


def plan(native_root, switch_root, output):
    from mmengine.config import Config

    native, native_files = reference_files(native_root)
    switched, switch_files = reference_files(switch_root)
    assert all(native_files[switched['plan']['reference_evaluation'][name]]
               == switched['plan']['reference_evaluation'][name+'_sha256']
               for name in ('plan', 'comparison'))
    executed_sources = sources()
    assert all(executed_sources.get(name) == digest
               for name, digest in switched['plan']['sources'].items())
    arms = {arm: switched['plan']['arms'][arm].copy() for arm in ARMS}
    annotations = {}
    for arm, entry in arms.items():
        assert entry['selected_epoch'] == 20
        assert sha(entry['checkpoint']) == entry['checkpoint_sha256']
        assert sha(entry['config']) == entry['config_sha256']
        assert entry['checkpoint_sha256'] == native['plan']['arms'][arm]['checkpoint_sha256']
        entry['evaluation_reliability_strength'] = 1.
        cfg = Config.fromfile(entry['config'])
        path = cfg.test_evaluator.ann_file
        annotations[path] = sha(path)

    references, jobs = {}, []
    for condition, severity in CASES:
        for arm in ARMS:
            root, report = (native_root, native) if arm == 'guided' else (switch_root, switched)
            path, row = completed(root, arm, condition, severity)
            assert row in report['results'] and row['normalization_buffers_unchanged']
            if arm == 'unguided':
                assert row['evaluation_reliability_strength'] == 1.
                assert row['same_checkpoint_quality_verified']
            assert row['checkpoint_sha256'] == arms[arm]['checkpoint_sha256']
            assert row['config_sha256'] == arms[arm]['config_sha256']
            scores = path.with_name('quality_scores.npz')
            references[key_for(arm, condition, severity)] = dict(
                report=str(path), report_sha256=sha(path),
                scores=str(scores), scores_sha256=sha(scores))
            jobs.extend(dict(arm=arm, condition=condition, severity=severity, score_mode=mode)
                        for mode in CONTROLS)
    record = dict(
        created_at=now(), arms=arms, references=references, jobs=jobs,
        validation_samples=FRAMES, sources=executed_sources,
        reference_files=native_files | switch_files, annotation_hashes=annotations,
        quality_order=['camera', 'lidar'], shuffle_seed=SEED,
        shuffle='One fixed derangement of KITTI validation order. Move camera/LiDAR score pairs '
                'together within each corruption and severity. Reuse donor indices for both arms.',
        severity_control='Clean: [1, 1]. Corrupted sensor: 1-severity. Other sensor: 1.',
        predicted_control='Reuse measured guided/native-on and unguided/switched-on scores. '
                          'Check live predicted scores against the corresponding saved scores.',
    )
    output.mkdir(parents=True, exist_ok=False)
    write(output/'plan.json', record)


def verified_plan(output):
    record = read(output/'plan.json')
    assert sources() == record['sources']
    for path, digest in (record['reference_files'] | record['annotation_hashes']).items():
        assert sha(path) == digest
    for entry in record['arms'].values():
        assert sha(entry['checkpoint']) == entry['checkpoint_sha256']
        assert sha(entry['config']) == entry['config_sha256']
    return record


def repeat_plan(controls_root, output):
    prior, prior_files = reference_files(controls_root)
    assert len(prior['results']) == 52
    record = prior['plan']
    current = sources()
    evaluator = 'tools/evaluate_reliability_score_controls.py'
    assert all(current.get(name) == digest for name, digest in record['sources'].items()
               if name != evaluator)
    cases = [(condition, severity) for condition, severity in CASES
             if condition.startswith('lidar_')]
    jobs = []
    for condition, severity in cases:
        case = dict(arm='guided', condition=condition, severity=severity)
        jobs.extend(dict(**case, score_mode='shuffled', shuffle_seed=seed)
                    for seed in range(1, 6))
        jobs.append(dict(**case, score_mode='fixed'))
    references = {key_for('guided', c, s): record['references'][key_for('guided', c, s)]
                  for c, s in cases}
    record.update(
        created_at=now(), study='lidar_score_repeat', sources=current,
        arms={'guided': record['arms']['guided']}, references=references, jobs=jobs,
        reference_files=record['reference_files'] | prior_files,
        shuffle='Five independently seeded derangements (1–5). Preserve camera/LiDAR pairs '
                'and shuffle only within each corruption type and severity.',
        fixed_control='In each condition, compute mean(clamped log q_camera - clamped log '
                      'q_lidar) across validation frames. Apply that same gate adjustment to '
                      'every frame, with reliability strength 1.',
    )
    output.mkdir(parents=True, exist_ok=False)
    write(output/'plan.json', record)


def fixed_plan(native_root, output):
    native, files = reference_files(native_root)
    source_plan = native['plan']
    assert source_plan['sources'] == sources()
    heldout = source_plan.get('study') == 'heldout_range_noise'
    if heldout:
        [(arm, condition, severity)] = planned_jobs(source_plan)
        assert arm == 'guided' and len(native['results']) == 1
        cases = [(condition, severity)]
    else:
        assert len(native['results']) == 12
        cases = [(c, s) for c, s in CASES if c.startswith('lidar_')]
    arms = {'guided': source_plan['arms']['guided'].copy()}
    arms['guided']['evaluation_reliability_strength'] = 1.
    references = {}
    jobs = []
    for condition, severity in cases:
        path, row = completed(native_root, 'guided', condition, severity)
        assert row in native['results'] and row['normalization_buffers_unchanged']
        assert row['checkpoint_sha256'] == arms['guided']['checkpoint_sha256']
        assert row['config_sha256'] == arms['guided']['config_sha256']
        scores = path.with_name('quality_scores.npz')
        references[key_for('guided', condition, severity)] = dict(
            report=str(path), report_sha256=sha(path),
            scores=str(scores), scores_sha256=sha(scores))
        jobs.append(dict(arm='guided', condition=condition, severity=severity, score_mode='fixed'))
    # The guided validation dataset is shared by both arms and the fixed pass.
    from mmengine.config import Config
    annotation = Config.fromfile(arms['guided']['config']).test_evaluator.ann_file
    record = dict(created_at=now(), study='lidar_fixed', seed=source_plan['seed'], arms=arms,
                  references=references, jobs=jobs, validation_samples=FRAMES,
                  sources=source_plan['sources'], reference_files=files,
                  annotation_hashes={annotation: sha(annotation)}, shuffle_seed=SEED,
                  quality_order=['camera', 'lidar'],
                  fixed_control='Within each condition, apply the mean predicted log-quality ratio '
                                'as a constant guidance bias with strength 1.')
    output.mkdir(parents=True, exist_ok=False)
    write(output/'plan.json', record)


def quality_bias(scores):
    import numpy as np

    logged = np.log(np.clip(scores, 1e-4, 1.-1e-4))
    return logged[:, 0] - logged[:, 1]


def replacement_scores(expected, score_mode, condition, severity, seed):
    import numpy as np

    if score_mode == 'shuffled':
        order = np.random.default_rng(seed).permutation(len(expected))
        donors = np.empty_like(order)
        # A cycle through a random ordering gives each frame a different donor
        # and uses each pair exactly once.
        donors[order] = np.roll(order, 1)
        return expected[donors], donors
    if score_mode == 'severity':
        values = np.ones_like(expected)
        if condition != 'clean':
            values[:, 0 if condition.startswith('camera_') else 1] = 1.-severity
        return values, None
    if score_mode == 'fixed':
        bias = float(quality_bias(expected).mean(dtype=np.float64))
        # Encode the constant log ratio as a score pair inside the model's clamp.
        upper = 1.-1e-4
        pair = upper * np.exp([min(0., bias), min(0., -bias)])
        values = np.empty_like(expected)
        values[:] = pair
        np.testing.assert_allclose(quality_bias(values), bias, atol=1e-6, rtol=1e-6)
        return values, None
    if score_mode == 'predicted':
        return None, None
    raise ValueError(f'Unknown score source: {score_mode}')


def load_reference(record, arm, condition, severity):
    import numpy as np

    files = record['references'][key_for(arm, condition, severity)]
    assert sha(files['report']) == files['report_sha256']
    assert sha(files['scores']) == files['scores_sha256']
    with np.load(files['scores']) as archive:
        quality, gates = archive['quality'], archive['camera_gate']
    assert quality.shape == (FRAMES, 2) and gates.shape == (FRAMES,)
    assert np.isfinite(quality).all() and ((quality >= 0) & (quality <= 1)).all()
    return read(files['report']), quality, gates


def score_jobs(record, arm, condition, severity):
    return [job for job in record['jobs']
            if (job['arm'], job['condition'], job['severity']) == (arm, condition, severity)]


def mode_label(job):
    label = job['score_mode']
    if 'shuffle_seed' in job:
        return f"{label}_seed_{job['shuffle_seed']}"
    return label


class ScoreObserver(Observer):
    """Substitute only the input to the original bottleneck update function."""

    def __init__(self, model, replacement):
        super().__init__(model)
        fusion = model.fusion_module
        assert fusion.reliability_strength == 1.
        self.original = fusion._combine_bottlenecks
        self.gate_count = len(fusion.bottleneck_gates)
        self.layer_count = 0
        self.used_scores = []
        self.position = 0
        self.replacement = replacement

    def combine(self, image, lidar, layer_index, modality_quality=None):
        assert layer_index == self.layer_count
        self.layer_count += 1
        if self.replacement is not None:
            modality_quality = self.replacement[self.position:self.position+1]
        return self.original(image, lidar, layer_index, modality_quality)

    def capture(self, module, inputs, output):
        assert self.layer_count == self.gate_count
        self.layer_count = 0
        predicted = output['modality_quality'].detach().cpu()
        used = predicted if self.replacement is None else (
            self.replacement[self.position:self.position+1].detach().cpu())
        self.used_scores.append(used[0])
        super().capture(module, inputs, dict(output, modality_quality=used))
        self.scores[-1] = predicted[0]
        self.position += 1

    def intervention(self):
        return patch.object(self.model.fusion_module, '_combine_bottlenecks', self.combine)


def smoke(output):
    from copy import deepcopy

    import numpy as np
    import torch
    from mmengine.dataset import pseudo_collate
    from mmengine.utils import import_modules_from_strings
    from mmdet3d.registry import DATASETS, MODELS

    record = verified_plan(output)
    checks = []
    predictions = 0
    frames = [0, 2132]
    selected_only = record.get('study') in ('lidar_score_repeat', 'lidar_fixed')
    for arm in record['arms']:
        cfg = config_for(record, arm, 'clean', 0., output)
        import_modules_from_strings(**cfg.custom_imports)
        model = MODELS.build(cfg.model).cuda().eval()
        model.load_state_dict(torch.load(cfg.load_from, map_location='cpu')['state_dict'], strict=True)
        cases = (list(dict.fromkeys((job['condition'], job['severity'])
                                    for job in record['jobs'] if job['arm'] == arm))
                 if selected_only else [('clean', 0.), ('camera_blur', .75), ('lidar_noise', .75)])
        for condition, severity in cases:
            case = config_for(record, arm, condition, severity, output)
            dataset = DATASETS.build(deepcopy(case.test_dataloader.dataset))
            assert len(dataset) == FRAMES
            _, expected, reference_gates = load_reference(record, arm, condition, severity)
            case_gates = {}
            case_jobs = [dict(score_mode='predicted'), *score_jobs(record, arm, condition, severity)]
            for job in case_jobs:
                mode = job['score_mode']
                seed = job.get('shuffle_seed', record['shuffle_seed'])
                replacement, donors = replacement_scores(expected, mode, condition, severity, seed)
                if donors is not None:
                    assert np.all(donors != np.arange(FRAMES))
                    assert np.array_equal(np.sort(donors), np.arange(FRAMES))
                tensor = None if replacement is None else torch.from_numpy(replacement[frames]).cuda()
                observer = ScoreObserver(model, tensor)
                try:
                    with observer.intervention(), torch.no_grad():
                        for frame in frames:
                            raw = dataset[frame]
                            assert 'modality_quality_target' not in raw['data_samples'].metainfo
                            batch = model.data_preprocessor(pseudo_collate([raw]), training=False)
                            assert len(model(**batch, mode='predict')) == 1
                            predictions += 1
                finally:
                    observer.close()
                live_quality = torch.stack(observer.scores).numpy()
                np.testing.assert_allclose(live_quality, expected[frames], rtol=1e-6, atol=1e-6)
                case_gates[mode_label(job)] = torch.stack(observer.gates).numpy()
                np.testing.assert_array_equal(torch.stack(observer.used_scores).numpy(),
                                             live_quality if tensor is None else replacement[frames])
            np.testing.assert_allclose(case_gates['predicted'], reference_gates[frames],
                                       rtol=1e-6, atol=1e-6)
            for job in case_jobs[1:]:
                assert np.any(np.abs(case_gates[mode_label(job)]-case_gates['predicted']) > 1e-6)
            checks.append(dict(arm=arm, condition=condition, severity=severity, frames=frames,
                               gates={mode: gates.tolist() for mode, gates in case_gates.items()}))
        del model, observer
        torch.cuda.empty_cache()
    write(output/'preflight.json', dict(status='passed', plan_sha256=sha(output/'plan.json'),
                                        paired_predictions=predictions, cases=checks))


def evaluate(output, job_index, destination):
    import numpy as np
    import torch
    from mmengine import load
    from mmengine.hooks import Hook
    from mmengine.runner import Runner

    record = verified_plan(output)
    job = record['jobs'][job_index]
    arm, condition, severity, mode = (job[name] for name in
                                      ('arm', 'condition', 'severity', 'score_mode'))
    native, expected, _ = load_reference(record, arm, condition, severity)
    seed = job.get('shuffle_seed', record['shuffle_seed'])
    replacement, donors = replacement_scores(expected, mode, condition, severity, seed)
    destination.mkdir(parents=True, exist_ok=False)
    cfg = config_for(record, arm, condition, severity, destination)
    cfg.dump(destination/'resolved_config.py')
    report_path = destination/'metrics.json'
    report = dict(status='running', **job, plan_sha256=sha(output/'plan.json'),
                  checkpoint_sha256=record['arms'][arm]['checkpoint_sha256'],
                  config_sha256=record['arms'][arm]['config_sha256'],
                  selected_epoch=record['arms'][arm]['selected_epoch'],
                  reliability_strength=1., started_at=now())
    write(report_path, report)

    class Progress(Hook):
        def before_test_iter(self, runner, batch_idx, data_batch=None):
            sample = data_batch['data_samples'][0].metainfo
            assert not {'modality_quality_target', 'sensor_condition', 'sensor_severity'} & sample.keys()
            dataset = runner.test_dataloader.dataset
            assert sample['sample_idx'] == dataset.get_data_info(batch_idx)['sample_idx']
            assert observer.position == batch_idx

        def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
            if (batch_idx+1) % 100 == 0:
                write(output/'case_progress.json', dict(**job, samples=batch_idx+1,
                                                        total=FRAMES, updated_at=now()))

    try:
        runner = Runner.from_cfg(cfg)
        runner.model.load_state_dict(torch.load(cfg.load_from, map_location='cpu')['state_dict'], strict=True)
        assert len(runner.test_dataloader.dataset) == FRAMES
        assert len(load(cfg.test_evaluator.ann_file)['data_list']) == FRAMES
        device = next(runner.model.parameters()).device
        observer = ScoreObserver(runner.model, torch.from_numpy(replacement).to(device))
        runner.register_hook(Progress())
        try:
            with observer.intervention():
                metrics = runner.test()
        finally:
            observer.close()
        assert len(load(destination/'predictions/pred_instances_3d.pkl')) == FRAMES
        quality = torch.stack(observer.scores).numpy()
        used = torch.stack(observer.used_scores).numpy()
        gates = torch.stack(observer.gates).numpy()
        np.testing.assert_allclose(quality, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(used, replacement)
        if mode == 'fixed':
            biases = quality_bias(used)
            assert np.ptp(biases) == 0
            assert abs(float(biases[0])-float(quality_bias(quality).mean(dtype=np.float64))) < 1e-6
        arrays = dict(predicted_quality=quality, used_quality=used, camera_gate=gates)
        if donors is not None:
            arrays['donor_index'] = donors
        np.savez_compressed(destination/'quality_scores.npz', **arrays)
        report.update(status='complete', validation_samples=FRAMES,
                      peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
                      predicted_quality_verified=True, normalization_buffers_unchanged=True,
                      mean_used_quality=used.mean(0).tolist(), mean_camera_gate=float(gates.mean()),
                      mean_gate_bias=float(quality_bias(used).mean(dtype=np.float64)),
                      predicted_mean_gate_bias=float(quality_bias(quality).mean(dtype=np.float64)),
                      predicted_metrics=native['metrics'],
                      predicted_mean_camera_gate=native['mean_camera_gate'],
                      control_minus_predicted_3d_ap40=float(metrics[METRIC]-native['metrics'][METRIC]),
                      metrics={k: float(v) for k, v in metrics.items()}, completed_at=now())
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        write(report_path, report)


def queue(output):
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_queue(output)


def run_queue(output):
    record = verified_plan(output)
    plan_sha = sha(output/'plan.json')
    preflight = read(output/'preflight.json')
    assert preflight['status'] == 'passed' and preflight['plan_sha256'] == plan_sha
    state = dict(status='running', total_cases=len(record['jobs']), completed_cases=0)
    results = []
    try:
        for index, job in enumerate(record['jobs']):
            directory = (output/'evaluations'/key_for(job['arm'], job['condition'], job['severity'])
                         /mode_label(job))
            passed = next((row for row in map(read, sorted(directory.glob('attempt_*/metrics.json')))
                           if row['status'] == 'complete'), None)
            if passed is None:
                state.update(job, updated_at=now())
                write(output/'queue_status.json', state)
                attempt = 1
                while (directory/f'attempt_{attempt:02d}').exists():
                    attempt += 1
                destination = directory/f'attempt_{attempt:02d}'
                command = [sys.executable, __file__, 'evaluate', '--output', str(output),
                           '--job-index', str(index), '--destination', str(destination)]
                with (output/'evaluation.log').open('a') as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                passed = read(destination/'metrics.json')
            assert passed['status'] == 'complete' and passed['plan_sha256'] == plan_sha
            assert passed['validation_samples'] == FRAMES and passed['predicted_quality_verified']
            assert all(passed[k] == v for k, v in job.items())
            results.append(passed)
            state['completed_cases'] = len(results)
            write(output/'queue_status.json', state)
        comparison = dict(plan=record, results=results)
        if record.get('study') == 'lidar_score_repeat':
            rows = []
            for condition, severity in dict.fromkeys((r['condition'], r['severity']) for r in results):
                matching = [r for r in results if (r['condition'], r['severity']) == (condition, severity)]
                shuffled = {r['shuffle_seed']: r['metrics'][METRIC] for r in matching
                            if r['score_mode'] == 'shuffled'}
                fixed, = (r for r in matching if r['score_mode'] == 'fixed')
                predicted = fixed['predicted_metrics'][METRIC]
                assert set(shuffled) == set(range(1, 6))
                assert all(r['predicted_metrics'][METRIC] == predicted for r in matching)
                rows.append(dict(condition=condition, severity=severity, predicted=predicted,
                                 shuffled=shuffled, shuffled_mean=mean(shuffled.values()),
                                 fixed=fixed['metrics'][METRIC]))
            comparison['moderate_3d_ap40_by_condition'] = rows
        write(output/'comparison.json', comparison)
        state.update(status='complete', completed_at=now())
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        write(output/'queue_status.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'plan-lidar-repeat', 'smoke', 'queue', 'evaluate'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--native-root', type=Path)
    parser.add_argument('--switch-root', type=Path)
    parser.add_argument('--controls-root', type=Path)
    parser.add_argument('--job-index', type=int)
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.mode in ('smoke', 'evaluate'):
        import torch
        from mmdet3d.utils import register_all_modules
        torch.set_num_threads(2)
        configure_cuda_memory()
        register_all_modules(init_default_scope=True)
    if args.mode == 'plan':
        if args.native_root is None or args.switch_root is None:
            parser.error('plan requires --native-root and --switch-root')
        plan(args.native_root.resolve(), args.switch_root.resolve(), output)
    elif args.mode == 'plan-lidar-repeat':
        if args.controls_root is None:
            parser.error('plan-lidar-repeat requires --controls-root')
        repeat_plan(args.controls_root.resolve(), output)
    elif args.mode == 'smoke':
        smoke(output)
    elif args.mode == 'queue':
        queue(output)
    else:
        if args.job_index is None or args.destination is None:
            parser.error('evaluate requires --job-index and --destination')
        evaluate(output, args.job_index, args.destination.resolve())


if __name__ == '__main__':
    main()
