"""Fresh matched KITTI pair, sequential workers, and aligned checkpoint resume."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from projects.myfusion.tools.run_gated_studies import sha, write


ARMS = ('guided', 'unguided')
LIDAR_SHA = '296b97413d3f6813f6c75cb481a575ad10e9d1bee7126c8b2c7da41abd6d0d5b'
FROZEN = ('voxel_encoder.', 'middle_encoder.', 'backbone.', 'neck.', 'bbox_head.')


def plan(root, seed=None):
    import torch
    from mmengine.config import Config
    from mmengine.utils import import_modules_from_strings
    from mmdet3d.registry import MODELS
    from mmdet3d.utils import register_all_modules
    if (root/'plan.json').exists():
        record = json.loads((root/'plan.json').read_text())
        if seed is not None and record['seed'] != seed:
            raise ValueError(f'Existing training root uses seed {record["seed"]}, requested {seed}')
        assert sha(root/'initializer.pth') == record['initializer_sha256']
        for arm in ARMS:
            assert sha(root/'configs'/f'{arm}.py') == record['configs'][arm]
        return record
    seed = 0 if seed is None else seed
    root.mkdir(parents=True, exist_ok=False)
    (root/'configs').mkdir()
    register_all_modules(init_default_scope=True)
    project = Path(__file__).resolve().parents[1]
    cfg = Config.fromfile(project/'configs/kitti_reliability_v2.py')
    assert sha(cfg.load_from) == LIDAR_SHA
    import_modules_from_strings(**cfg.custom_imports)
    cfg.randomness.seed = seed
    torch.manual_seed(seed)
    model = MODELS.build(cfg.model)
    model.init_weights()
    base = torch.load(cfg.load_from, map_location='cpu')['state_dict']
    model._remap_pointpillars_state_dict(base)
    state = model.state_dict()
    protected = {key for key in state if key.startswith(FROZEN)}
    assert protected and protected <= base.keys()
    for key in protected:
        assert state[key].shape == base[key].shape
        state[key] = base[key]
    model.load_state_dict(state, strict=True)
    torch.save(dict(state_dict=state), root/'initializer.pth')
    initializer_sha = sha(root/'initializer.pth')
    cfg.model.img_backbone.init_cfg = None
    cfg.load_from = str(root/'initializer.pth')
    cfg.resume, cfg.launcher = False, 'none'
    cfg.default_hooks.checkpoint.interval = 4
    cfg.default_hooks.checkpoint.max_keep_ckpts = 2
    cfg.custom_imports.imports.append('projects.myfusion.hooks.reliability_training_monitor')
    cfg.custom_hooks.append(dict(type='ReliabilityTrainingMonitor',
                                 initializer_checkpoint=str(root/'initializer.pth'),
                                 initializer_sha256=initializer_sha, early_epochs=(4,), frames=16))
    hashes = {}
    for arm in ARMS:
        candidate = deepcopy(cfg)
        candidate.model.fusion_module.reliability_strength = 1. if arm == 'guided' else 0.
        candidate.work_dir = str(root/arm)
        candidate.val_evaluator.pklfile_prefix = str(root/arm/'val_predictions')
        candidate.test_evaluator.pklfile_prefix = str(root/arm/'test_predictions')
        candidate.dump(root/'configs'/f'{arm}.py')
        hashes[arm] = sha(root/'configs'/f'{arm}.py')
    record = dict(status='planned', order=ARMS, seed=seed, epochs=40,
                  physical_batch=6, accumulation=8, microbatches_per_epoch=1238,
                  total_microbatches_per_arm=49520, optimizer_updates_per_arm=6190,
                  lidar_initializer_sha256=LIDAR_SHA, initializer_sha256=initializer_sha,
                  configs=hashes, shared_full_initialization=True,
                  early_quality_probe=dict(epoch=4, validation_frames=16,
                                           collapse_spread_threshold=.02, mae_threshold=.20),
                  recovery='Full native/archived checkpoints at epochs divisible by four.',
                  note='Matched training pair. Select each arm by its best clean validation AP40 before testing corruptions.')
    write(root/'plan.json', record)
    return record


def queue(root, seed=None):
    record = plan(root, seed)
    lock = (root/'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = dict(status='running', arms={arm:'pending' for arm in ARMS})
    try:
        for arm in ARMS:
            if (root/arm/'diagnosis_required.json').exists():
                raise RuntimeError('Inspect quality-collapse diagnostic before resuming ' + arm)
            progress = root/arm/'study_progress.json'
            if progress.exists() and json.loads(progress.read_text()).get('status') == 'complete':
                status['arms'][arm] = 'complete'
                continue
            config = root/'configs'/f'{arm}.py'
            assert sha(config) == record['configs'][arm]
            passing = None
            for entry in sorted(root.glob(f'preflight_{arm}*')):
                path = entry/'preflight.json'
                if path.exists():
                    data = json.loads(path.read_text())
                    if data.get('status') == 'passed' and data.get('production_config_sha256') == sha(config):
                        passing = path
            if passing is None:
                attempt = 1
                destination = root/f'preflight_{arm}_{attempt:02d}'
                while destination.exists():
                    attempt += 1
                    destination = root/f'preflight_{arm}_{attempt:02d}'
                status.update(stage='preflight', arm=arm)
                write(root/'queue_status.json', status)
                command = [sys.executable, str(Path(__file__).with_name('run_gated_studies.py')),
                           'preflight', '--config', str(config), '--dataset', 'kitti', '--output', str(destination)]
                with (root/f'{arm}_preflight.log').open('a') as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                passing = destination/'preflight.json'
            diagnostic = root/f'{arm}_diagnostic_smoke.json'
            if not diagnostic.exists():
                subprocess.run([sys.executable, __file__, 'probe-smoke', '--root', str(root),
                                '--arm', arm, '--preflight', str(passing)], check=True)
            assert json.loads(diagnostic.read_text())['execution_passed']
            status.update(stage='train', arm=arm)
            status['arms'][arm] = 'training'
            write(root/'queue_status.json', status)
            command = [sys.executable, str(Path(__file__).with_name('run_gated_studies.py')),
                       'train', '--config', str(config), '--dataset', 'kitti', '--preflight', str(passing)]
            with (root/f'{arm}.log').open('a') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            completed = json.loads((root/arm/'study_progress.json').read_text())
            assert completed['status'] == 'complete'
            status['arms'][arm] = 'complete'
            write(root/'queue_status.json', status)
        status.update(status='complete', stage='awaiting_full_corruption_evaluation')
    except BaseException as error:
        status.update(status='failed', error=repr(error))
        raise
    finally:
        write(root/'queue_status.json', status)


def recipe_signature(config, root, arm, record):
    """Verify and remove only the arm/seed and run-specific output locations."""
    recipe = config.to_dict()
    assert recipe.pop('load_from') == str(root/'initializer.pth')
    assert recipe.pop('work_dir') == str(root/arm)
    for field, filename in [('val_evaluator', 'val_predictions'),
                            ('test_evaluator', 'test_predictions')]:
        assert recipe[field].pop('pklfile_prefix') == str(root/arm/filename)
    assert recipe['randomness'].pop('seed') == record['seed']
    assert recipe['model']['fusion_module'].pop('reliability_strength') == (1. if arm == 'guided' else 0.)
    monitor, = (hook for hook in recipe['custom_hooks'] if hook['type'] == 'ReliabilityTrainingMonitor')
    assert monitor.pop('initializer_checkpoint') == str(root/'initializer.pth')
    assert monitor.pop('initializer_sha256') == record['initializer_sha256']
    return recipe


def plan_suite(root, reference, seeds):
    from mmengine.config import Config
    from projects.myfusion.tools.gated_study_plan import changed_paths

    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 1:
        raise ValueError('Use distinct positive training seeds')
    if root.exists():
        raise FileExistsError(f'Use a fresh training suite root: {root}')
    baseline = plan(reference, seed=0)
    for arm in ARMS:
        assert json.loads((reference/arm/'study_progress.json').read_text())['status'] == 'complete'
    expected = recipe_signature(Config.fromfile(reference/'configs/guided.py'),
                                reference, 'guided', baseline)
    assert expected == recipe_signature(Config.fromfile(reference/'configs/unguided.py'),
                                       reference, 'unguided', baseline)
    root.mkdir(parents=True)
    pairs = []
    for seed in seeds:
        pair_root = root/f'seed_{seed}'
        # A separate planner process keeps each seed independent of the previous one.
        subprocess.run([sys.executable, __file__, 'plan', '--root', str(pair_root),
                        '--seed', str(seed)], check=True)
        candidate = plan(pair_root, seed)
        assert candidate['initializer_sha256'] != baseline['initializer_sha256']
        assert candidate['lidar_initializer_sha256'] == baseline['lidar_initializer_sha256']
        for arm in ARMS:
            config = Config.fromfile(pair_root/'configs'/f'{arm}.py')
            differences = changed_paths(expected, recipe_signature(config, pair_root, arm, candidate))
            assert not differences, f'Seed {seed} {arm} changed the seed-zero recipe: {differences}'
        pairs.append(dict(seed=seed, root=str(pair_root), plan_sha256=sha(pair_root/'plan.json'),
                          initializer_sha256=candidate['initializer_sha256'], arms=list(ARMS)))
    assert len({pair['initializer_sha256'] for pair in pairs}) == len(pairs)
    suite = dict(reference_root=str(reference), reference_plan_sha256=sha(reference/'plan.json'),
                 pairs=pairs, runs=2*len(pairs), epochs_per_arm=baseline['epochs'],
                 optimizer_updates_per_arm=baseline['optimizer_updates_per_arm'],
                 recipe_verified_against_seed_zero=True)
    write(root/'suite.json', suite)
    return suite


def queue_suite(root):
    suite = json.loads((root/'suite.json').read_text())
    reference = Path(suite['reference_root'])
    assert sha(reference/'plan.json') == suite['reference_plan_sha256']
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summaries = {str(pair['seed']): dict(status='pending', root=pair['root'],
                                           arms={arm: 'pending' for arm in ARMS})
                     for pair in suite['pairs']}
        status = dict(status='running', total_runs=suite['runs'], pairs=summaries)
        try:
            for pair in suite['pairs']:
                pair_root = Path(pair['root'])
                pair_status = summaries[str(pair['seed'])]
                assert sha(pair_root/'plan.json') == pair['plan_sha256']
                status.update(active_seed=pair['seed'], active_root=str(pair_root))
                pair_status['status'] = 'running'
                write(root/'queue_status.json', status)
                with (root/'suite.log').open('a') as log:
                    subprocess.run([sys.executable, __file__, 'queue', '--root', str(pair_root),
                                    '--seed', str(pair['seed'])],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                completed = json.loads((pair_root/'queue_status.json').read_text())
                assert completed['status'] == 'complete'
                for arm in ARMS:
                    progress = json.loads((pair_root/arm/'study_progress.json').read_text())
                    assert progress['status'] == 'complete'
                    assert progress['completed_epochs'] == suite['epochs_per_arm']
                    assert progress['optimizer_updates'] == suite['optimizer_updates_per_arm']
                pair_status.update(status='complete', arms=completed['arms'])
                write(root/'queue_status.json', status)
            status.update(status='complete', active_seed=None, active_root=None,
                          completed_at=datetime.now(timezone.utc).isoformat())
        except BaseException as error:
            pair_status['status'] = 'failed'
            status.update(status='failed', error=repr(error))
            raise
        finally:
            write(root/'queue_status.json', status)


def probe_smoke(root, arm, preflight):
    import torch
    from mmengine.config import Config
    from mmengine.utils import import_modules_from_strings
    from mmdet3d.registry import DATASETS, MODELS
    from mmdet3d.utils import register_all_modules
    from projects.myfusion.hooks.reliability_training_monitor import quality_probe
    torch.set_num_threads(2)
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(root/'configs'/f'{arm}.py')
    import_modules_from_strings(**cfg.custom_imports)
    checkpoint = preflight.parent/'iter_32.pth'
    assert json.loads(preflight.read_text())['status'] == 'passed'
    model = MODELS.build(cfg.model).cuda()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu')['state_dict'], strict=True)
    dataset = DATASETS.build(deepcopy(cfg.test_dataloader.dataset))
    result = quality_probe(model, dataset, frames=1)
    result.update(execution_passed=True, diagnostic_smoke_only=True,
                  production_config_sha256=sha(root/'configs'/f'{arm}.py'),
                  note='One-frame execution test at smoke weights; collapse flags are not production findings.')
    write(root/f'{arm}_diagnostic_smoke.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'queue', 'plan-suite', 'queue-suite', 'probe-smoke'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--seed-zero-root', type=Path)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--preflight', type=Path)
    args = parser.parse_args()
    if args.mode == 'probe-smoke':
        if args.arm is None or args.preflight is None:
            parser.error('probe-smoke requires --arm and --preflight')
        probe_smoke(args.root.resolve(), args.arm, args.preflight)
    elif args.mode == 'plan-suite':
        if args.seed_zero_root is None or args.seeds is None:
            parser.error('plan-suite requires --seed-zero-root and --seeds')
        plan_suite(args.root.resolve(), args.seed_zero_root.resolve(), args.seeds)
    elif args.mode == 'queue-suite':
        queue_suite(args.root.resolve())
    else:
        if args.seed is not None and args.seed < 0:
            parser.error('--seed must be nonnegative')
        (plan if args.mode == 'plan' else queue)(args.root.resolve(), args.seed)
