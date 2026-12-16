"""Fresh matched KITTI pair, sequential workers, and aligned checkpoint resume."""

import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from projects.myfusion.tools.run_gated_studies import sha, write


ARMS = ('guided', 'unguided')
LIDAR_SHA = '296b97413d3f6813f6c75cb481a575ad10e9d1bee7126c8b2c7da41abd6d0d5b'
FROZEN = ('voxel_encoder.', 'middle_encoder.', 'backbone.', 'neck.', 'bbox_head.')


def plan(root):
    import torch
    from mmengine.config import Config
    from mmengine.utils import import_modules_from_strings
    from mmdet3d.registry import MODELS
    from mmdet3d.utils import register_all_modules
    if (root/'plan.json').exists():
        record = json.loads((root/'plan.json').read_text())
        assert sha(root/'initializer.pth') == record['initializer_sha256']
        for arm in ARMS:
            assert sha(root/'configs'/f'{arm}.py') == record['configs'][arm]
        return record
    root.mkdir(parents=True, exist_ok=False)
    (root/'configs').mkdir()
    register_all_modules(init_default_scope=True)
    project = Path(__file__).resolve().parents[1]
    cfg = Config.fromfile(project/'configs/kitti_reliability_v2.py')
    assert sha(cfg.load_from) == LIDAR_SHA
    import_modules_from_strings(**cfg.custom_imports)
    torch.manual_seed(0)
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
    record = dict(status='planned', order=ARMS, seed=0, epochs=40,
                  physical_batch=6, accumulation=8, microbatches_per_epoch=1238,
                  total_microbatches_per_arm=49520, optimizer_updates_per_arm=6190,
                  lidar_initializer_sha256=LIDAR_SHA, initializer_sha256=initializer_sha,
                  configs=hashes, shared_full_initialization=True,
                  early_quality_probe=dict(epoch=4, validation_frames=16,
                                           collapse_spread_threshold=.02, mae_threshold=.20),
                  recovery='Full native/archived checkpoints at epochs divisible by four.',
                  note='Seed-zero training pair only; corruption AP evaluation and additional seeds follow after inspection.')
    write(root/'plan.json', record)
    return record


def queue(root):
    record = plan(root)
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
    parser.add_argument('mode', choices=('plan', 'queue', 'probe-smoke'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--preflight', type=Path)
    args = parser.parse_args()
    if args.mode == 'probe-smoke':
        if args.arm is None or args.preflight is None:
            parser.error('probe-smoke requires --arm and --preflight')
        probe_smoke(args.root.resolve(), args.arm, args.preflight)
    else:
        (plan if args.mode == 'plan' else queue)(args.root.resolve())
