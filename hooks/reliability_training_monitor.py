"""Training diagnostics and an early score-collapse check; no model updates."""

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from mmengine.dataset import pseudo_collate
from mmengine.hooks import Hook
from mmdet3d.registry import DATASETS, HOOKS

from ..tools.diagnose_sensor_reliability import CASES, case_batch
from ..tools.run_gated_studies import sha, write


@contextmanager
def evaluation_modes(model):
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        # Preserve frozen submodules even when their parent is training.
        for module, training in modes:
            module.training = training


def collapse_sensors(cases, minimum_spread=.02, maximum_mae=.20):
    failed = []
    for sensor, name in enumerate(('camera', 'lidar')):
        relevant = [row for row in cases if row['condition'] == 'clean'
                    or row['condition'].startswith(name + '_')]
        means = [row['mean_quality'][sensor] for row in relevant]
        error = float(np.mean([row['quality_mae'][sensor] for row in cases]))
        if max(means) - min(means) < minimum_spread and error > maximum_mae:
            failed.append(name)
    return failed


def quality_probe(model, dataset, frames=16):
    if len(dataset) != 3769:
        raise ValueError('Quality probes require the full KITTI validation dataset')
    selected = np.random.default_rng(20261214).choice(len(dataset), frames, replace=False)
    fusion = model.fusion_module
    normalizers = [head.standardizer for head in
                   (fusion.camera_reliability, fusion.lidar_reliability)]
    before = [deepcopy(norm.state_dict()) for norm in normalizers]
    results = []
    with evaluation_modes(model), torch.no_grad():
        for condition, severity in CASES:
            scores, gates = [], []
            for index in selected:
                sample, target = case_batch(dataset[int(index)], condition, severity)
                batch = model.data_preprocessor(pseudo_collate([sample]), training=False)
                logits = []
                handles = [gate.register_forward_hook(
                    lambda module, inputs, output: logits.append(output.detach().cpu()))
                    for gate in fusion.bottleneck_gates]
                try:
                    _, output = model.extract_feat(batch['inputs'], batch['data_samples'],
                                                   return_fusion_output=True)
                finally:
                    for handle in handles:
                        handle.remove()
                q = output['modality_quality'].detach().cpu()
                if not torch.isfinite(q).all() or len(logits) != len(fusion.bottleneck_gates):
                    raise RuntimeError('Invalid reliability/gate diagnostics')
                bias = q.clamp(1e-4, 1-1e-4).log()
                bias = bias[:, 0] - bias[:, 1]
                gates.append(torch.stack([
                    (value + fusion.reliability_strength * bias[:, None, None]).sigmoid().mean()
                    for value in logits]).mean())
                scores.append(q.squeeze(0))
            values = torch.stack(scores)
            targets = values.new_tensor(target)
            results.append(dict(condition=condition, severity=severity,
                                mean_quality=values.mean(0).tolist(),
                                quality_mae=(values-targets).abs().mean(0).tolist(),
                                mean_camera_gate=float(torch.stack(gates).mean())))
    for norm, expected in zip(normalizers, before):
        if not all(torch.equal(norm.state_dict()[key], value) for key, value in expected.items()):
            raise RuntimeError('Quality probe changed normalization buffers')
    return dict(frames=frames, dataset_indices=selected.tolist(),
                quality_order=['camera', 'lidar'], cases=results,
                collapsed_sensors=collapse_sensors(results),
                normalization_buffers_unchanged=True,
                note='Diagnostic subset only, no detection AP; MAE is unweighted over this severity grid.')


@HOOKS.register_module()
class ReliabilityTrainingMonitor(Hook):
    priority = 'LOWEST'

    def __init__(self, initializer_checkpoint, initializer_sha256,
                 interval=100, early_epochs=(4,), frames=16):
        self.initializer_checkpoint = initializer_checkpoint
        self.initializer_sha256 = initializer_sha256
        self.interval, self.early_epochs, self.frames = interval, tuple(early_epochs), frames

    def before_train(self, runner):
        if sha(self.initializer_checkpoint) != self.initializer_sha256:
            raise RuntimeError('Shared initializer bytes changed')
        if runner.iter == 0:
            expected = torch.load(self.initializer_checkpoint, map_location='cpu')['state_dict']
            actual = runner.model.state_dict()
            if actual.keys() != expected.keys():
                raise RuntimeError('Cold model differs from common initializer graph')
            for name, value in actual.items():
                if not torch.equal(value.detach().cpu(), expected[name]):
                    raise RuntimeError('Cold initializer mismatch: ' + name)
        self.runner, self.pending = runner, None
        self.handle = runner.model.fusion_module.register_forward_hook(self.capture)

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        self.samples = data_batch['data_samples']

    def capture(self, module, inputs, output):
        if not module.training or (self.runner.iter + 1) % self.interval:
            return
        q = output['modality_quality'].detach().cpu()
        targets = q.new_tensor([sample.metainfo['modality_quality_target'] for sample in self.samples])
        self.pending = dict(microbatch=self.runner.iter + 1,
                            mean_quality=q.mean(0).tolist(),
                            quality_mae=(q-targets).abs().mean(0).tolist())

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self.pending is not None:
            write(Path(runner.work_dir)/'quality_latest.json', self.pending)
            with (Path(runner.work_dir)/'quality_training.jsonl').open('a') as stream:
                stream.write(json.dumps(self.pending, allow_nan=False)+'\n')
            self.pending = None

    def before_val_epoch(self, runner):
        epoch = int(runner.epoch)
        if epoch not in self.early_epochs:
            return
        path = Path(runner.work_dir)/f'quality_probe_epoch_{epoch}.json'
        if path.exists():
            result = json.loads(path.read_text())
        else:
            dataset = DATASETS.build(deepcopy(runner.cfg.test_dataloader.dataset))
            result = quality_probe(runner.model, dataset, self.frames)
            result.update(epoch=epoch, microbatch=runner.iter)
            write(path, result)
        if result['collapsed_sensors']:
            message = 'Quality-score collapse needs diagnosis: ' + ', '.join(result['collapsed_sensors'])
            write(Path(runner.work_dir)/'diagnosis_required.json', dict(reason=message, probe=str(path)))
            raise RuntimeError(message)

    def after_train(self, runner):
        self.handle.remove()
