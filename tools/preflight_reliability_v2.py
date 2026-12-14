"""Disposable real-KITTI execution check, not production training or AP."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmdet3d.utils import register_all_modules

from projects.myfusion.tools.run_gated_studies import sha, write
from projects.myfusion.tools.smoke_camera_v2 import Checks, LIDAR_PREFIXES


LIDAR_SHA = '296b97413d3f6813f6c75cb481a575ad10e9d1bee7126c8b2c7da41abd6d0d5b'


class OptimizerSteps(Hook):
    """Attach after Runner.train has built the real optimizer wrapper."""

    def __init__(self):
        self.count, self.handle = 0, None

    def before_train(self, runner):
        self.handle = runner.optim_wrapper.optimizer.register_step_post_hook(
            lambda *args: setattr(self, 'count', self.count + 1))

    def remove(self):
        if self.handle is not None:
            self.handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('guided', 'unguided'), default='guided')
    parser.add_argument('--work-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.work_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', arm=args.arm, execution_smoke_only=True,
                  production_training_started=False, detector_ap_measured=False)
    try:
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.8)
        register_all_modules(init_default_scope=True)
        name = 'kitti_reliability_v2' + ('_unguided' if args.arm == 'unguided' else '') + '.py'
        source = Path(__file__).resolve().parents[1]/'configs'/name
        cfg = Config.fromfile(source)
        assert sha(cfg.load_from) == LIDAR_SHA
        report.update(source_config_sha256=sha(source), lidar_checkpoint_sha256=LIDAR_SHA)
        cfg.work_dir, cfg.launcher, cfg.resume = str(root), 'none', False
        cfg.train_cfg = dict(type='IterBasedTrainLoop', max_iters=16, val_interval=1000)
        cfg.val_cfg = cfg.val_dataloader = cfg.val_evaluator = None
        cfg.test_cfg = cfg.test_dataloader = cfg.test_evaluator = None
        cfg.param_scheduler = []
        cfg.train_dataloader.num_workers = 0
        cfg.train_dataloader.persistent_workers = False
        cfg.train_dataloader.dataset.dataset.indices = 96
        cfg.default_hooks.checkpoint = dict(type='CheckpointHook', by_epoch=False,
                                            interval=16, max_keep_ckpts=1, save_last=True)
        cfg.default_hooks.logger.interval = 8
        cfg.dump(root/'smoke_resolved_config.py')
        runner = Runner.from_cfg(cfg)
        model = runner.model
        for name in ('voxel_encoder', 'middle_encoder', 'backbone', 'neck', 'bbox_head'):
            getattr(model, name).requires_grad_(False).eval()
        runner.register_hook(Checks(report, cfg.load_from, expect_masking=False))
        steps = OptimizerSteps()
        runner.register_hook(steps)
        try:
            runner.train()
        finally:
            steps.remove()
        assert steps.count == 2
        saved = torch.load(root/'iter_16.pth', map_location='cpu')
        assert saved['optimizer']['state']
        model.load_state_dict(saved['state_dict'], strict=True)
        model.eval()
        raw = next(iter(runner.train_dataloader))

        def fresh():
            return model.data_preprocessor(deepcopy(raw), training=False)

        processed = fresh()
        model.zero_grad(set_to_none=True)
        losses = model(**processed, mode='loss')
        detection, _ = model.parse_losses({k: v for k, v in losses.items()
                                           if k != 'loss_reliability' and k != 'loss_camera_aux'})
        fusion = model.fusion_module
        heads = (fusion.camera_reliability, fusion.lidar_reliability)
        quality_params = [p for head in heads for p in head.parameters()]
        gradients = torch.autograd.grad(detection, quality_params, allow_unused=True,
                                        retain_graph=True)
        assert all(g is None for g in gradients)
        quality_grads = torch.autograd.grad(losses['loss_reliability'], quality_params,
                                            retain_graph=True)
        assert all(torch.isfinite(g).all() for g in quality_grads)
        assert any(g.abs().max() > 0 for g in quality_grads)
        groups = dict(camera=model.img_backbone.parameters(),
                      bottlenecks=[fusion.bottleneck_tokens],
                      gates=fusion.bottleneck_gates.parameters())
        detection.backward()
        for name, params in groups.items():
            grads = [p.grad for p in params if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads), name
            assert any(g.abs().max() > 0 for g in grads), name
        assert all(p.grad is None for name, p in model.named_parameters()
                   if name.startswith(LIDAR_PREFIXES))
        model.zero_grad(set_to_none=True)
        normalizers = [deepcopy(head.standardizer.state_dict()) for head in heads]
        captures = []
        handle = fusion.register_forward_hook(lambda module, inputs, result: captures.append(
            (inputs[1].detach().clone(), result['bev_features'].detach().clone(),
             result['modality_quality'].detach().clone())))
        try:
            with torch.no_grad():
                model(**fresh(), mode='predict')
                poisoned = fresh()
                for sample in poisoned['data_samples']:
                    sample.set_metainfo(dict(modality_quality_target=(float('nan'), float('nan')),
                                             sensor_severity=float('nan')))
                model(**poisoned, mode='predict')
                fusion.camera_mode = 'missing'
                model(**fresh(), mode='predict')
        finally:
            handle.remove()
        assert len(captures) == 3
        assert torch.equal(captures[0][1], captures[1][1])
        assert torch.equal(captures[0][2], captures[1][2])
        assert torch.equal(captures[2][0], captures[2][1])
        for head, before in zip(heads, normalizers):
            assert all(torch.equal(head.standardizer.state_dict()[key], value)
                       for key, value in before.items())
        report.update(status='passed', microbatches=16, optimizer_updates=steps.count,
                      strict_checkpoint_reload=True, quality_bce_finite=True,
                      detection_does_not_train_quality_heads=True,
                      detection_gradient_groups=list(groups),
                      inference_ignores_quality_targets=True,
                      normalizers_frozen_during_prediction=True,
                      exact_explicit_missing_feature_identity=True,
                      checkpoint_sha256=sha(root/'iter_16.pth'))
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        write(root/'report.json', report)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
