"""Run the paired KITTI held-out LiDAR range-noise evaluation."""

import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
from statistics import mean

from projects.myfusion.tools.evaluate_reliability_score_controls import (
    fixed_plan, now, read, reference_files,
)
from projects.myfusion.tools.evaluate_reliability_v2 import (
    METRIC, RANGE_NOISE, RANGE_SEVERITIES, sha, sources, write,
)
from projects.myfusion.tools.run_reliability_lidar_multiseed import CONTROL, NATIVE, run_stage


CAP_MIB = 2048
MIN_FREE_MIB = 7168


def plan(seed_zero, multiseed, output):
    if output.exists():
        raise FileExistsError(f'Use a fresh evaluation directory: {output}')
    from projects.myfusion.transforms.sensor_reliability import (
        AZIMUTH_KNOTS, CARTESIAN_NOISE_STD_METRES, CONDITIONS, RANGE_NOISE as transform_name,
    )

    assert transform_name == RANGE_NOISE and RANGE_NOISE not in CONDITIONS
    assert read(multiseed/'queue_status.json')['status'] == 'complete'
    pinned_references = {}
    pairs = []
    source_hashes = sources()
    for seed, root in enumerate([seed_zero, multiseed/'seed_1/native', multiseed/'seed_2/native']):
        report, files = reference_files(root)
        pinned_references.update(files)
        parent = report['plan']
        assert parent['seed'] == seed and parent['validation_samples'] == 3769
        arms = {name: parent['arms'][name] for name in ('guided', 'lidar')}
        for asset in arms.values():
            for field in ('checkpoint', 'config'):
                assert sha(asset[field]) == asset[field+'_sha256']
        for severity in RANGE_SEVERITIES:
            native = output/f'seed_{seed}'/f'severity_{severity:.2f}'/'native'
            record = dict(seed=seed, study='heldout_range_noise', arms=arms, sources=source_hashes,
                          validation_samples=3769, reference_files=files,
                          jobs=[dict(arm='guided', condition=RANGE_NOISE, severity=severity)])
            write(native/'plan.json', record)
            pairs.append(dict(seed=seed, severity=severity, native=str(native),
                              native_plan_sha256=sha(native/'plan.json'),
                              selected_epoch=arms['guided']['selected_epoch']))
    write(output/'plan.json', dict(
        created_at=now(), pairs=pairs, total_cases=2*len(pairs), sources=source_hashes,
        reference_files=pinned_references, allocator_cap_mib=CAP_MIB, min_free_vram_mib=MIN_FREE_MIB,
        corruption=dict(name=RANGE_NOISE, azimuth_knots=AZIMUTH_KNOTS,
                        cartesian_std_at_full_severity_m=CARTESIAN_NOISE_STD_METRES,
                        rng='SeedSequence([0, sample_idx]); same unit noise field at both severities',
                        range_std='sqrt(3) times the original per-axis noise standard deviation',
                        camera='unchanged'),
        primary='Per-seed and severity moderate 3D AP40 difference, predicted minus fixed.',
        continuation='Both seed 0 moderate passes must pass memory and validation checks. '
                     'Run all remaining cases regardless of AP.'))


def evaluation_result(directory, budget):
    data, _ = reference_files(directory)
    result, = data['results']
    assert result['status'] == 'complete' and result['validation_samples'] == 3769
    assert result['normalization_buffers_unchanged']
    assert result['peak_cuda_reserved_mib'] <= budget
    return result


def paired_result(pair, native, fixed):
    assert native['condition'] == fixed['condition'] == RANGE_NOISE
    assert native['severity'] == fixed['severity'] == pair['severity']
    assert fixed['checkpoint_sha256'] == native['checkpoint_sha256']
    assert fixed['config_sha256'] == native['config_sha256']
    assert fixed['score_mode'] == 'fixed' and fixed['predicted_quality_verified']
    assert fixed['predicted_metrics'] == native['metrics']
    assert abs(fixed['mean_gate_bias'] - fixed['predicted_mean_gate_bias']) < 1e-6
    results = {}
    for mode, data in [('predicted', native), ('fixed', fixed)]:
        seconds = (datetime.fromisoformat(data['completed_at'])
                   - datetime.fromisoformat(data['started_at'])).total_seconds()
        results[mode] = dict(ap40=data['metrics'][METRIC], mean_camera_gate=data['mean_camera_gate'],
                             seconds=seconds, peak_cuda_reserved_mib=data['peak_cuda_reserved_mib'])
    return dict(seed=pair['seed'], severity=pair['severity'], selected_epoch=pair['selected_epoch'],
                **results, predicted_minus_fixed_ap40=results['predicted']['ap40'] - results['fixed']['ap40'])


def queue(output):
    record = read(output/'plan.json')
    assert record['sources'] == sources()
    assert all(sha(path) == digest for path, digest in record['reference_files'].items())
    assert record['allocator_cap_mib'] == CAP_MIB and record['min_free_vram_mib'] == MIN_FREE_MIB
    os.environ['ABFUSE_EVAL_MAX_VRAM_MIB'] = str(CAP_MIB)
    os.environ['ABFUSE_EVAL_MIN_FREE_VRAM_MIB'] = str(MIN_FREE_MIB)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = dict(status='running', total_cases=record['total_cases'], completed_cases=0,
                      pilot_passed=False)
        results = []
        try:
            for pair in record['pairs']:
                native = Path(pair['native'])
                fixed = native.with_name('fixed')
                assert sha(native/'plan.json') == pair['native_plan_sha256']
                status.update(seed=pair['seed'], severity=pair['severity'])
                for mode, directory, script in [('predicted', native, NATIVE), ('fixed', fixed, CONTROL)]:
                    status.update(stage=mode, stage_root=str(directory), updated_at=now())
                    write(output/'queue_status.json', status)
                    if mode == 'fixed' and not fixed.exists():
                        fixed_plan(native, fixed)
                    run_stage(directory, script, native.parent/f'{mode}.log')
                    evaluation_result(directory, CAP_MIB)
                    status['completed_cases'] += 1
                results.append(paired_result(pair, evaluation_result(native, CAP_MIB),
                                             evaluation_result(fixed, CAP_MIB)))
                status['pilot_passed'] = True
                write(output/'comparison.json', dict(plan=record, results=results,
                    mean_predicted_minus_fixed_ap40=mean(r['predicted_minus_fixed_ap40'] for r in results)))
                write(output/'queue_status.json', status)
            assert status['completed_cases'] == status['total_cases'] == 12
            status.update(status='complete', stage=None, stage_root=None, completed_at=now())
        except BaseException as error:
            status.update(status='failed', error=repr(error))
            raise
        finally:
            write(output/'queue_status.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'queue'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed-zero-native', type=Path)
    parser.add_argument('--multiseed', type=Path)
    args = parser.parse_args()
    if args.mode == 'plan':
        if args.seed_zero_native is None or args.multiseed is None:
            parser.error('plan requires --seed-zero-native and --multiseed')
        plan(args.seed_zero_native.resolve(), args.multiseed.resolve(), args.output.resolve())
    else:
        queue(args.output.resolve())


if __name__ == '__main__':
    main()
