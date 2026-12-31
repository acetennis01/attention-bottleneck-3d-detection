"""Run the guidance-off control on the same held-out range-noise frames."""

import argparse
from copy import deepcopy
from datetime import datetime
import fcntl
import os
from pathlib import Path
from statistics import mean

from projects.myfusion.tools.evaluate_reliability_score_controls import now, read, reference_files
from projects.myfusion.tools.evaluate_reliability_v2 import (
    METRIC, RANGE_NOISE, RANGE_SEVERITIES, completed, sha, sources, write,
)
from projects.myfusion.tools.run_reliability_lidar_multiseed import NATIVE, run_stage
from projects.myfusion.tools.run_reliability_range_noise import (
    CAP_MIB, MIN_FREE_MIB, evaluation_result, paired_result,
)


def plan(reference, output):
    if output.exists():
        raise FileExistsError(f'Use a fresh evaluation directory: {output}')
    earlier, pinned = reference_files(reference)
    original = earlier['plan']
    current = sources()
    assert read(reference/'queue_status.json')['completed_cases'] == original['total_cases'] == 12
    assert all(current.get(name) == digest for name, digest in original['sources'].items())
    assert original['allocator_cap_mib'] == CAP_MIB and original['min_free_vram_mib'] == MIN_FREE_MIB
    earlier_rows = {(row['seed'], row['severity']): row for row in earlier['results']}
    assert set(earlier_rows) == {(seed, severity) for seed in range(3) for severity in RANGE_SEVERITIES}
    pairs = []
    for pair in original['pairs']:
        seed, severity = pair['seed'], pair['severity']
        native = Path(pair['native'])
        fixed = native.with_name('fixed')
        predicted_report, native_files = reference_files(native)
        _, fixed_files = reference_files(fixed)
        pinned.update(native_files)
        pinned.update(fixed_files)
        record = deepcopy(predicted_report['plan'])
        assert record['seed'] == seed and sha(native/'plan.json') == pair['native_plan_sha256']
        assert record['jobs'] == [dict(arm='guided', condition=RANGE_NOISE, severity=severity)]
        predicted = evaluation_result(native, CAP_MIB)
        fixed_result = evaluation_result(fixed, CAP_MIB)
        assert paired_result(pair, predicted, fixed_result) == earlier_rows[(seed, severity)]
        path, _ = completed(native, 'guided', RANGE_NOISE, severity)
        scores = path.with_name('quality_scores.npz')
        record.update(sources=current, created_at=now(),
                      reference_evaluation=dict(
                          plan=str(native/'plan.json'), plan_sha256=native_files[str(native/'plan.json')],
                          comparison=str(native/'comparison.json'),
                          comparison_sha256=native_files[str(native/'comparison.json')]),
                      reference_cases={f'guided/{RANGE_NOISE}_{severity:.2f}': dict(
                          report=str(path), report_sha256=sha(path),
                          scores=str(scores), scores_sha256=sha(scores))})
        record['arms']['guided'].update(native_reliability_strength=1.,
                                        evaluation_reliability_strength=0.)
        case = output/f'seed_{seed}'/f'severity_{severity:.2f}'
        write(case/'plan.json', record)
        pairs.append(dict(seed=seed, severity=severity, case=str(case),
                          plan_sha256=sha(case/'plan.json'),
                          predicted_ap40=predicted['metrics'][METRIC],
                          fixed_ap40=fixed_result['metrics'][METRIC]))
    assert len(pairs) == 6
    write(output/'plan.json', dict(
        created_at=now(), total_cases=6, pairs=pairs, sources=current, reference_files=pinned,
        allocator_cap_mib=CAP_MIB, min_free_vram_mib=MIN_FREE_MIB,
        protocol='Same guided checkpoint and corruption. Set reliability strength to zero. '
                 'Leave the learned bottleneck gate in place.'))


def queue(output):
    plan = read(output/'plan.json')
    assert plan['sources'] == sources()
    assert all(sha(path) == expected for path, expected in plan['reference_files'].items())
    assert plan['allocator_cap_mib'] == CAP_MIB and plan['min_free_vram_mib'] == MIN_FREE_MIB
    os.environ['ABFUSE_EVAL_MAX_VRAM_MIB'] = str(CAP_MIB)
    os.environ['ABFUSE_EVAL_MIN_FREE_VRAM_MIB'] = str(MIN_FREE_MIB)
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = dict(status='running', total_cases=6, completed_cases=0)
        results = []
        try:
            for pair in plan['pairs']:
                case = Path(pair['case'])
                assert sha(case/'plan.json') == pair['plan_sha256']
                status.update(seed=pair['seed'], severity=pair['severity'],
                              active_case=str(case), updated_at=now())
                write(output/'queue_status.json', status)
                run_stage(case, NATIVE, case/'guidance_off.log')
                result = evaluation_result(case, CAP_MIB)
                assert result['evaluation_reliability_strength'] == 0.
                assert result['same_checkpoint_quality_verified']
                assert result['native_metrics'][METRIC] == pair['predicted_ap40']
                assert result['severity'] == pair['severity'] and result['condition'] == RANGE_NOISE
                off = result['metrics'][METRIC]
                predicted_delta = pair['predicted_ap40'] - off
                fixed_delta = pair['fixed_ap40'] - off
                seconds = (datetime.fromisoformat(result['completed_at'])
                           - datetime.fromisoformat(result['started_at'])).total_seconds()
                results.append(dict(seed=pair['seed'], severity=pair['severity'],
                                    predicted_ap40=pair['predicted_ap40'], fixed_ap40=pair['fixed_ap40'],
                                    off_ap40=off, predicted_minus_off_ap40=predicted_delta,
                                    fixed_minus_off_ap40=fixed_delta, seconds=seconds,
                                    peak_cuda_reserved_mib=result['peak_cuda_reserved_mib']))
                write(output/'comparison.json', dict(
                    plan=plan, results=results,
                    mean_predicted_minus_off_ap40=mean(row['predicted_minus_off_ap40'] for row in results),
                    mean_fixed_minus_off_ap40=mean(row['fixed_minus_off_ap40'] for row in results)))
                status['completed_cases'] = len(results)
                write(output/'queue_status.json', status)
            assert status['completed_cases'] == status['total_cases']
            status.update(status='complete', active_case=None, completed_at=now())
        except BaseException as error:
            status.update(status='failed', error=repr(error))
            raise
        finally:
            write(output/'queue_status.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'queue'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    if args.mode == 'plan':
        if args.reference is None:
            parser.error('plan requires --reference')
        plan(args.reference.resolve(), args.output.resolve())
    else:
        queue(args.output.resolve())


if __name__ == '__main__':
    main()
