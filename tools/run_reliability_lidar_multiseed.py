"""Evaluate predicted and fixed reliability guidance for KITTI seeds 1 and 2."""

import argparse
import fcntl
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from projects.myfusion.tools.evaluate_reliability_score_controls import (
    fixed_plan, now, read, reference_files,
)
from projects.myfusion.tools.evaluate_reliability_v2 import (
    ARMS, CASES, METRIC, plan as native_plan, sha, sources, write,
)


NATIVE = 'evaluate_reliability_v2.py'
CONTROL = 'evaluate_reliability_score_controls.py'
LIDAR_CASES = tuple((c, s) for c, s in CASES if c.startswith('lidar_'))


def plan(training, output):
    if output.exists():
        raise FileExistsError(f'Use a fresh evaluation directory: {output}')
    suite_path = training/'suite.json'
    suite = read(suite_path)
    assert read(training/'queue_status.json')['status'] == 'complete'
    assert [pair['seed'] for pair in suite['pairs']] == [1, 2]
    pairs = []
    for pair in suite['pairs']:
        seed = pair['seed']
        train_root = Path(pair['root'])
        assert sha(train_root/'plan.json') == pair['plan_sha256']
        native = output/f'seed_{seed}'/'native'
        record = native_plan(train_root, native, lidar_pair_only=True)
        assert record['seed'] == seed and len(record['jobs']) == 12
        pairs.append(dict(seed=seed, native=str(native), native_plan_sha256=sha(native/'plan.json'),
                          fixed=str(native.with_name('fixed'))))
    write(output/'plan.json', dict(pairs=pairs, training_suite=str(suite_path),
          training_suite_sha256=sha(suite_path), sources=sources(), total_cases=36,
          primary='Mean of six per-condition AP40 differences, guided predicted minus guided fixed.',
          secondary='Guided predicted minus unguided (guidance off), at each condition.',
          created_at=now()))


def run_stage(output, script, log):
    if (output/'queue_status.json').exists() and read(output/'queue_status.json')['status'] == 'complete':
        reference_files(output)
        return
    plan_hash = sha(output/'plan.json')
    preflight = output/'preflight.json'
    executable = str(Path(__file__).with_name(script))
    with log.open('a') as stream:
        if not preflight.exists():
            subprocess.run([sys.executable, executable, 'smoke', '--output', str(output)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        checked = read(preflight)
        assert checked['status'] == 'passed' and checked['plan_sha256'] == plan_hash
        subprocess.run([sys.executable, executable, 'queue', '--output', str(output)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def summarize(seed, native_dir, fixed_dir):
    native, _ = reference_files(native_dir)
    fixed, _ = reference_files(fixed_dir)
    assert native['plan']['seed'] == fixed['plan']['seed'] == seed
    assert len(native['results']) == 12 and len(fixed['results']) == 6
    scores = {(r['arm'], r['condition'], r['severity']): r for r in native['results']}
    fixed_scores = {(r['condition'], r['severity']): r for r in fixed['results']}
    cases = []
    for condition, severity in LIDAR_CASES:
        guided, unguided = (scores[(arm, condition, severity)] for arm in ARMS)
        control = fixed_scores[(condition, severity)]
        assert control['checkpoint_sha256'] == guided['checkpoint_sha256']
        assert control['predicted_metrics'] == guided['metrics'] and control['predicted_quality_verified']
        predicted_ap, unguided_ap, fixed_ap = (r['metrics'][METRIC] for r in (guided, unguided, control))
        cases.append(dict(condition=condition, severity=severity, guided_predicted=predicted_ap,
                          unguided=unguided_ap, guided_fixed=fixed_ap,
                          predicted_minus_fixed=predicted_ap-fixed_ap,
                          guided_minus_unguided=predicted_ap-unguided_ap))
    return dict(seed=seed, cases=cases,
                mean_predicted_minus_fixed=mean(r['predicted_minus_fixed'] for r in cases),
                mean_guided_minus_unguided=mean(r['guided_minus_unguided'] for r in cases))


def queue(output):
    record = read(output/'plan.json')
    assert sha(record['training_suite']) == record['training_suite_sha256']
    assert record['sources'] == sources()
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(status='running', total_cases=record['total_cases'], completed_cases=0)
        results = []
        try:
            for pair in record['pairs']:
                seed = pair['seed']
                native, fixed = Path(pair['native']), Path(pair['fixed'])
                assert sha(native/'plan.json') == pair['native_plan_sha256']
                state.update(seed=seed, stage='native', stage_root=str(native), updated_at=now())
                write(output/'queue_status.json', state)
                run_stage(native, NATIVE, native.parent/'native.log')
                state.update(completed_cases=state['completed_cases']+12, stage='fixed',
                             stage_root=str(fixed), updated_at=now())
                write(output/'queue_status.json', state)
                if not fixed.exists():
                    fixed_plan(native, fixed)
                run_stage(fixed, CONTROL, fixed.parent/'fixed.log')
                results.append(summarize(seed, native, fixed))
                state['completed_cases'] += 6
                write(output/'comparison.json', dict(plan=record, results=results))
            assert state['completed_cases'] == state['total_cases']
            state.update(status='complete', stage=None, stage_root=None, completed_at=now())
        except BaseException as error:
            state.update(status='failed', error=repr(error))
            raise
        finally:
            write(output/'queue_status.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'queue'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--training', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.mode == 'plan':
        if args.training is None:
            parser.error('plan requires --training')
        plan(args.training.resolve(), output)
    else:
        queue(output)


if __name__ == '__main__':
    main()
