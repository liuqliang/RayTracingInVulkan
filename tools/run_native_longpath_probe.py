#!/usr/bin/env python3
"""Bounded single-warp screening, then independent cohort confirmation."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile

from run_native_rt_cohort_probe import (run_case, SHADER_TYPES, MULTI_TRACE_SHADER_TYPES,
                                       summarize_run, summarize_multi_trace_run)
from run_native_trace_merge_timing import gpu_snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    binary = args.binary.resolve()
    out = args.output_dir.resolve()
    orders_by_probe = [('trace_work', tuple(SHADER_TYPES)),
                       ('multi_trace', tuple(MULTI_TRACE_SHADER_TYPES))]
    if orders_by_probe != [('trace_work', ('trace_first', 'work_first')),
                           ('multi_trace', ('group_a_first', 'group_b_first'))]:
        raise RuntimeError('Probe order contract changed; review campaign before launch')
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    # Keep the lock for the entire campaign; never run two writers in one directory.
    lock = (out / 'campaign.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    if args.resume:
        state = json.loads((out / 'status.json').read_text())
        if state['binary_sha256'] != digest:
            raise RuntimeError('Resume binary hash differs')
        if state['state'] != 'failed':
            raise RuntimeError('Resume requires a failed campaign')
        for row in state['runs']:
            analyze = summarize_run if row['probe'] == 'trace_work' else summarize_multi_trace_run
            # Status JSON stores tuples as lists (e.g. boundary SM/warp pairs).
            measured = json.loads(json.dumps(analyze(Path(row['csv']), 16)))
            if any(row.get(k) != v for k, v in measured.items()):
                raise RuntimeError('Saved result differs from raw evidence: ' + row['csv'])
            if not Path(row['log']).is_file():
                raise RuntimeError('Missing saved log: ' + row['log'])
        backup = out / ('status-before-resume-' + str(len(state.get('resume_history', []))) + '.json')
        with backup.open('x') as stream:
            json.dump(state, stream, indent=2)
        state.setdefault('resume_history', []).append(dict(
            completed=len(state['runs']), error=state.get('error'), backup=str(backup)))
        state.pop('error', None)
        state['state'] = 'running'
    else:
        state = dict(state='running', runs=[], selected={}, binary_sha256=digest)
    def save():
        temporary = out / 'status.tmp'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(out / 'status.json')
    # Extent 32x4 gives aspect 8: x=.075 has the angular scale of y=.6.
    directions = ['0,0', '-0.075,0', '0.075,0', '0,-0.6', '0,0.6']
    for key in list(os.environ):
        if key.startswith('RT_COHORT_') or key in ('LD_PRELOAD', 'VULKAN_SIM_WORKLOAD_MANIFEST'):
            os.environ.pop(key)
    def execute(scene, direction, phase, repeat, probe='trace_work', order='trace_first', warm=False):
        identity = dict(scene=scene, direction=direction, phase=phase, repetition=repeat,
                        probe=probe, order=order, warm=warm)
        completed = [r for r in state['runs'] if all(r.get(k) == v for k, v in identity.items())]
        if len(completed) > 1:
            raise RuntimeError('Duplicate completed case: ' + str(identity))
        if completed:
            return
        name = f'{phase}-s{scene}-d{directions.index(direction)}-r{repeat}-{order}-warm{int(warm)}'
        directory = out / name
        if directory.exists():
            directory = Path(tempfile.mkdtemp(prefix=name + '-retry-', dir=out))
        else:
            directory.mkdir()
        state['current'] = name
        save()
        before = gpu_snapshot()
        os.environ['RT_COHORT_RAY_NDC'] = direction
        os.environ.pop('RT_COHORT_TIMING_OUTPUT', None)
        if warm:
            os.environ['RT_COHORT_TIMING_OUTPUT'] = str(directory / 'timing.csv')
            os.environ['RT_COHORT_WARMUPS'] = '8192'
        result = run_case(binary, directory, Path('/usr/share/vulkan/icd.d/nvidia_icd.json'),
                          scene, order, 16, repeat, 32, 600, probe, 'NVIDIA GeForce RTX 5060')
        result.update(phase=phase, scene=scene, direction=direction, warm=warm,
                      dispatches=8448 if warm else 1, gpu_before=before, gpu_after=gpu_snapshot())
        state['runs'].append(result)
        save()
        print(name, result['observed_order'], flush=True)
    try:
        for scene in (9, 10):
            for repeat in range(2):
                for direction in (directions if repeat == 0 else directions[::-1]):
                    execute(scene, direction, 'screen', repeat)
            scores = {d: statistics.median(r['trace_begin_to_boundary_mean'] for r in state['runs']
                       if r['phase'] == 'screen' and r['scene'] == scene and r['direction'] == d)
                      for d in directions}
            selected = max(directions, key=scores.get)
            state['selected'][str(scene)] = dict(direction=selected, screening_scores=scores)
            save()
            for repeat in range(3):
                for warm in ([False, True] if repeat % 2 == 0 else [True, False]):
                    for probe, orders in orders_by_probe:
                        for order in (orders if repeat % 2 == 0 else orders[::-1]):
                            execute(scene, selected, 'confirm', repeat, probe, order, warm)
        state['state'] = 'complete'
    except Exception as error:
        state['state'] = 'failed'
        state['error'] = repr(error)
        raise
    finally:
        save()
        lock.close()


if __name__ == '__main__':
    main()
