#!/usr/bin/env python3
"""Bounded single-warp screening, then independent cohort confirmation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

from run_native_rt_cohort_probe import run_case
from run_native_trace_merge_timing import gpu_snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    state = dict(state='running', runs=[], selected={},
                 binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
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
        name = f'{phase}-s{scene}-d{directions.index(direction)}-r{repeat}-{order}-warm{int(warm)}'
        directory = out / name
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
                    for probe, orders in [('trace_work', ['trace_first', 'inverted']),
                                          ('multi_trace', ['group_a_first', 'group_b_first'])]:
                        for order in (orders if repeat % 2 == 0 else orders[::-1]):
                            execute(scene, selected, 'confirm', repeat, probe, order, warm)
        state['state'] = 'complete'
    except Exception as error:
        state['state'] = 'failed'
        state['error'] = repr(error)
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
