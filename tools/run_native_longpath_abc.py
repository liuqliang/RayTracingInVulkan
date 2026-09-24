#!/usr/bin/env python3
"""36-process A/B/C follow-up using frozen Car/Robot longpath directions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    state = dict(state='running', completed_blocks=[], planned_processes=36)
    def save():
        tmp = out / 'status.tmp'
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        tmp.replace(out / 'status.json')
    try:
        for warmups in (64, 8192):
            for scene, direction in ((9, '0,0'), (10, '0.075,0')):
                name = f's{scene}-warm{warmups}'
                state['current'] = name
                save()
                command = [sys.executable, str(Path(__file__).with_name('run_native_trace_merge_timing.py')),
                           '--binary', str(args.binary.resolve()), '--output-dir', str(out / name),
                           '--scenes', str(scene), '--masks', '16', '--repeats', '3',
                           '--warmups', str(warmups), '--ray-ndc', direction,
                           '--expected-device', 'NVIDIA GeForce RTX 5060']
                subprocess.run(command, check=True, timeout=2400)
                state['completed_blocks'].append(name)
                save()
        state['state'] = 'complete'
    except Exception as error:
        state['state'] = 'failed'
        state['error'] = repr(error)
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
