#!/usr/bin/env python3
"""Validate the bounded 32x1 Scene34/type35 simulator probe."""
import argparse
import json
from pathlib import Path
import re


def validate_ppm(text):
    words = re.sub(r'#[^\n]*', '', text).split()
    if words[:4] != ['P3', '32', '1', '255']:
        raise ValueError('Expected P3 32x1 max255')
    values = list(map(int, words[4:]))
    expected = [255, 0, 0] * 16 + [0, 255, 0] * 16
    if values != expected:
        raise ValueError('Incorrect AH target/count/instance or final shader result')
    return {'pixels': 32, 'a_pixels': 16, 'b_pixels': 16}


def fields(line):
    return dict(re.findall(r'(\w+)=([^\s]+)', line))


def analyze(log):
    if 'SBT_METADATA_FAULT' in log or 'WARP_PHASED_FAULT' in log:
        raise ValueError('Runtime metadata/phase fault')
    ids = re.search(r'Dual AnyHit stage A=(\d+) B=(\d+)', log)
    if not ids or ids[1] == ids[2]:
        raise ValueError('Two distinct AH stages required')
    launches, returns = [], []
    for line in log.splitlines():
        if 'RTCORE_SHADER_CONTINUATION_CALL_FRAME_LAUNCH ' in line:
            row = fields(line)
            if row.get('validated_entry_stage') == 'any_hit':
                launches.append(row)
        if 'RTCORE_SHADER_CONTINUATION_CALL_FRAME_RETURN ' in line:
            row = fields(line)
            if row.get('cohort_reason') == '3':
                returns.append(row)
    if len(launches) != 2 or len(returns) != 2:
        raise ValueError('Expected exactly two AH launches and returns')
    if len({(r['owner_hw_sid'], r['warp_uid'], r['dynamic_warp_id']) for r in launches}) != 1:
        raise ValueError('AH cohorts are not the same RT boundary/warp')
    cohorts = []
    for index, (sid, mask) in enumerate([(ids[1], 0xffff), (ids[2], 0xffff0000)]):
        matching = [r for r in launches if r['cohort_shader_id'] == sid]
        if len(matching) != 1:
            raise ValueError('Incorrect AH stage dispatch')
        r = matching[0]
        if int(r['cohort_lane_mask'], 0) != mask or int(r['cohort_count']) != 2:
            raise ValueError('Incorrect cohort coverage')
        rr = [v for v in returns if all(v[k] == r[k] for k in
              ('owner_hw_sid', 'warp_uid', 'dynamic_warp_id', 'cohort_index', 'cohort_shader_id', 'cohort_lane_mask'))]
        if len(rr) != 1:
            raise ValueError('Missing or duplicate matching return')
        ret = rr[0]
        begin, end = int(r['launch_cycle']), int(ret['return_cycle'])
        if end < begin:
            raise ValueError('Return before launch')
        cohorts.append({'shader_id': int(sid), 'mask': hex(mask),
                        'phase': r['dispatch_phase'], 'launch_cycle': begin,
                        'return_cycle': end, 'shader_frame_cycles': end-begin,
                        'body_issue_count': int(ret['body_issue_count'])})
    a, b = cohorts
    if b['launch_cycle'] < a['return_cycle']:
        raise ValueError('Unexpected overlap in serial baseline')
    cycles = re.search(r'^gpu_sim_cycle\s*=\s*(\d+)', log, re.M)
    if not cycles:
        raise ValueError('Missing completed simulation cycles')
    return {'status': 'passed', 'gpu_sim_cycle': int(cycles[1]), 'cohorts': cohorts,
            'a_return_to_b_launch': b['launch_cycle']-a['return_cycle'],
            'a_return_to_all_ah_return': b['return_cycle']-a['return_cycle'],
            'interpretation': 'Local serial hold, not additive end-to-end speedup or pure AH ALU latency'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--log', type=Path, required=True)
    p.add_argument('--ppm', type=Path, required=True)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    result = analyze(a.log.read_text())
    result['image'] = validate_ppm(a.ppm.read_text())
    encoded = json.dumps(result, indent=2) + '\n'
    if a.output:
        a.output.write_text(encoded)
    print(encoded, end='')


if __name__ == '__main__':
    main()
