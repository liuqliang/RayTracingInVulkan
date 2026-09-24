#!/usr/bin/env python3
"""Same-ray workload-size sweep; no claim of per-SM occupancy control."""
import argparse
import csv
from datetime import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess

from run_native_trace_image_timing import validate_image
from run_native_trace_merge_timing import gpu_snapshot, read_timing

DENSE_WARPS = [1,2,4,8,16,24,32,64,96,128,160,192,224,256,320,384,448,512,640,768,896,1024]


def dimensions(warps):
    if warps < 1 or warps > 32768:
        raise ValueError("warps must be in 1..32768")
    # Exact invocation count, no padded/inactive rays. Preserve the old
    # power-of-two shapes and use width 1024 for multiples of 32 warps.
    width = warps * 32 if warps <= 32 else math.gcd(warps, 32) * 32
    return width, warps * 32 // width


def telemetry(path, log):
    start = int(re.search(r'COHORT_GPU_WINDOW_BEGIN_US (\d+)', log)[1])
    end = int(re.search(r'COHORT_GPU_WINDOW_END_US (\d+)', log)[1])
    samples = []
    for r in csv.reader(path.read_text().splitlines()):
        if len(r) != 5:
            continue
        try:
            when = datetime.strptime(r[0].strip(), '%Y/%m/%d %H:%M:%S.%f').timestamp() * 1e6
            if start <= when <= end:
                samples.append([float(v.strip()) for v in r[1:]])
        except ValueError:
            continue
    if not samples:
        raise RuntimeError("No frequency samples in GPU work window")
    clocks = [v[0] for v in samples]
    return {"window_start_us": start, "window_end_us": end, "samples": len(samples),
            "graphics_mhz_min": min(clocks), "graphics_mhz_median": statistics.median(clocks),
            "graphics_mhz_max": max(clocks),
            "scope": "host envelope includes warmups, measured dispatches and final copy; not sample-exact clocks"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--binary', type=Path, default=Path('build/linux/bin/RayTracer'))
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--scene', type=int, default=9)
    sizes = p.add_mutually_exclusive_group()
    sizes.add_argument('--warps', type=int, nargs='+')
    sizes.add_argument('--dense', action='store_true', help='22 scale points from 1 to 1024 logical warps')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--warmups', type=int, default=8192)
    p.add_argument('--expected-device', default='NVIDIA GeForce RTX 4090')
    p.add_argument('--icd', type=Path, default=Path('/usr/share/vulkan/icd.d/nvidia_icd.json'))
    p.add_argument('--timeout', type=int, default=240)
    a = p.parse_args()
    a.warps = DENSE_WARPS if a.dense else (a.warps or [1,4,16,64,256,1024,32768])
    if not 0 <= a.warmups <= 32768 or a.repeats < 1:
        p.error('invalid warmups/repeats')
    for w in a.warps:
        dimensions(w)
    out, binary = a.output_dir.resolve(), a.binary.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if list(out.iterdir()):
        p.error('use an empty output directory')
    devices = subprocess.check_output(['nvidia-smi', '--query-gpu=name',
                                      '--format=csv,noheader'], text=True).strip().splitlines()
    if devices != [a.expected_device] or not a.icd.is_file() or a.timeout <= 0:
        p.error('require one matching GPU, an existing ICD and positive timeout')
    gpu_snapshot()
    env = os.environ.copy()
    for k in ['LD_PRELOAD','VULKAN_SIM_WORKLOAD_MANIFEST','RT_COHORT_NGFX_CAPTURE','RT_COHORT_TIMING_BATCH']:
        env.pop(k, None)
    env['VK_ICD_FILENAMES'] = str(a.icd.resolve())
    env['VK_DRIVER_FILES'] = str(a.icd.resolve())
    env['RT_COHORT_WARMUPS'] = str(a.warmups)
    result = {"schema": "native_warp_scale_v1", "scene": a.scene, "warmups": a.warmups,
              "expected_device": a.expected_device, "icd": str(a.icd.resolve()), "timeout": a.timeout,
              "ray_distribution": "same camera-center ray", "group_a_lanes": 16,
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "runs": [], "aggregate": []}
    references = {}
    for repeat in range(a.repeats):
        order = [('clean_split',33),('clean_common',34)]
        scales = list(a.warps)
        if repeat % 2:
            order.reverse()
            scales.reverse()
        for warps in scales:
            width, height = dimensions(warps)
            for variant, shader in order:
                stem = f'w{warps}_r{repeat}_{variant}'
                logpath, times, image, monitor = [out/(stem+s) for s in ['.log','.timing.csv','.rgba32f','.gpu.csv']]
                before = gpu_snapshot()
                env['RT_COHORT_TIMING_OUTPUT'] = str(times)
                env['RT_IMAGE_PROBE_OUTPUT'] = str(image)
                with monitor.open('w') as stream:
                    tracker = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,clocks.current.graphics,'
                        'clocks.current.memory,utilization.gpu,power.draw', '--format=csv,noheader,nounits',
                        '-lms', '20'], stdout=stream, stderr=subprocess.STDOUT)
                    try:
                        with logpath.open('w') as log:
                            subprocess.run([str(binary),'--scene',str(a.scene),'--width',str(width),
                                '--height',str(height),'--samples','1','--max-samples','1','--bounces','0',
                                '--shadowrays','16','--shader-type',str(shader)], cwd=binary.parent, env=env,
                                stdout=log, stderr=subprocess.STDOUT, check=True, timeout=a.timeout)
                    finally:
                        tracker.terminate()
                        tracker.wait(timeout=10)
                after = gpu_snapshot()
                log = logpath.read_text()
                if a.expected_device not in log or f'warmups={a.warmups}' not in log:
                    raise RuntimeError('Unexpected device/warmup configuration')
                data = image.read_bytes()
                signature = validate_image(data, width, height)
                if warps in references and signature != references[warps]:
                    raise RuntimeError('Result image mismatch')
                references[warps] = signature
                with gzip.open(str(image)+'.gz','wb',compresslevel=1) as stream:
                    stream.write(data)
                image.unlink()
                values = [float(r['duration_ns']) for r in csv.DictReader(times.read_text().splitlines())]
                quarters = [statistics.median(values[i:i+64]) for i in range(0,256,64)]
                row = {"warps":warps,"width":width,"height":height,"variant":variant,"repeat":repeat,
                       "gpu_before":before,"gpu_after":after,"image":signature,
                       "frequency":telemetry(monitor,log),"quarter_medians_ns":quarters,
                       "first_to_last_pct":100*(quarters[-1]/quarters[0]-1), **read_timing(times)}
                result['runs'].append(row)
                (out/'progress.json').write_text(json.dumps(result,indent=2)+'\n')
                print(stem,row['median_ns'],'ns',row['frequency']['graphics_mhz_median'],'MHz',flush=True)
    for warps in a.warps:
        variants = {}
        for variant in ['clean_split','clean_common']:
            values = [r['median_ns'] for r in result['runs'] if r['warps']==warps and r['variant']==variant]
            variants[variant] = {"median_ns":statistics.median(values),"min_ns":min(values),"max_ns":max(values)}
        result['aggregate'].append({"warps":warps,"variants":variants,
            "common_time_reduction_pct":100*(1-variants['clean_common']['median_ns']/variants['clean_split']['median_ns'])})
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
