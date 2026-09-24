#!/usr/bin/env python3
"""External GPU timing: instrumented split, clean split, explicit common call.

This measures warmed, serialized 32-ray dispatches, not cold traversal latency.
Similar timings do not prove native call merging. Refuse competing compute jobs.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

VARIANTS = {"instrumented_split": 28, "clean_split": 30, "clean_common": 31}


def gpu_snapshot():
    jobs = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"
    ], text=True).strip()
    if jobs:
        raise RuntimeError("Competing GPU compute processes; refusing timing: " + jobs)
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,temperature.gpu,"
        "clocks.current.graphics,clocks.current.memory,power.draw", "--format=csv,noheader"
    ], text=True).strip()


def read_timing(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    values = [float(r["duration_ns"]) for r in rows]
    if any(int(r.get("dispatch_count", "1")) != 1 for r in rows):
        raise RuntimeError("Batched diagnostic timing is not single-dispatch timing: " + str(path))
    if len(values) != 256 or any(v <= 0 for v in values):
        raise RuntimeError("Invalid timestamp sample count/duration: " + str(path))
    ordered = sorted(values)
    return {"samples": len(values), "median_ns": statistics.median(values),
            "mean_ns": statistics.mean(values), "p10_ns": ordered[25],
            "p90_ns": ordered[230], "min_ns": min(values), "max_ns": max(values)}


def validate_output(path, variant, mask):
    with path.open() as stream:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    if len(rows) != 32 or sorted(r["lane"] for r in rows) != list(range(32)):
        raise RuntimeError("Invalid lane coverage")
    signature = []
    for r in rows:
        if r["cohort"] != (1 if r["lane"] < mask else 2):
            raise RuntimeError("Incorrect branch assignment")
        if r["boundary_stage"] not in (1, 2):
            raise RuntimeError("Missing hit/miss result")
        if variant != "instrumented_split":
            expected = r["launch_x"] + (1024 if r["boundary_stage"] == 2 else 2048)
            if r["begin_time"] != expected:
                raise RuntimeError("Payload result did not survive TraceRay")
        signature.append((r["launch_x"], r["lane"], r["cohort"], r["boundary_stage"]))
    return signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=Path("build/linux/bin/RayTracer"))
    parser.add_argument("--output-dir", type=Path, default=Path("build/linux/trace-merge-timing"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[5, 9, 10])
    parser.add_argument("--masks", type=int, nargs="+", default=[8, 16, 24])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--expected-device", default="NVIDIA GeForce RTX 4090")
    parser.add_argument("--warmups", type=int, default=64)
    parser.add_argument("--ray-ndc", default="0,0")
    args = parser.parse_args()
    if args.repeats < 1 or any(m < 1 or m > 31 for m in args.masks):
        parser.error("positive repeats and masks 1..31 required")
    if not 0 <= args.warmups <= 32768:
        parser.error("warmups must be 0..32768")
    try:
        coordinates = [float(v) for v in args.ray_ndc.split(',')]
        if len(coordinates) != 2 or any(not math.isfinite(v) or abs(v) > 1 for v in coordinates):
            raise ValueError()
    except ValueError:
        parser.error("ray-ndc must be finite x,y in [-1,1]")
    binary = args.binary.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("RT_COHORT_") or key in ("LD_PRELOAD", "VULKAN_SIM_WORKLOAD_MANIFEST"):
            env.pop(key, None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    env["RT_COHORT_WARMUPS"] = str(args.warmups)
    env["RT_COHORT_TIMING_BATCH"] = "1"
    env["RT_COHORT_RAY_NDC"] = args.ray_ndc
    result = {"schema": "native_trace_merge_timing_v1", "warmups": args.warmups,
              "expected_device": args.expected_device, "ray_ndc": coordinates,
              "timed_dispatches_per_run": 256, "launch": [32, 1, 1],
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "scope": "GPU dispatch plus common timestamp synchronization overhead; warm cache; not SM cycles",
              "runs": [], "aggregate": []}
    signatures = {}
    for repeat in range(args.repeats):
        order = list(VARIANTS)
        order = order[repeat % 3:] + order[:repeat % 3]
        for scene in args.scenes:
            for mask in args.masks:
                for variant in order:
                    stem = f"s{scene}_m{mask}_r{repeat}_{variant}"
                    timing, output, log = [out / (stem + ext) for ext in (".timing.csv", ".output.csv", ".log")]
                    before = gpu_snapshot()
                    env["RT_COHORT_TIMING_OUTPUT"] = str(timing)
                    env["RT_COHORT_PROBE_OUTPUT"] = str(output)
                    with log.open("w") as stream:
                        subprocess.run([str(binary), "--scene", str(scene), "--width", "32",
                            "--height", "4", "--samples", "1", "--max-samples", "1",
                            "--bounces", "1", "--shadowrays", str(mask),
                            "--shader-type", str(VARIANTS[variant])], cwd=binary.parent,
                            env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=180)
                    after = gpu_snapshot()
                    if args.expected_device not in log.read_text():
                        raise RuntimeError("Unexpected device")
                    signature = validate_output(output, variant, mask)
                    key = (scene, mask)
                    if key in signatures and signature != signatures[key]:
                        raise RuntimeError("Variant results differ")
                    signatures[key] = signature
                    row = {"scene": scene, "mask": mask, "repeat": repeat,
                           "variant": variant, "gpu_before": before, "gpu_after": after,
                           "timing_csv": timing.name, "output_csv": output.name,
                           **read_timing(timing)}
                    result["runs"].append(row)
                    (out / "progress.json").write_text(json.dumps(result, indent=2) + "\n")
                    print(stem, row["median_ns"], "ns", flush=True)
    for scene in args.scenes:
        for mask in args.masks:
            medians = {}
            for variant in VARIANTS:
                values = [r["median_ns"] for r in result["runs"]
                          if (r["scene"], r["mask"], r["variant"]) == (scene, mask, variant)]
                medians[variant] = {"median_ns": statistics.median(values),
                                    "run_min_ns": min(values), "run_max_ns": max(values)}
            result["aggregate"].append({"scene": scene, "mask": mask, "variants": medians})
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
