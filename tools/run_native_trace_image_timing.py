#!/usr/bin/env python3
"""Scale the call-site comparison to viewport rays and same-ray controls."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess

from run_native_trace_merge_timing import gpu_snapshot, read_timing

VARIANTS = {"instrumented_split": 32, "clean_split": 33, "clean_common": 34}


def validate_image(data, width, height):
    if len(data) != width * height * 16:
        raise RuntimeError("Wrong image size")
    hits = 0
    for t, primitive, instance, stage in struct.iter_unpack("<4f", data):
        if stage == 2 and math.isfinite(t) and .001 <= t <= 10000 and primitive >= 1 and instance >= 1:
            hits += 1
        elif not (stage == 1 and t == -1 and primitive == 0 and instance == 0):
            raise RuntimeError("Invalid hit/miss payload")
    return {"sha256": hashlib.sha256(data).hexdigest(), "hits": hits,
            "misses": width * height - hits}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path, default=Path("build/linux/bin/RayTracer"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--scenes", type=int, nargs="+", default=[5, 9, 10])
    p.add_argument("--modes", choices=["viewport", "center"], nargs="+", default=["viewport", "center"])
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if a.size <= 0 or a.repeats <= 0:
        p.error("positive size and repetitions required")
    binary, out = a.binary.resolve(), a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if list(out.iterdir()):
        p.error("use an empty output directory")
    env = os.environ.copy()
    for k in ["LD_PRELOAD", "VULKAN_SIM_WORKLOAD_MANIFEST", "RT_COHORT_NGFX_CAPTURE"]:
        env.pop(k, None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    result = {"schema": "native_trace_image_timing_v1", "launch": [a.size, a.size, 1],
              "group_a_lanes": 16, "warmups": 64, "samples_per_process": 256,
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "runs": [], "aggregate": []}
    references = {}
    for repeat in range(a.repeats):
        order = list(VARIANTS)
        order = order[repeat % 3:] + order[:repeat % 3]
        for scene in a.scenes:
            for mode in a.modes:
                for variant in order:
                    stem = f"s{scene}_{mode}_r{repeat}_{variant}"
                    image, timing, log = [out / (stem + ext) for ext in [".rgba32f", ".timing.csv", ".log"]]
                    before = gpu_snapshot()
                    env["RT_IMAGE_PROBE_OUTPUT"] = str(image)
                    env["RT_COHORT_TIMING_OUTPUT"] = str(timing)
                    with log.open("w") as stream:
                        subprocess.run([str(binary), "--scene", str(scene), "--width", str(a.size),
                            "--height", str(a.size), "--samples", "1", "--max-samples", "1",
                            "--bounces", "1" if mode == "viewport" else "0", "--shadowrays", "16",
                            "--shader-type", str(VARIANTS[variant])], cwd=binary.parent, env=env,
                            stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=240)
                    after = gpu_snapshot()
                    if "NVIDIA GeForce RTX 4090" not in log.read_text():
                        raise RuntimeError("Unexpected device")
                    data = image.read_bytes()
                    signature = validate_image(data, a.size, a.size)
                    key = (scene, mode)
                    if key in references and references[key] != signature:
                        raise RuntimeError("Image differs across variants or repetitions: " + stem)
                    references[key] = signature
                    # Preserve exact images losslessly, avoid retaining redundant uncompressed copies.
                    with gzip.open(str(image) + ".gz", "wb", compresslevel=1) as stream:
                        stream.write(data)
                    image.unlink()
                    row = {"scene": scene, "mode": mode, "repeat": repeat, "variant": variant,
                           "gpu_before": before, "gpu_after": after, "image": signature,
                           "image_file": image.name + ".gz", "timing_file": timing.name,
                           **read_timing(timing)}
                    result["runs"].append(row)
                    (out / "progress.json").write_text(json.dumps(result, indent=2) + "\n")
                    print(stem, row["median_ns"], "ns", signature["hits"], "hits", flush=True)
    for scene in a.scenes:
        for mode in a.modes:
            variants = {}
            for variant in VARIANTS:
                v = [r["median_ns"] for r in result["runs"]
                     if (r["scene"], r["mode"], r["variant"]) == (scene, mode, variant)]
                variants[variant] = {"median_ns": statistics.median(v), "min_ns": min(v), "max_ns": max(v)}
            result["aggregate"].append({"scene": scene, "mode": mode, "variants": variants})
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
