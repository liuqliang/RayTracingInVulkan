#!/usr/bin/env python3
"""Run and classify the native NVIDIA TraceRay sibling-cohort probe."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
from pathlib import Path


SHADER_TYPES = {
    "trace_first": 26,
    "work_first": 27,
}

MULTI_TRACE_SHADER_TYPES = {
    "group_a_first": 28,
    "group_b_first": 29,
}


def parse_masks(value: str) -> list[int]:
    masks = [int(item) for item in value.split(",") if item]
    if not masks or any(mask < 1 or mask > 31 for mask in masks):
        raise argparse.ArgumentTypeError("masks must be comma-separated values in [1, 31]")
    return masks


def read_rows(path: Path) -> list[dict[str, int]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [
            {key: int(value) for key, value in row.items()}
            for row in csv.DictReader(stream)
        ]
    if len(rows) != 32:
        raise RuntimeError(f"{path}: expected 32 records, found {len(rows)}")
    if sorted(row["lane"] for row in rows) != list(range(32)):
        raise RuntimeError(f"{path}: subgroup lane IDs are not exactly 0..31")
    return rows


def summarize_run(path: Path, expected_trace_lanes: int) -> dict[str, object]:
    rows = read_rows(path)
    trace = [row for row in rows if row["cohort"] == 1]
    work = [row for row in rows if row["cohort"] == 0]
    if len(trace) != expected_trace_lanes:
        raise RuntimeError(
            f"{path}: expected {expected_trace_lanes} trace lanes, found {len(trace)}"
        )
    if any(row["boundary_time"] == 0 or row["boundary_stage"] not in (1, 2) for row in trace):
        raise RuntimeError(f"{path}: a trace lane did not reach Miss or ClosestHit")
    if any(row["boundary_time"] != 0 or row["boundary_stage"] != 0 for row in work):
        raise RuntimeError(f"{path}: a work lane unexpectedly wrote an RT boundary")

    raygen_locations = sorted({(row["raygen_sm"], row["raygen_warp"]) for row in rows})
    if len(raygen_locations) != 1:
        raise RuntimeError(f"{path}: records do not belong to one physical raygen warp")

    submit_close = max(row["begin_time"] for row in trace)
    first_boundary = min(row["boundary_time"] for row in trace)
    first_return = min(row["end_time"] for row in trace)
    last_return = max(row["end_time"] for row in trace)
    if first_boundary <= submit_close:
        raise RuntimeError(f"{path}: non-positive submit-to-boundary interval")

    work_markers = [
        timestamp
        for row in work
        for timestamp in (
            row["begin_time"], row["mid0_time"], row["mid1_time"], row["end_time"]
        )
    ]
    traversal_overlap_markers = [
        timestamp for timestamp in work_markers
        if submit_close < timestamp < first_boundary
    ]
    trace_call_overlap_markers = [
        timestamp for timestamp in work_markers
        if submit_close < timestamp < first_return
    ]

    work_begin = min(row["begin_time"] for row in work)
    work_end = max(row["end_time"] for row in work)
    if work_end <= min(row["begin_time"] for row in trace):
        observed_order = "work_completed_before_trace_submit"
    elif work_begin >= last_return:
        observed_order = "work_started_after_trace_return"
    elif traversal_overlap_markers:
        observed_order = "work_progressed_during_pre_boundary_trace_interval"
    elif trace_call_overlap_markers:
        observed_order = "work_progressed_after_boundary_before_trace_return"
    else:
        observed_order = "intervals_overlap_without_sampled_marker"

    return {
        "csv": str(path),
        "trace_lane_count": len(trace),
        "work_lane_count": len(work),
        "raygen_sm": raygen_locations[0][0],
        "raygen_warp": raygen_locations[0][1],
        "boundary_locations": sorted({
            (row["boundary_sm"], row["boundary_warp"]) for row in trace
        }),
        "boundary_stages": sorted({row["boundary_stage"] for row in trace}),
        "trace_submit_close": submit_close,
        "trace_first_boundary": first_boundary,
        "trace_first_return": first_return,
        "trace_last_return": last_return,
        "strict_pre_boundary_interval": first_boundary - submit_close,
        "traversal_overlap_marker_count": len(traversal_overlap_markers),
        "trace_call_overlap_marker_count": len(trace_call_overlap_markers),
        "traversal_overlap_observed": bool(traversal_overlap_markers),
        "observed_order": observed_order,
        "trace_begin_to_boundary_mean": statistics.mean(
            row["boundary_time"] - row["begin_time"] for row in trace
        ),
        "trace_boundary_to_return_mean": statistics.mean(
            row["end_time"] - row["boundary_time"] for row in trace
        ),
        "work_duration_mean": statistics.mean(
            row["end_time"] - row["begin_time"] for row in work
        ),
        "work_checksums_nonzero": all(row["checksum16"] != 0 for row in work),
    }


def summarize_multi_trace_run(
    path: Path, expected_group_a_lanes: int
) -> dict[str, object]:
    rows = read_rows(path)
    groups = {
        1: [row for row in rows if row["cohort"] == 1],
        2: [row for row in rows if row["cohort"] == 2],
    }
    if len(groups[1]) != expected_group_a_lanes:
        raise RuntimeError(
            f"{path}: expected {expected_group_a_lanes} group-A lanes, "
            f"found {len(groups[1])}"
        )
    if len(groups[2]) != 32 - expected_group_a_lanes:
        raise RuntimeError(
            f"{path}: expected {32 - expected_group_a_lanes} group-B lanes, "
            f"found {len(groups[2])}"
        )
    if any(
        row["boundary_time"] == 0 or row["boundary_stage"] not in (1, 2)
        for group in groups.values()
        for row in group
    ):
        raise RuntimeError(f"{path}: a trace lane did not reach Miss or ClosestHit")

    raygen_locations = sorted({(row["raygen_sm"], row["raygen_warp"]) for row in rows})
    if len(raygen_locations) != 1:
        raise RuntimeError(f"{path}: records do not belong to one physical raygen warp")

    group_timing = {}
    for group_id, group in groups.items():
        entry_open = min(row["begin_time"] for row in group)
        entry_close = max(row["begin_time"] for row in group)
        first_boundary = min(row["boundary_time"] for row in group)
        first_return = min(row["end_time"] for row in group)
        last_return = max(row["end_time"] for row in group)
        subgroup_entry_open = min(row["mid0_time"] for row in group)
        subgroup_entry_close = max(row["mid0_time"] for row in group)
        subgroup_first_return = min(row["mid1_time"] for row in group)
        subgroup_last_return = max(row["mid1_time"] for row in group)
        if first_boundary <= entry_close:
            raise RuntimeError(
                f"{path}: group {group_id} has a non-positive entry-to-boundary interval"
            )
        if subgroup_entry_open == 0 or subgroup_first_return <= subgroup_entry_close:
            raise RuntimeError(
                f"{path}: group {group_id} has invalid subgroup-clock timestamps"
            )
        group_timing[group_id] = {
            "lane_count": len(group),
            "entry_open": entry_open,
            "entry_close": entry_close,
            "first_boundary": first_boundary,
            "first_return": first_return,
            "last_return": last_return,
            "subgroup_entry_open": subgroup_entry_open,
            "subgroup_entry_close": subgroup_entry_close,
            "subgroup_first_return": subgroup_first_return,
            "subgroup_last_return": subgroup_last_return,
            "entry_to_boundary_mean": statistics.mean(
                row["boundary_time"] - row["begin_time"] for row in group
            ),
            "boundary_to_return_mean": statistics.mean(
                row["end_time"] - row["boundary_time"] for row in group
            ),
            "boundary_stages": sorted({row["boundary_stage"] for row in group}),
            "boundary_locations": sorted({
                (row["boundary_sm"], row["boundary_warp"]) for row in group
            }),
        }

    if group_timing[1]["subgroup_entry_open"] == group_timing[2]["subgroup_entry_open"]:
        first_group = None
        second_group = None
        observed_order = "trace_entries_same_clock_quantum"
        pre_boundary_second_entry = False
    else:
        first_group = min(
            group_timing,
            key=lambda group: group_timing[group]["subgroup_entry_open"],
        )
        second_group = 1 if first_group == 2 else 2
        first = group_timing[first_group]
        second = group_timing[second_group]
        pre_boundary_second_entry = second["entry_close"] < first["first_boundary"]
        if second["subgroup_entry_open"] >= first["subgroup_last_return"]:
            observed_order = "second_trace_entered_after_first_group_return"
        elif pre_boundary_second_entry:
            observed_order = "second_trace_entered_before_first_boundary"
        elif second["entry_close"] < first["first_return"]:
            observed_order = "second_trace_entered_after_boundary_before_return"
        else:
            observed_order = "trace_intervals_overlap_without_strict_entry_marker"

    return {
        "csv": str(path),
        "group_a_lane_count": len(groups[1]),
        "group_b_lane_count": len(groups[2]),
        "raygen_sm": raygen_locations[0][0],
        "raygen_warp": raygen_locations[0][1],
        "first_group": first_group,
        "second_group": second_group,
        "observed_order": observed_order,
        "second_trace_pre_boundary_entry_observed": pre_boundary_second_entry,
        "second_trace_entered_before_first_return": (
            first_group is not None and
            group_timing[second_group]["subgroup_entry_open"] <
            group_timing[first_group]["subgroup_last_return"]
        ),
        "subgroup_inter_group_gap": (
            None if first_group is None else
            group_timing[second_group]["subgroup_entry_open"] -
            group_timing[first_group]["subgroup_last_return"]
        ),
        "group_timing": group_timing,
    }


def run_case(
    binary: Path,
    output_dir: Path,
    icd: Path,
    scene: int,
    order: str,
    trace_lanes: int,
    repetition: int,
    work_bounces: int,
    timeout: int,
    probe: str = "trace_work",
    expected_device: str = "NVIDIA GeForce RTX 4090",
) -> dict[str, object]:
    stem = f"scene{scene}_{order}_mask{trace_lanes:02d}_run{repetition:02d}"
    csv_path = output_dir / f"{stem}.csv"
    log_path = output_dir / f"{stem}.log"
    environment = os.environ.copy()
    environment["VK_ICD_FILENAMES"] = str(icd)
    environment["RT_COHORT_PROBE_OUTPUT"] = str(csv_path)
    environment.pop("VULKAN_SIM_WORKLOAD_MANIFEST", None)
    environment.pop("LD_PRELOAD", None)
    command = [
        str(binary),
        "--scene", str(scene),
        "--width", "32",
        "--height", "4",
        "--samples", "1",
        "--max-samples", "1",
        "--bounces", str(work_bounces),
        "--shadowrays", str(trace_lanes),
        "--shader-type", str(
            (SHADER_TYPES if probe == "trace_work" else MULTI_TRACE_SHADER_TYPES)[order]
        ),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=binary.parent,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(f"{stem}: RayTracer exited with {result.returncode}; see {log_path}")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if expected_device not in log_text or "Saved cohort probe:" not in log_text:
        raise RuntimeError(f"{stem}: native NVIDIA probe markers missing; see {log_path}")
    summary = (
        summarize_run(csv_path, trace_lanes)
        if probe == "trace_work"
        else summarize_multi_trace_run(csv_path, trace_lanes)
    )
    summary.update({
        "case": stem,
        "probe": probe,
        "order": order,
        "repetition": repetition,
        "trace_lanes" if probe == "trace_work" else "group_a_lanes": trace_lanes,
        "log": str(log_path),
    })
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=Path("build/linux/bin/RayTracer"))
    parser.add_argument("--output-dir", type=Path, default=Path("build/linux/cohort-probe"))
    parser.add_argument("--icd", type=Path,
                        default=Path("/usr/share/vulkan/icd.d/nvidia_icd.json"))
    parser.add_argument("--scene", type=int, default=5)
    parser.add_argument("--expected-device", default="NVIDIA GeForce RTX 4090")
    parser.add_argument("--probe", choices=("trace_work", "multi_trace"),
                        default="trace_work")
    parser.add_argument("--masks", type=parse_masks, default=parse_masks("1,4,8,16,24,31"))
    parser.add_argument("--orders", choices=tuple(SHADER_TYPES | MULTI_TRACE_SHADER_TYPES),
                        nargs="+")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--work-bounces", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    binary = args.binary.resolve()
    output_dir = args.output_dir.resolve()
    icd = args.icd.resolve()
    if not binary.is_file():
        parser.error(f"binary does not exist: {binary}")
    if not icd.is_file():
        parser.error(f"NVIDIA ICD manifest does not exist: {icd}")
    if args.repetitions < 1 or args.work_bounces < 1:
        parser.error("repetitions and work-bounces must be positive")
    shader_types = SHADER_TYPES if args.probe == "trace_work" else MULTI_TRACE_SHADER_TYPES
    orders = args.orders if args.orders is not None else list(shader_types)
    if any(order not in shader_types for order in orders):
        parser.error(f"orders for {args.probe} must be selected from {tuple(shader_types)}")
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for order in orders:
        for trace_lanes in args.masks:
            for repetition in range(args.repetitions):
                run = run_case(
                    binary, output_dir, icd, args.scene, order, trace_lanes,
                    repetition, args.work_bounces, args.timeout, args.probe, args.expected_device,
                )
                runs.append(run)
                suffix = (
                    f"strict_markers={run['traversal_overlap_marker_count']}"
                    if args.probe == "trace_work"
                    else f"first_group={run['first_group']}"
                )
                print(f"{run['case']}: {run['observed_order']} {suffix}")

    aggregates = []
    for order in orders:
        for trace_lanes in args.masks:
            selected = [
                run for run in runs
                if run["order"] == order and
                run["trace_lanes" if args.probe == "trace_work" else "group_a_lanes"] == trace_lanes
            ]
            if args.probe == "trace_work":
                aggregates.append({
                    "order": order,
                    "trace_lanes": trace_lanes,
                    "run_count": len(selected),
                    "traversal_overlap_runs": sum(
                        bool(run["traversal_overlap_observed"]) for run in selected
                    ),
                    "observed_orders": sorted({str(run["observed_order"]) for run in selected}),
                    "strict_pre_boundary_interval_mean": statistics.mean(
                        int(run["strict_pre_boundary_interval"]) for run in selected
                    ),
                    "trace_begin_to_boundary_mean": statistics.mean(
                        float(run["trace_begin_to_boundary_mean"]) for run in selected
                    ),
                    "trace_boundary_to_return_mean": statistics.mean(
                        float(run["trace_boundary_to_return_mean"]) for run in selected
                    ),
                    "work_duration_mean": statistics.mean(
                        float(run["work_duration_mean"]) for run in selected
                    ),
                })
            else:
                aggregates.append({
                    "order": order,
                    "group_a_lanes": trace_lanes,
                    "run_count": len(selected),
                    "pre_boundary_second_entry_runs": sum(
                        bool(run["second_trace_pre_boundary_entry_observed"])
                        for run in selected
                    ),
                    "same_clock_quantum_runs": sum(
                        run["observed_order"] == "trace_entries_same_clock_quantum"
                        for run in selected
                    ),
                    "observed_orders": sorted({str(run["observed_order"]) for run in selected}),
                    "first_groups": sorted({
                        int(run["first_group"]) for run in selected
                        if run["first_group"] is not None
                    }),
                })

    report = {
        "schema": (
            "native_rt_cohort_probe_v1"
            if args.probe == "trace_work"
            else "native_rt_multi_trace_cohort_probe_v1"
        ),
        "hypothesis": (
            "A sibling work cohort can make progress after all trace lanes submit and "
            "before any trace lane reaches Miss or ClosestHit."
            if args.probe == "trace_work"
            else "A second divergent TraceRay cohort can enter its TraceRay call before "
            "the first cohort reaches Miss or ClosestHit."
        ),
        "device": args.expected_device,
        "scene": args.scene,
        "work_bounces": args.work_bounces if args.probe == "trace_work" else None,
        "clock_scope": "Device",
        "strict_success_rule": (
            "trace_submit_close < work_marker < trace_first_boundary"
            if args.probe == "trace_work"
            else "first_group_entry_close < second_group_entry_close < first_group_first_boundary"
        ),
        "runs": runs,
        "aggregates": aggregates,
    }
    report_path = output_dir / "summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"summary: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
