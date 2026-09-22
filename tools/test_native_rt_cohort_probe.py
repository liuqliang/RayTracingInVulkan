#!/usr/bin/env python3
"""Unit tests for native RTX TraceRay cohort-probe classification."""

from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("run_native_rt_cohort_probe.py")
SPEC = importlib.util.spec_from_file_location("native_rt_cohort_probe", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)

FIELDS = (
    "launch_x", "lane", "cohort", "begin_time", "end_time", "mid0_time",
    "mid1_time", "boundary_time", "boundary_stage", "raygen_sm",
    "raygen_warp", "boundary_sm", "boundary_warp", "checksum16",
)


class CohortProbeClassificationTest(unittest.TestCase):
    def write_case(
        self,
        directory: Path,
        *,
        work_times: tuple[int, int, int, int],
        second_raygen_warp: bool = False,
    ) -> Path:
        path = directory / "case.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for lane in range(32):
                trace = lane < 8
                begin, mid0, mid1, end = (
                    (100, 0, 0, 500) if trace else work_times
                )
                writer.writerow({
                    "launch_x": lane,
                    "lane": lane,
                    "cohort": int(trace),
                    "begin_time": begin,
                    "end_time": end,
                    "mid0_time": mid0,
                    "mid1_time": mid1,
                    "boundary_time": 400 if trace else 0,
                    "boundary_stage": 1 if trace else 0,
                    "raygen_sm": 0,
                    "raygen_warp": int(second_raygen_warp and lane == 31),
                    "boundary_sm": 0 if trace else 0,
                    "boundary_warp": 0 if trace else 0,
                    "checksum16": 0 if trace else 1,
                })
        return path

    def summarize(self, work_times: tuple[int, int, int, int]) -> dict[str, object]:
        with tempfile.TemporaryDirectory() as directory:
            return PROBE.summarize_run(
                self.write_case(Path(directory), work_times=work_times), 8
            )

    def test_detects_progress_during_trace_traversal(self) -> None:
        summary = self.summarize((200, 250, 300, 350))
        self.assertTrue(summary["traversal_overlap_observed"])
        self.assertEqual(
            summary["observed_order"],
            "work_progressed_during_pre_boundary_trace_interval",
        )

    def test_classifies_work_completed_before_trace(self) -> None:
        summary = self.summarize((10, 20, 30, 40))
        self.assertFalse(summary["traversal_overlap_observed"])
        self.assertEqual(
            summary["observed_order"], "work_completed_before_trace_submit"
        )

    def test_classifies_work_started_after_trace_return(self) -> None:
        summary = self.summarize((600, 650, 700, 750))
        self.assertFalse(summary["traversal_overlap_observed"])
        self.assertEqual(
            summary["observed_order"], "work_started_after_trace_return"
        )

    def test_rejects_records_from_multiple_physical_warps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_case(
                Path(directory),
                work_times=(600, 650, 700, 750),
                second_raygen_warp=True,
            )
            with self.assertRaisesRegex(RuntimeError, "one physical raygen warp"):
                PROBE.summarize_run(path, 8)


class MultiTraceCohortClassificationTest(unittest.TestCase):
    def write_case(
        self,
        directory: Path,
        *,
        group_a: tuple[int, int, int],
        group_b: tuple[int, int, int],
    ) -> Path:
        path = directory / "multi_trace.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for lane in range(32):
                cohort = 1 if lane < 8 else 2
                begin, boundary, end = group_a if cohort == 1 else group_b
                writer.writerow({
                    "launch_x": lane,
                    "lane": lane,
                    "cohort": cohort,
                    "begin_time": begin,
                    "end_time": end,
                    "mid0_time": begin,
                    "mid1_time": end,
                    "boundary_time": boundary,
                    "boundary_stage": 1,
                    "raygen_sm": 0,
                    "raygen_warp": 0,
                    "boundary_sm": cohort,
                    "boundary_warp": 0,
                    "checksum16": 0,
                })
        return path

    def summarize(
        self,
        group_a: tuple[int, int, int],
        group_b: tuple[int, int, int],
    ) -> dict[str, object]:
        with tempfile.TemporaryDirectory() as directory:
            return PROBE.summarize_multi_trace_run(
                self.write_case(
                    Path(directory), group_a=group_a, group_b=group_b
                ),
                8,
            )

    def test_detects_second_trace_before_first_boundary(self) -> None:
        summary = self.summarize((100, 400, 500), (200, 450, 550))
        self.assertTrue(summary["second_trace_pre_boundary_entry_observed"])
        self.assertEqual(summary["first_group"], 1)
        self.assertEqual(
            summary["observed_order"],
            "second_trace_entered_before_first_boundary",
        )

    def test_classifies_serial_trace_groups(self) -> None:
        summary = self.summarize((100, 400, 500), (600, 800, 900))
        self.assertFalse(summary["second_trace_pre_boundary_entry_observed"])
        self.assertEqual(
            summary["observed_order"],
            "second_trace_entered_after_first_group_return",
        )

    def test_subgroup_clock_orders_entry_at_first_device_clock_return(self) -> None:
        summary = self.summarize((100, 400, 500), (500, 800, 900))
        self.assertFalse(summary["second_trace_pre_boundary_entry_observed"])
        self.assertEqual(
            summary["observed_order"],
            "second_trace_entered_after_first_group_return",
        )

    def test_detects_group_b_as_first(self) -> None:
        summary = self.summarize((600, 800, 900), (100, 400, 500))
        self.assertEqual(summary["first_group"], 2)
        self.assertEqual(summary["second_group"], 1)

    def test_classifies_same_clock_quantum(self) -> None:
        summary = self.summarize((100, 400, 500), (100, 450, 550))
        self.assertIsNone(summary["first_group"])
        self.assertEqual(
            summary["observed_order"], "trace_entries_same_clock_quantum"
        )


if __name__ == "__main__":
    unittest.main()
