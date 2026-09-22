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


if __name__ == "__main__":
    unittest.main()
