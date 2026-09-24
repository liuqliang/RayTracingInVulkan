import csv
import tempfile
import unittest
from pathlib import Path

from run_native_trace_merge_timing import read_timing, validate_output


class TimingTests(unittest.TestCase):
    def test_reject_batch_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.csv"
            path.write_text("duration_ns,dispatch_count\n" + "160,16\n" * 256)
            with self.assertRaises(RuntimeError):
                read_timing(path)
            path.write_text("duration_ns,dispatch_count\n" + "160,1\n" * 256)
            self.assertEqual(read_timing(path)["median_ns"], 160)

    def test_timing_rejects_partial_and_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "times.csv"
            path.write_text("duration_ns\n1\n")
            with self.assertRaises(RuntimeError):
                read_timing(path)
            path.write_text("duration_ns\n" + "8\n" * 256)
            self.assertEqual(read_timing(path)["median_ns"], 8)
            path.write_text("duration_ns\n" + "0\n" * 256)
            with self.assertRaises(RuntimeError):
                read_timing(path)

    def test_output_checks_payload_and_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.csv"
            rows = [dict(launch_x=i, lane=i, cohort=1 if i < 8 else 2,
                         boundary_stage=2, begin_time=i+1024) for i in range(32)]
            def write():
                with path.open("w") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            write()
            self.assertEqual(len(validate_output(path, "clean_split", 8)), 32)
            with self.assertRaises(RuntimeError):
                validate_output(path, "clean_split", 16)
            rows[0]["begin_time"] = 0
            write()
            with self.assertRaises(RuntimeError):
                validate_output(path, "clean_common", 8)


if __name__ == "__main__":
    unittest.main()
