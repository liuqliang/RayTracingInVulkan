import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import run_native_trace_merge_timing as runner

from run_native_trace_merge_timing import read_timing, validate_output


class TimingTests(unittest.TestCase):
    def test_campaign_parameters_and_rotated_variants(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            binary = base / 'binary'
            binary.write_bytes(b'test')
            out = base / 'out'
            shaders = []
            def execute(command, **kwargs):
                env = kwargs['env']
                self.assertEqual(env['RT_COHORT_RAY_NDC'], '0.075,0')
                self.assertEqual(env['RT_COHORT_WARMUPS'], '8192')
                self.assertEqual(env['RT_COHORT_TIMING_BATCH'], '1')
                self.assertNotIn('RT_COHORT_NGFX_CAPTURE', env)
                shaders.append(int(command[-1]))
                kwargs['stdout'].write('NVIDIA GeForce RTX 5060')
            argv = ['probe', '--binary', str(binary), '--output-dir', str(out),
                    '--scenes', '10', '--masks', '16', '--expected-device',
                    'NVIDIA GeForce RTX 5060', '--ray-ndc', '0.075,0', '--warmups', '8192']
            with patch('sys.argv', argv), patch.object(runner.subprocess, 'run', side_effect=execute), \
                 patch.object(runner, 'gpu_snapshot', return_value='idle'), \
                 patch.object(runner, 'validate_output', return_value=[(0, 0, 1, 2)]), \
                 patch.object(runner, 'read_timing', return_value={'median_ns': 100}), \
                 patch.dict(os.environ, {'RT_COHORT_TIMING_BATCH': '16', 'RT_COHORT_NGFX_CAPTURE': '1'}):
                runner.main()
            self.assertEqual(shaders, [28,30,31,30,31,28,31,28,30])
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(summary['ray_ndc'], [.075,0])
            self.assertEqual(summary['warmups'], 8192)
            self.assertEqual(len(summary['runs']), 9)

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
