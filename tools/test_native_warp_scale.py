import tempfile
from datetime import datetime
from pathlib import Path
import unittest

from run_native_warp_scale import DENSE_WARPS, dimensions, telemetry


class WarpScaleTests(unittest.TestCase):
    def test_dimensions(self):
        for power in range(16):
            warps = 1 << power
            width, height = dimensions(warps)
            self.assertEqual(width * height, warps * 32)
            self.assertLessEqual(width, 1024)
        self.assertEqual(dimensions(32768), (1024, 1024))

    def test_invalid_dimensions(self):
        for value in [-1, 0, 32769, 65536]:
            with self.assertRaises(ValueError):
                dimensions(value)

    def test_dense_exact_counts(self):
        for warps in range(1, 1025):
            width, height = dimensions(warps)
            self.assertEqual(width * height, warps * 32)
            self.assertEqual(width % 32, 0)
            self.assertLessEqual(width, 1024)
        self.assertEqual(len(DENSE_WARPS), 22)
        for warps in DENSE_WARPS:
            if warps >= 32:
                self.assertEqual(dimensions(warps)[0], 1024)

    def test_telemetry_window(self):
        stamp = '2026/09/23 19:00:00.000'
        start = int(datetime.strptime(stamp, '%Y/%m/%d %H:%M:%S.%f').timestamp() * 1e6)
        log = f'COHORT_GPU_WINDOW_BEGIN_US {start}\nCOHORT_GPU_WINDOW_END_US {start + 20000}'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gpu.csv'
            path.write_text(
                '2026/09/23 18:59:59.999, 210, 405, 0, 20\n'
                f'{stamp}, 2400, 10501, 50, 100\n'
                '2026/09/23 19:00:00.020, 2700, 10501, 50, 100\n'
                '2026/09/23 19:00:00.021, 2800, 10501, 50, 100\n')
            result = telemetry(path, log)
            self.assertEqual(result['samples'], 2)
            self.assertEqual(result['graphics_mhz_median'], 2550)
            path.write_text('unavailable\n')
            with self.assertRaises(RuntimeError):
                telemetry(path, log)


if __name__ == '__main__':
    unittest.main()
