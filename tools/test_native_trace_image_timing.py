import struct
import unittest
from run_native_trace_image_timing import validate_image


class ImageTests(unittest.TestCase):
    def test_valid(self):
        data = struct.pack('<8f', 3, 1, 2, 2, -1, 0, 0, 1)
        self.assertEqual(validate_image(data, 2, 1)['hits'], 1)
    def test_bad(self):
        for data in [b'', struct.pack('<4f', 0, 0, 0, 0), struct.pack('<4f', float('nan'), 1, 1, 2)]:
            with self.assertRaises(RuntimeError):
                validate_image(data, 1, 1)


if __name__ == '__main__':
    unittest.main()
