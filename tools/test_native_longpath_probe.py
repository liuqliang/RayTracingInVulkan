"""GPU-free coverage of the full campaign and failure/resume handling."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_native_longpath_probe as campaign


class CampaignTest(unittest.TestCase):
    def test_full_matrix_and_resume_preserve_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            binary = base / 'binary'
            binary.write_bytes(b'test binary')
            out = base / 'results'
            argv = ['probe', '--binary', str(binary), '--output-dir', str(out)]
            calls = []
            fail = True

            def run(binary, directory, icd, scene, order, mask, repeat, bounces, timeout, probe, device):
                nonlocal fail
                mapping = campaign.SHADER_TYPES if probe == 'trace_work' else campaign.MULTI_TRACE_SHADER_TYPES
                self.assertIn(order, mapping)
                if order == 'work_first' and fail:
                    fail = False
                    raise RuntimeError('injected failure')
                calls.append((scene, order, probe))
                csv = directory / 'raw.csv'
                log = directory / 'run.log'
                csv.write_text('evidence')
                log.write_text('log')
                return dict(csv=str(csv), log=str(log), probe=probe, order=order,
                            repetition=repeat, observed_order='serial',
                            trace_begin_to_boundary_mean=100, boundary_locations=[(0, 3)])

            with patch.object(campaign, 'run_case', side_effect=run), \
                 patch.object(campaign, 'gpu_snapshot', return_value='idle'), \
                 patch.object(campaign, 'summarize_run', return_value={'boundary_locations': [(0, 3)]}), \
                 patch.object(campaign, 'summarize_multi_trace_run', return_value={'boundary_locations': [(0, 3)]}):
                with patch('sys.argv', argv), self.assertRaisesRegex(RuntimeError, 'injected'):
                    campaign.main()
                prior = json.loads((out / 'status.json').read_text())
                self.assertEqual(len(prior['runs']), 11)
                files = {r['csv']: Path(r['csv']).read_bytes() for r in prior['runs']}
                with patch('sys.argv', argv + ['--resume']):
                    campaign.main()
                result = json.loads((out / 'status.json').read_text())
                self.assertEqual(result['state'], 'complete')
                self.assertEqual(len(result['runs']), 68)
                self.assertEqual(len(calls), 68)
                self.assertEqual(result['runs'][:11], prior['runs'])
                self.assertEqual(json.loads((out / 'status-before-resume-0.json').read_text()), prior)
                for path, data in files.items():
                    self.assertEqual(Path(path).read_bytes(), data)
                self.assertTrue(list(out.glob('*-retry-*')))

    def test_invalid_order_contract_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'output'
            with patch('sys.argv', ['probe', '--binary', '/unused', '--output-dir', str(out)]), \
                 patch.object(campaign, 'SHADER_TYPES', {'inverted': 27}), \
                 self.assertRaisesRegex(RuntimeError, 'contract changed'):
                campaign.main()
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
