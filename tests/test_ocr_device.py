import subprocess
import unittest
from unittest.mock import patch

from tralens.ocr.device import reader_device


class ReaderDeviceTests(unittest.TestCase):
    @patch('tralens.ocr.device.subprocess.run')
    def test_cpu_and_invalid_devices_do_not_start_cuda(self, run):
        self.assertEqual(reader_device('cpu'), 'cpu')
        with self.assertRaises(ValueError):
            reader_device('gpu:-1')
        run.assert_not_called()

    @patch('tralens.ocr.device.subprocess.run')
    def test_successful_probe_uses_the_requested_index(self, run):
        run.return_value.returncode = 0
        self.assertEqual(reader_device('auto'), 'gpu:0')
        self.assertEqual(run.call_args.args[0][-1], 'gpu:0')
        self.assertEqual(reader_device('gpu:2'), 'gpu:2')
        self.assertEqual(run.call_args.args[0][-1], 'gpu:2')

    @patch('tralens.ocr.device.subprocess.run')
    def test_missing_gpu_and_driver_crash_allow_only_auto_to_fall_back(self, run):
        for code in (1, -11):
            run.return_value = subprocess.CompletedProcess([], code, '', 'unavailable')
            self.assertEqual(reader_device('auto'), 'cpu')
            with self.assertRaisesRegex(ValueError, 'gpu:1.*unavailable'):
                reader_device('gpu:1')

    @patch('tralens.ocr.device.subprocess.run', side_effect=subprocess.TimeoutExpired('probe', 60))
    def test_timed_out_probe_uses_cpu_in_auto(self, run):
        self.assertEqual(reader_device('auto'), 'cpu')
