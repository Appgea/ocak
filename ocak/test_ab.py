"""Run from the checkout with python -m unittest discover -s ocak."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import ab


class BenchContract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a = self.root / 'a'
        self.b = self.root / 'b'
        self.a.mkdir()
        self.b.mkdir()

    def test_one_changed_pixel(self):
        image = Image.new('RGB', (10, 10))
        image.save(self.a / 'view.png')
        image.putpixel((0, 0), (255, 255, 255))
        image.save(self.b / 'view.png')
        self.assertEqual(ab.diff(self.a, self.b)['view.png'], {
            'rmse': 0.1, 'changed_px': 0.01, 'changed_pixels': 1,
            'pixels': 100, 'same': False,
        })

    def test_extra_view_invalidates_pair(self):
        Image.new('RGB', (1, 1)).save(self.b / 'extra.png')
        with self.assertRaisesRegex(SystemExit, 'view names differ'):
            ab.diff(self.a, self.b)

    def test_solid_color_invalidates_timing(self):
        def draw(*args, **kwargs):
            self.a.mkdir()
            Image.new('RGB', (24, 24), 'red').save(self.a / 'view.png')
            return subprocess.CompletedProcess(args, 0, 'frame time average: 2 ms', '')

        with patch.object(subprocess, 'run', side_effect=draw):
            with self.assertRaisesRegex(SystemExit, 'blank'):
                ab.run('engine', self.root, self.a, {}, [])

    def test_failure_after_printing_time_invalidates_run(self):
        crash = subprocess.CompletedProcess([], 1, 'frame time average: 2 ms', 'failed')
        with patch.object(subprocess, 'run', return_value=crash):
            with self.assertRaisesRegex(SystemExit, 'exited 1'):
                ab.run('engine', self.root, self.a, {}, [])
