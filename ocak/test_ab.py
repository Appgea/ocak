"""Run from the checkout with python -m unittest discover -s ocak."""

import io
import json
import subprocess
import sys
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

    def compare_views(self, *args):
        def draw(cmd, **kwargs):
            shots = Path(cmd[cmd.index('--shoot') + 1])
            shots.mkdir()
            image = Image.new('RGB', (10, 10))
            image.paste('white', (0, 0, 5, 10))
            lines = ['frame time average: 2 ms', 'gpu pass sky: 0.4 ms']
            if shots.name == 'shots-B-0':
                image.putpixel((9, 9), (255, 255, 255))
            else:
                lines.append('gpu pass fog: 0.6 ms')
            image.save(shots / 'ridge.png')
            return subprocess.CompletedProcess(cmd, 0, '\n'.join(lines), '')

        argv = ['ab.py', str(self.root), '--b', 'stock', '--require-view', 'ridge.png', *args]
        with patch.object(sys, 'argv', argv), patch.object(sys, 'stdout', io.StringIO()) as out, \
                patch.object(ab, 'CACHE', self.root), patch.object(ab, 'build', return_value={'exe': 'bench'}), \
                patch.object(subprocess, 'run', side_effect=draw):
            ab.main()
            return json.loads(out.getvalue())

    def test_required_view_missing_on_both_sides(self):
        with self.assertRaisesRegex(SystemExit, 'A run 1 missing required views.*lake.png'):
            self.compare_views('--require-view', 'lake.png')

    def test_clean_last_pair_cannot_hide_earlier_change_or_missing_pass(self):
        report = self.compare_views()
        self.assertTrue(report['images']['ridge.png']['same'])
        self.assertEqual(report['changed_views'], {'ridge.png': [1]})
        self.assertEqual(report['A']['gpu_passes_median'], {'sky': 0.4, 'fog': 0.6})
        self.assertEqual(report['B']['gpu_passes_missing'], {'fog': [1]})
        self.assertEqual(report['B']['gpu_passes_median'], {'sky': 0.4})
