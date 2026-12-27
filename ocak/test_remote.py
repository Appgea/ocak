from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import remote


class Screenshot(unittest.TestCase):
    def test_a_failed_flush_keeps_the_previous_picture(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "battle.png"
            target.write_bytes(b"before")
            with patch.object(remote.os, "fsync", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    remote.save_png(target, b"after")
            self.assertEqual(target.read_bytes(), b"before")
            self.assertEqual(list(target.parent.iterdir()), [target])
            remote.save_png(target, b"after")
            self.assertEqual(target.read_bytes(), b"after")
