import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TrainCLITest(unittest.TestCase):
    def test_help_runs_without_training_setup(self):
        train_script = Path(__file__).resolve().parents[1] / "train.py"
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-S", str(train_script), "--help"],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--data_root", result.stdout)
            self.assertIn("--pretrained_root", result.stdout)
            self.assertEqual(list(Path(directory).iterdir()), [])
