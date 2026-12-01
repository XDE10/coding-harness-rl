from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from oca.grade import (
    _OutputLimitExceeded,
    _posix_process_group_has_live_members,
    _run_supervised,
)


class TestGradeSupervision(unittest.TestCase):
    def run_python(self, source: str, *, timeout: float = 5):
        return _run_supervised(
            [sys.executable, "-B", "-c", source],
            timeout=timeout,
            cwd=None,
            env=os.environ.copy(),
        )

    def test_preserves_bounded_stdout_and_stderr(self):
        proc = self.run_python(
            "import sys; sys.stdout.buffer.write(b'valid result\\n'); sys.stderr.buffer.write(b'diagnostic\\n')"
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, b"valid result\n")
        self.assertEqual(proc.stderr, b"diagnostic\n")

    def test_rejects_output_above_limit(self):
        with patch("oca.grade.MAX_GRADER_OUTPUT_BYTES", 128):
            with self.assertRaises(_OutputLimitExceeded):
                self.run_python("import os; os.write(1, b'x' * 1024)")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux process-group assertion")
    def test_kills_descendant_after_parent_success(self):
        with tempfile.TemporaryDirectory(prefix="oca-supervisor-test-") as tmp:
            group_file = Path(tmp) / "group.pid"
            source = (
                "import os, pathlib, subprocess, sys; "
                "child = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(30)']); "
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpgrp()), encoding='ascii')"
            )
            proc = _run_supervised(
                [sys.executable, "-B", "-c", source, str(group_file)],
                timeout=5,
                cwd=None,
                env=os.environ.copy(),
            )
            self.assertEqual(proc.returncode, 0)
            self.assertFalse(_posix_process_group_has_live_members(int(group_file.read_text(encoding="ascii"))))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux process-group assertion")
    def test_kills_descendant_on_timeout(self):
        with tempfile.TemporaryDirectory(prefix="oca-supervisor-test-") as tmp:
            group_file = Path(tmp) / "group.pid"
            source = (
                "import os, pathlib, subprocess, sys, time; "
                "child = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(30)']); "
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpgrp()), encoding='ascii'); "
                "time.sleep(30)"
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                _run_supervised(
                    [sys.executable, "-B", "-c", source, str(group_file)],
                    timeout=1,
                    cwd=None,
                    env=os.environ.copy(),
                )
            self.assertFalse(_posix_process_group_has_live_members(int(group_file.read_text(encoding="ascii"))))


if __name__ == "__main__":
    unittest.main()
