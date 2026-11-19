"""An interrupted export cannot masquerade as a complete result file."""

import errno
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sport_vision.common.local_artifacts import atomic_text_output


class AtomicExportTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.directory / "results.csv"

    def test_complete_export_appears_only_after_flush_and_sync(self):
        actual_fsync = os.fsync
        synced = []

        def fsync(descriptor):
            self.assertFalse(self.output.exists())
            synced.append(descriptor)
            actual_fsync(descriptor)

        with patch("sport_vision.common.local_artifacts.os.fsync", side_effect=fsync):
            with atomic_text_output(self.output, encoding="utf-8") as stream:
                stream.write("Complete results\n")
                self.assertFalse(self.output.exists())
        self.assertEqual(len(synced), 1)
        self.assertEqual(self.output.read_text(), "Complete results\n")
        if os.name != "nt":  # Windows stat modes do not describe access-control lists.
            self.assertEqual(self.output.stat().st_mode & 0o777, 0o600)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_existing_destination_is_rejected_before_creating_a_temporary(self):
        self.output.write_text("Official original")
        with patch("sport_vision.common.local_artifacts.mkstemp") as create:
            with self.assertRaises(FileExistsError):
                with atomic_text_output(self.output, encoding="utf-8"):
                    self.fail("An existing destination must not be opened")
        create.assert_not_called()
        self.assertEqual(self.output.read_text(), "Official original")

    def test_destination_created_during_write_is_not_replaced(self):
        with self.assertRaises(FileExistsError):
            with atomic_text_output(self.output, encoding="utf-8") as stream:
                stream.write("Losing concurrent export")
                self.output.write_text("Winning concurrent export")
        self.assertEqual(self.output.read_text(), "Winning concurrent export")
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_write_or_sync_failure_cleans_up_without_publishing(self):
        with self.assertRaisesRegex(OSError, "disk full"):
            with atomic_text_output(self.output, encoding="utf-8") as stream:
                stream.write("Partial results")
                raise OSError("disk full")
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.directory.iterdir()), [])
        with patch(
            "sport_vision.common.local_artifacts.os.fsync", side_effect=OSError("sync failed")
        ):
            with self.assertRaisesRegex(OSError, "sync failed"):
                with atomic_text_output(self.output, encoding="utf-8") as stream:
                    stream.write("Buffered results")
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_unsupported_hard_link_explains_local_export_and_copy(self):
        with patch(
            "sport_vision.common.local_artifacts.os.link",
            side_effect=OSError(errno.EOPNOTSUPP, "Unsupported"),
        ):
            with self.assertRaisesRegex(OSError, "先导出到本地磁盘，再将完整文件复制"):
                with atomic_text_output(self.output, encoding="utf-8") as stream:
                    stream.write("Complete results")
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_forced_kill_leaves_only_a_hidden_temporary_not_a_final_export(self):
        script = """
import sys
from pathlib import Path
from sport_vision.common.local_artifacts import atomic_text_output
with atomic_text_output(Path(sys.argv[1]), encoding='utf-8') as stream:
    stream.write('Partial results')
    stream.flush()
    print('temporary ready', flush=True)
    sys.stdin.readline()
"""
        process = subprocess.Popen(
            [sys.executable, "-c", script, str(self.output)],
            cwd=Path(__file__).resolve().parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertEqual(process.stdout.readline().strip(), "temporary ready")
            self.assertFalse(self.output.exists())
            if os.name == "nt":
                # 同时停止虚拟环境重定向器与真正写文件的子进程。
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True,
                    timeout=5,
                    check=True,
                )
            else:
                process.kill()
            process.communicate(timeout=5)
            self.assertFalse(self.output.exists())
            leftovers = list(self.directory.iterdir())
            self.assertEqual(len(leftovers), 1)
            self.assertTrue(leftovers[0].name.startswith(".results.csv."))
            self.assertTrue(leftovers[0].name.endswith(".tmp"))
            if os.name != "nt":
                self.assertEqual(leftovers[0].stat().st_mode & 0o777, 0o600)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=3)
            process.stdin.close()
            process.stdout.close()
            process.stderr.close()
