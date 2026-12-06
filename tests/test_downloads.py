import hashlib
import io
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from downloads import CHUNK, DownloadManager


class Response(io.BytesIO):
    def __init__(self, data, offset, on_first_read=None):
        super().__init__(data[offset:])
        self.status = 206 if offset else 200
        self.headers = {"Content-Range": f"bytes {offset}-{len(data) - 1}/{len(data)}"}
        self.on_first_read = on_first_read

    def read(self, size):
        chunk = super().read(size)
        if self.on_first_read:
            callback, self.on_first_read = self.on_first_read, None
            callback()
        return chunk


class DownloadsTest(unittest.TestCase):
    def await_status(self, manager, status):
        end = time.monotonic() + 6
        while time.monotonic() < end:
            jobs = manager.snapshot()["jobs"]
            if jobs and jobs[0]["status"] == status:
                return jobs[0]
            time.sleep(.02)
        self.fail(f"Expected download status {status}: {manager.snapshot()}")

    def test_pause_persist_resume_verify_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "models"
            root.mkdir()
            manifest = Path(tmp) / "downloads.json"
            manager = DownloadManager(root, manifest)
            token = "hf_TestReadToken"
            manager.set_token(token)
            data = b"GGUF" + b"q" * (CHUNK * 2)
            model = {
                "repo": "test/Qwen4-GGUF",
                "file": "Qwen4-Test-Q4_K_M.gguf",
                "downloadFiles": [{
                    "name": "Qwen4-Test-Q4_K_M.gguf",
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "url": "https://huggingface.co/test/Qwen4-GGUF/resolve/main/Qwen4-Test-Q4_K_M.gguf",
                }],
            }
            reading = threading.Event()
            release_read = threading.Event()

            def block():
                reading.set()
                release_read.wait(4)

            with patch("downloads.open_hub", return_value=Response(data, 0, block)):
                key = manager.queue(model)
                self.assertTrue(reading.wait(4))
                manager.action(key, "pause", allow_delete=True)
                release_read.set()
                paused = self.await_status(manager, "paused")
            self.assertEqual(paused["received"], CHUNK)
            self.assertNotIn(token, manifest.read_text(encoding="utf-8"))

            reopened = DownloadManager(root, manifest)
            self.assertFalse(reopened.snapshot()["tokenSet"])
            with patch("downloads.open_hub", return_value=Response(data, CHUNK)) as fetch:
                reopened.action(key, "resume", allow_delete=True)
                completed = self.await_status(reopened, "completed")
                self.assertEqual(fetch.call_args.args[2], CHUNK)
            self.assertEqual(completed["received"], len(data))
            with self.assertRaisesRegex(ValueError, "Unload"):
                reopened.action(key, "delete", allow_delete=False)
            reopened.action(key, "delete", allow_delete=True)
            self.assertEqual(reopened.snapshot()["jobs"], [])
            self.assertEqual(list(root.rglob("*.gguf")), [])
