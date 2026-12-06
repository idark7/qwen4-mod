import json
from pathlib import Path
import runpy
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

APP = Path(__file__).resolve().parents[1] / "qwen4-mod.py"


class SettingsValidationTest(unittest.TestCase):
    def test_non_numbers_are_rejected_with_a_message(self):
        app = runpy.run_path(str(APP))
        clean = app["clean_settings"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(clean.__globals__, {"SETTINGS_FILE": Path(tmp) / "s.json"}):
            self.assertEqual(clean({"cpuExpertLayers": "12"})["cpuExpertLayers"], 12)
            self.assertEqual(clean({"contextTokens": 70000})["contextTokens"], 69632)
            for value in ("lots", None, True, [], "inf"):
                with self.assertRaisesRegex(ValueError, "Context size", msg=repr(value)):
                    clean({"contextTokens": value})


class CancelledStartTest(unittest.TestCase):
    def test_a_start_cancelled_before_launch_does_nothing(self):
        app = runpy.run_path(str(APP))
        start = app["start_server"]
        generation = app["current_generation"]()
        app["cancel_starts"]()

        def must_not_launch(*_):
            raise AssertionError("llama-server was launched after Unload")

        with patch.dict(start.__globals__, {"command_for": must_not_launch, "runtime_path": Path("llama-server")}):
            start({}, {}, generation)
        self.assertIsNone(app["owned_server"]())


class InventoryCacheTest(unittest.TestCase):
    def test_scan_is_reused_until_fresh_or_invalidated(self):
        app = runpy.run_path(str(APP))
        installed = app["installed_ggufs"]
        calls = []
        with patch.dict(installed.__globals__, {"scan_ggufs": lambda: calls.append(1) or []}):
            installed(); installed()
            self.assertEqual(len(calls), 1)
            installed(fresh=True)
            app["invalidate_inventory"](); installed()
            self.assertEqual(len(calls), 3)


class PostHandlingTest(unittest.TestCase):
    def test_refusals_and_bad_numbers_answer_cleanly(self):
        app = runpy.run_path(str(APP))
        handler = app["PageHandler"]
        with tempfile.TemporaryDirectory() as tmp:
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with patch.dict(handler.do_POST.__globals__, {"PAGE_PORT": port, "SETTINGS_FILE": Path(tmp) / "s.json"}):
                    def post(body, page_header=True):
                        headers = {"Content-Type": "application/json"}
                        if page_header:
                            headers["X-Qwen4-Mod"] = "1"
                        request = Request(f"http://127.0.0.1:{port}/api/save", json.dumps(body).encode(), headers)
                        try:
                            with urlopen(request, timeout=10) as response:
                                return response.status, json.load(response)
                        except HTTPError as error:
                            return error.code, json.load(error)

                    for _ in range(20):  # a refusal used to reset the connection while the body was unread
                        self.assertEqual(post({"x": "y" * 2000}, page_header=False)[0], 403)
                    code, reply = post({"contextTokens": "lots"})
                    self.assertEqual((code, reply["error"]), (400, "Context size must be a number."))
            finally:
                server.shutdown()
                server.server_close()


class AgentSyncOnLoadTest(unittest.TestCase):
    def test_load_updates_existing_agents_and_never_adds_new_ones(self):
        app = runpy.run_path(str(APP))
        sync = app["sync_agent_configs"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"HOME": tmp, "USERPROFILE": tmp}, clear=True):
            home = Path(tmp)
            existing = home / ".pi" / "agent" / "models.json"
            existing.parent.mkdir(parents=True)
            existing.write_text(json.dumps({"providers": {"qwen4-gguf": {"baseUrl": "http://127.0.0.1:8092/v1", "models": [
                {"id": "qwen4-mod", "contextWindow": 8192, "maxTokens": 4096}]}}}), encoding="utf-8")
            with patch.dict(sync.__globals__, {"DATA_DIR": home / "data", "MODEL_DIR": home / "models",
                                               "QWEN4_URL": "http://127.0.0.1:8092"}):
                sync(131072)
                result = app["status"]["agentSync"]
            self.assertEqual(result["updated"], ["Pi"])
            self.assertEqual(result["errors"], [])
            model = json.loads(existing.read_text(encoding="utf-8"))["providers"]["qwen4-gguf"]["models"][0]
            self.assertEqual((model["contextWindow"], model["maxTokens"]), (131072, 16384))
            self.assertFalse((home / ".codex").exists())
            self.assertFalse((home / "data" / "agent-profiles" / "claude.json").exists())

    def test_start_syncs_only_when_switched_on(self):
        app = runpy.run_path(str(APP))
        start = app["start_server"]
        calls = []

        class Ready:
            pid = 1
            def poll(self): return None
            def terminate(self): pass
            def wait(self, timeout=None): pass

        with tempfile.TemporaryDirectory() as tmp:
            for setting, expected in ((True, [65536]), (False, [])):
                calls.clear()
                with patch.dict(start.__globals__, {
                    "runtime_path": Path("llama-server"), "SERVER_LOG_FILE": Path(tmp) / "log",
                    "command_for": lambda *_: ["llama-server"], "check_port_available": lambda port: None,
                    "server_healthy": lambda: True, "sync_agent_configs": calls.append,
                }), patch("subprocess.Popen", lambda *a, **k: Ready()):
                    start({"syncAgents": setting, "contextTokens": 65536}, {})
                    app["stop_server"]()
                self.assertEqual(calls, expected)


if __name__ == "__main__":
    unittest.main()
