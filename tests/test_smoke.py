import json
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

APP = Path(__file__).resolve().parents[1] / "qwenup.py"


def listener():
    handle = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    handle.bind(("127.0.0.1", 0))
    return handle


class PortableDashboardTest(unittest.TestCase):
    def test_repository_preference_and_default_catalog_fallback(self):
        app = runpy.run_path(str(APP))
        repository = app["DEFAULT_HF_REPO"]
        custom = "ggml-org/Qwen4-35B-A3B-GGUF"
        normalize = app["catalog_repository"]
        load = app["model_catalog"]
        models = [{"repo": repository, "file": "Qwen4-test-Q4_K_M.gguf", "bytes": 100}]
        self.assertEqual(normalize(f"https://huggingface.co/{custom}/tree/main/subfolder"), custom)
        for invalid in ("https://example.com/" + custom, "unsloth/Other-GGUF", "", None):
            with self.assertRaises(ValueError):
                normalize(invalid)

        with tempfile.TemporaryDirectory() as tmp, patch.dict(load.__globals__, {"DATA_DIR": Path(tmp)}):
            self.assertEqual(app["saved_catalog_repository"](), repository)
            app["write_data_file"]("catalog-preferences.json", {"repository": custom})
            self.assertEqual(app["saved_catalog_repository"](), custom)
            with patch.dict(load.__globals__, {"hub_models": lambda repo, *, public: models if repo == repository and public else []}):
                self.assertEqual(load(repository), {"repository": repository, "models": models, "source": "live"})
                self.assertEqual(load(custom)["models"], [])

            def unavailable(*args, **kwargs):
                raise URLError("offline")

            with patch.dict(load.__globals__, {"hub_models": unavailable}):
                self.assertEqual(load(repository)["source"], "cache")
                self.assertEqual(load(repository, refresh=True), {"repository": repository, "models": models, "source": "fallback"})
                with self.assertRaises(URLError):
                    load(custom)

    def test_inference_command_uses_the_same_alias_for_different_weights(self):
        app = runpy.run_path(str(APP))
        command_for = app["command_for"]
        with patch.dict(command_for.__globals__, {"runtime_path": Path("llama-server")}):
            for weights in ("Qwen4-Q4_K_M.gguf", "Qwen4-IQ4_NL-00001-of-00002.gguf"):
                command = command_for(app["DEFAULT_SETTINGS"], {"path": weights, "projectorPath": None})
                self.assertEqual(command[command.index("-m") + 1], weights)
                self.assertEqual(command[command.index("--alias") + 1], "qwen4-mod")
                # Thinking is off, with Qwen's matching sampling so answers do not think out loud.
                self.assertEqual(command[command.index("--reasoning") + 1], "off")
                self.assertEqual(command[command.index("--presence-penalty") + 1], "1.5")

    def test_recommendations_follow_detected_hardware(self):
        profile = runpy.run_path(str(APP))["recommend_profile"]
        small = profile({"totalGB": 8}, {"appleSilicon": False, "gpuLayers": "0", "accelerators": []})
        mac = profile({"totalGB": 36}, {"appleSilicon": True, "gpuLayers": "auto",
                                              "accelerators": [{"memoryGiB": 28}]})
        gpu = profile({"totalGB": 64}, {"appleSilicon": False, "gpuLayers": "auto",
                                              "accelerators": [{"memoryGiB": 24}]})
        self.assertEqual(small["settings"]["contextTokens"], 65536)
        self.assertEqual(small["settings"]["cpuExpertLayers"], 40)
        self.assertTrue(small["settings"]["ssdOffload"])
        self.assertTrue(small["allowExperimental"])
        self.assertFalse(small["settings"]["vision"])
        self.assertEqual(mac["mode"], "Unified-memory GPU")
        self.assertEqual(mac["weightBudgetGiB"], 27)
        self.assertEqual(gpu["settings"]["contextTokens"], 131072)
        self.assertLess(gpu["settings"]["cpuExpertLayers"], mac["settings"]["cpuExpertLayers"])

    def test_starts_and_stops_its_own_child(self):
        module = runpy.run_path(str(APP))
        start = module["start_server"]
        with tempfile.TemporaryDirectory() as tmp:
            with listener() as handle:
                port = handle.getsockname()[1]
            child_code = """
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""
            with patch.dict(start.__globals__, {
                "runtime_path": Path(sys.executable),
                "SERVER_PORT": port,
                "QWEN4_URL": f"http://127.0.0.1:{port}",
                "SERVER_LOG_FILE": Path(tmp) / "runtime.log",
                "command_for": lambda *_: [sys.executable, "-c", child_code, str(port)],
            }):
                try:
                    start({}, {})
                    self.assertEqual(module["status"]["phase"], "ready")
                    self.assertIsNotNone(module["owned_server"]())
                finally:
                    module["stop_server"]()
                self.assertIsNone(module["owned_server"]())
                self.assertFalse(module["server_healthy"]())

    def test_model_inventory_and_occupied_runtime_port(self):
        with tempfile.TemporaryDirectory() as tmp, listener() as inference:
            inference.listen()
            inference_port = inference.getsockname()[1]
            with listener() as page:
                port = page.getsockname()[1]
            models = Path(tmp) / "model library"
            shards = models / "Qwen4 sample"
            shards.mkdir(parents=True)
            for index in (1, 2):
                (shards / f"Qwen4-sample-0000{index}-of-00002.gguf").write_bytes(b"GGUF fixture")
            (shards / "mmproj-F16.gguf").write_bytes(b"GGUF projector fixture")
            (models / "Qwen4-incomplete-00001-of-00002.gguf").write_bytes(b"GGUF fixture")
            url = f"http://127.0.0.1:{port}"
            cmd = [
                sys.executable, str(APP), "--no-browser", "--llama-server", sys.executable,
                "--port", str(port), "--server-port", str(inference_port), "--models", str(models),
                "--data-dir", str(Path(tmp) / "app data"), "--gpu-layers", "0",
                "--model-id", "obsolete-model-id",
            ]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as app:
                try:
                    def request(path, payload=None):
                        if payload is None:
                            req = Request(url + path)
                        else:
                            req = Request(url + path, json.dumps(payload).encode(), {
                                "Content-Type": "application/json", "X-QwenUp": "1",
                            })
                        with urlopen(req, timeout=15) as reply:
                            return reply.read()

                    def await_state(predicate):
                        expires = time.monotonic() + 45  # Hosted CI runners can take a while to detect hardware.
                        while time.monotonic() < expires and app.poll() is None:
                            try:
                                state = json.loads(request("/api/state"))
                            except (URLError, OSError):
                                pass
                            else:
                                if predicate(state):
                                    return state
                            time.sleep(.05)
                        self.fail("Expected dashboard state did not arrive.")

                    state = await_state(lambda state: state["server"]["phase"] == "stopped")
                    self.assertIn(b"QwenUp", request("/"))
                    self.assertEqual(state["connection"]["url"], f"http://127.0.0.1:{inference_port}")
                    self.assertEqual(state["connection"]["modelId"], "qwen4-mod")
                    profiles = json.loads(request("/api/agent-configs"))
                    self.assertEqual(profiles["port"], inference_port)
                    self.assertEqual({agent["id"] for agent in profiles["agents"]},
                                     {"codex", "claude", "omp", "hermes", "pi", "opencode"})
                    self.assertEqual(state["hardware"]["gpuLayers"], "0")
                    self.assertFalse(state["settings"]["onboardingComplete"])
                    self.assertEqual(state["presets"]["balanced"]["cpuExpertLayers"], 40)
                    request("/api/save", {"onboardingComplete": True})
                    await_state(lambda state: state["settings"]["onboardingComplete"])
                    model, = state["models"]
                    self.assertEqual(model["parts"], 2)
                    self.assertTrue(model["visionAvailable"])
                    self.assertEqual(model["key"], "Qwen4 sample/Qwen4-sample.gguf")
                    self.assertEqual(model["path"], str((shards / "Qwen4-sample-00001-of-00002.gguf").resolve()))
                    with self.assertRaises(HTTPError) as invalid:
                        request("/api/start", {"contextTokens": []})
                    self.assertEqual(invalid.exception.code, 400)
                    invalid.exception.close()

                    request("/api/start", {"modelKey": model["key"], "vision": True})
                    result = await_state(lambda state: state["server"]["phase"] == "error")
                    self.assertIn(str(inference_port), result["server"]["message"])
                    self.assertFalse(result["server"]["running"])
                    with socket.create_connection(("127.0.0.1", inference_port), timeout=1):
                        pass

                    with self.assertRaises(HTTPError) as reserved:
                        request("/api/connection", {"port": port})
                    self.assertEqual(reserved.exception.code, 400)
                    reserved.exception.close()
                    with listener() as occupied:
                        occupied.listen()
                        with self.assertRaises(HTTPError) as taken:
                            request("/api/connection", {"port": occupied.getsockname()[1]})
                        self.assertEqual(taken.exception.code, 409)
                        taken.exception.close()
                    with listener() as free:
                        target_port = free.getsockname()[1]
                    with self.assertRaises(HTTPError) as stale:
                        request("/api/agent-configs", {"port": target_port, "action": "update", "agents": ["codex"]})
                    self.assertEqual(stale.exception.code, 409)
                    stale.exception.close()
                    connection = json.loads(request("/api/connection", {"port": target_port}))["connection"]
                    self.assertEqual(connection["previousPort"], inference_port)
                    self.assertEqual(connection["port"], target_port)
                    self.assertEqual(connection["dashboardPort"], port)
                    self.assertEqual(json.loads((Path(tmp) / "app data" / "connection.json").read_text())["port"], target_port)
                    self.assertEqual(json.loads(request("/api/state"))["connection"], connection)
                finally:
                    if app.poll() is None:
                        app.terminate()
                    output, _ = app.communicate(timeout=10)
                    if app.returncode not in (0, -15, 1):
                        self.fail(output)


if __name__ == "__main__":
    unittest.main()
