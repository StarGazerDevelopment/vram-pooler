"""Test acceptance-feedback routing in spec_router with stub servers."""

import json
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

from vram_pooler.spec_router import AcceptanceTracker, start_proxy


def _make_stub(tag, timings):
    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            self.rfile.read(length)
            out = json.dumps({"tag": tag, "timings": timings}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            out = json.dumps({"tag": tag}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    return Stub


class TestFeedbackRouting(unittest.TestCase):
    def setUp(self):
        # Spec stub reports poor acceptance; baseline stub has no timings.
        self.base = HTTPServer(("127.0.0.1", 0), _make_stub("base", {}))
        self.spec = HTTPServer(("127.0.0.1", 0), _make_stub("spec", {"draft_n": 10, "draft_n_accepted": 1}))
        threading.Thread(target=self.base.serve_forever, daemon=True).start()
        threading.Thread(target=self.spec.serve_forever, daemon=True).start()
        self.tracker = AcceptanceTracker(min_acceptance=0.5, min_samples=2)
        self.proxy = start_proxy(
            self.base.server_address[1],
            self.spec.server_address[1],
            listen_port=0,
            tracker=self.tracker,
        )
        self.port = self.proxy.server_address[1]

    def tearDown(self):
        self.proxy.shutdown()
        self.proxy.server_close()
        self.base.shutdown()
        self.base.server_close()
        self.spec.shutdown()
        self.spec.server_close()

    def _post(self, prompt):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/completion",
            data=json.dumps({"prompt": prompt}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.headers.get("X-Spec-Route"), json.loads(resp.read())

    def test_code_class_falls_back_to_baseline_after_poor_acceptance(self):
        prompt = "Write a Python function that returns a + b."
        # First two requests explore ngram-spec; the stub reports 10% acceptance.
        route1, body1 = self._post(prompt)
        route2, body2 = self._post(prompt)
        self.assertEqual(route1, "ngram-spec")
        self.assertEqual(body1["tag"], "spec")
        self.assertEqual(route2, "ngram-spec")
        # After two samples the tracker should route the code class to baseline.
        route3, body3 = self._post(prompt)
        self.assertEqual(route3, "baseline")
        self.assertEqual(body3["tag"], "base")
        self.assertIn("code", self.tracker.stats)

    def test_prose_always_baseline(self):
        route, body = self._post("Explain memory bandwidth in simple terms.")
        self.assertEqual(route, "baseline")
        self.assertEqual(body["tag"], "base")

    def test_acceptance_state_persists_across_restart(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "spec_state.json")
            first = AcceptanceTracker(min_acceptance=0.5, min_samples=2, state_path=path)
            first.record("code", 10, 1)
            first.record("code", 10, 2)
            self.assertTrue(os.path.exists(path))
            self.assertEqual(first.decide("Write a Python function.")["route"], "baseline")

            # New tracker (simulated restart) loads the persisted stats.
            second = AcceptanceTracker(min_acceptance=0.5, min_samples=2, state_path=path)
            self.assertEqual(second.stats["code"]["samples"], 2)
            self.assertAlmostEqual(second.acceptance_rate("code"), 0.15)
            self.assertEqual(second.decide("Write a Python function.")["route"], "baseline")

    def test_corrupt_state_file_is_ignored(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("{not json")
            tracker = AcceptanceTracker(state_path=path)
            self.assertEqual(tracker.stats, {})
            self.assertEqual(tracker.decide("repeat this twice")["route"], "ngram-spec")


class TestStreamingProxy(unittest.TestCase):
    def setUp(self):
        class BaseStub(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                self.rfile.read(length)
                out = json.dumps({"tag": "base"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        class SpecStreamStub(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                first = {
                    "choices": [{"delta": {"content": "haiku "}}],
                }
                final = {
                    "choices": [{"delta": {}}],
                    "timings": {"draft_n": 8, "draft_n_accepted": 8},
                }
                self.wfile.write(f"data: {json.dumps(first)}\n\n".encode())
                self.wfile.flush()
                self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.base = HTTPServer(("127.0.0.1", 0), BaseStub)
        self.spec = HTTPServer(("127.0.0.1", 0), SpecStreamStub)
        threading.Thread(target=self.base.serve_forever, daemon=True).start()
        threading.Thread(target=self.spec.serve_forever, daemon=True).start()
        self.tracker = AcceptanceTracker()
        self.proxy = start_proxy(
            self.base.server_address[1],
            self.spec.server_address[1],
            listen_port=0,
            tracker=self.tracker,
        )
        self.port = self.proxy.server_address[1]

    def tearDown(self):
        self.proxy.shutdown()
        self.proxy.server_close()
        self.base.shutdown()
        self.base.server_close()
        self.spec.shutdown()
        self.spec.server_close()

    def test_streaming_sse_is_forwarded_and_timings_recorded(self):
        payload = {
            "model": "local",
            "stream": True,
            "messages": [{"role": "user", "content": "Write a poem, then repeat it twice."}],
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.headers.get("X-Spec-Route"), "ngram-spec")
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            body = resp.read().decode()
        self.assertIn("haiku", body)
        self.assertIn("data: [DONE]", body)
        self.assertEqual(self.tracker.stats["repeat"]["draft_n"], 8)
        self.assertEqual(self.tracker.stats["repeat"]["accepted"], 8)
        self.assertEqual(self.tracker.stats["repeat"]["samples"], 1)


if __name__ == "__main__":
    unittest.main()
