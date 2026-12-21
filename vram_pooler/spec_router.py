"""
Hardware-aware Adaptive Self-Speculation Router.

Measured motivation on the reference laptop (llama3.2:3b Q4_K_M, 4 threads):
  * baseline llama-server:                    ~13.9 tok/s
  * ngram-simple speculative server, prose:   ~12.2 tok/s  (~9% slower)
  * ngram-simple speculative server, repeat:  ~27.3 tok/s  (~2x faster)
  * 1B draft-model speculation:                6.3-9.5 tok/s (slower)

No single server config is best for every prompt. This module exposes a small
HTTP proxy that classifies each request and forwards it to either a baseline
llama-server or an ngram-speculative llama-server, so repetitive/structured
output gets the 2x speedup while ordinary prose keeps baseline speed.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from vram_pooler.llama_spec import (
    LlamaServer,
    build_server_args,
    find_llama_server,
    wait_for_health,
)

_REPEAT_RE = re.compile(
    r"(\brepeat\b|\bagain\b|\bthree times\b|\btwice\b|\blist\b|\btable\b|"
    r"\bformat\b|\btemplate\b|\bboilerplate\b|\brows?\b|\bcolumns?\b|"
    r"```|\bdef\s+\w+\(|\bclass\s+\w+|\bfunction\s+\w+)",
    re.IGNORECASE,
)


def classify_prompt(prompt: str) -> dict:
    """Heuristic routing decision between baseline and ngram-spec servers."""
    text = prompt or ""
    matches = [m.group(0) for m in _REPEAT_RE.finditer(text)]
    route = "ngram-spec" if matches else "baseline"
    return {
        "route": route,
        "signals": matches[:5],
        "score": min(1.0, 0.5 * len(matches)),
    }


def prompt_class(prompt: str) -> str:
    """Stable coarse class used to learn routing from measured acceptance."""
    text = prompt or ""
    # Count substantive signals; simple/repetitive prompts whose signals are
    # mostly repeat/format words behave differently from code-shaped prompts.
    has_code = bool(re.search(r"(```|\bdef\s+\w+\(|\bclass\s+\w+|\bfunction\s+\w+)", text))
    has_repeat = bool(re.search(r"(\brepeat\b|\bagain\b|\bthree times\b|\btwice\b|\blist\b)", text, re.IGNORECASE))
    if has_code and has_repeat:
        return "code+repeat"
    if has_code:
        return "code"
    if has_repeat:
        return "repeat"
    if len(text) > 500:
        return "long"
    return "prose"


def _class_candidates(prompt: str) -> list[str]:
    """Ordered coarse classes this prompt belongs to (most specific first)."""
    text = prompt or ""
    has_code = bool(re.search(r"(```|\bdef\s+\w+\(|\bclass\s+\w+|\bfunction\s+\w+)", text))
    has_repeat = bool(re.search(r"(\brepeat\b|\bagain\b|\bthree times\b|\btwice\b|\blist\b)", text, re.IGNORECASE))
    classes = []
    if has_code and has_repeat:
        classes.append("code+repeat")
    if has_code:
        classes.append("code")
    if has_repeat:
        classes.append("repeat")
    if len(text) > 500:
        classes.append("long")
    classes.append("prose")
    return classes


class AcceptanceTracker:
    """
    Online acceptance statistics per prompt class.

    ngram-spec is only worth using when draft acceptance is high enough to
    outweigh draft overhead. After `min_samples` samples for a class, classes
    below `min_acceptance` are routed to baseline automatically. More specific
    classes (code, repeat, code+repeat) override the generic prose class when
    they have enough data.
    """

    def __init__(
        self,
        min_acceptance: float = 0.5,
        min_samples: int = 2,
        state_path: str | None = None,
    ):
        self.min_acceptance = float(min_acceptance)
        self.min_samples = int(min_samples)
        self.state_path = state_path
        self.stats = {}
        if state_path:
            self.load()

    def load(self) -> bool:
        """Load persisted acceptance stats if the state file exists."""
        if not self.state_path:
            return False
        try:
            with open(self.state_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            stats = data.get("stats", data) if isinstance(data, dict) else {}
            loaded = {}
            for cls, entry in stats.items():
                if not isinstance(entry, dict):
                    continue
                loaded[str(cls)] = {
                    "draft_n": int(entry.get("draft_n", 0)),
                    "accepted": int(entry.get("accepted", 0)),
                    "samples": int(entry.get("samples", 0)),
                }
            self.stats = loaded
            if "min_acceptance" in data:
                self.min_acceptance = float(data["min_acceptance"])
            if "min_samples" in data:
                self.min_samples = int(data["min_samples"])
            return True
        except Exception:
            return False

    def save(self) -> bool:
        """Persist acceptance stats atomically (temp file + replace)."""
        if not self.state_path:
            return False
        try:
            import os
            import tempfile

            directory = os.path.dirname(os.path.abspath(self.state_path)) or "."
            os.makedirs(directory, exist_ok=True)
            payload = {
                "version": 1,
                "min_acceptance": self.min_acceptance,
                "min_samples": self.min_samples,
                "stats": self.stats,
            }
            fd, tmp_path = tempfile.mkstemp(prefix=".spec_router_", suffix=".tmp", dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2, sort_keys=True)
                os.replace(tmp_path, self.state_path)
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
            return True
        except Exception:
            return False

    def record(self, cls: str, draft_n: int, accepted: int):
        entry = self.stats.setdefault(cls, {"draft_n": 0, "accepted": 0, "samples": 0})
        entry["draft_n"] += int(draft_n)
        entry["accepted"] += int(accepted)
        entry["samples"] += 1
        if self.state_path:
            self.save()

    def acceptance_rate(self, cls: str) -> float:
        entry = self.stats.get(cls)
        if not entry or entry["draft_n"] <= 0:
            return 0.0
        return entry["accepted"] / entry["draft_n"]

    def should_use_spec(self, cls: str) -> bool:
        entry = self.stats.get(cls)
        if not entry or entry["samples"] < self.min_samples:
            return True  # explore until we have real data
        return self.acceptance_rate(cls) >= self.min_acceptance

    def _effective_class(self, prompt: str) -> str:
        specific = [c for c in _class_candidates(prompt) if c != "prose"]
        for cls in specific:
            entry = self.stats.get(cls)
            if entry and entry["samples"] >= self.min_samples:
                return cls
        if specific:
            return specific[0]
        return "prose"

    def decide(self, prompt: str) -> dict:
        heuristic = classify_prompt(prompt)
        cls = self._effective_class(prompt)
        if heuristic["route"] == "ngram-spec":
            if not self.should_use_spec(cls):
                return {
                    "route": "baseline",
                    "class": cls,
                    "signals": heuristic["signals"],
                    "score": heuristic["score"],
                    "reason": (
                        f"acceptance feedback: class {cls!r} acceptance "
                        f"{self.acceptance_rate(cls):.3f} < {self.min_acceptance}"
                    ),
                }
            return {
                "route": "ngram-spec",
                "class": cls,
                "signals": heuristic["signals"],
                "score": heuristic["score"],
                "reason": "heuristic ngram candidate",
            }
        return {
            "route": "baseline",
            "class": cls,
            "signals": heuristic["signals"],
            "score": heuristic["score"],
            "reason": "no repeat/code signals",
        }


_ROUTABLE_PATHS = ("/completion", "/v1/completions", "/v1/chat/completions")


def extract_prompt_text(payload: dict) -> str:
    """Extract classification text from raw completion or OpenAI chat payloads."""
    if "prompt" in payload:
        prompt = payload.get("prompt", "")
        if isinstance(prompt, list):
            return " ".join(str(x) for x in prompt)
        return str(prompt)
    messages = payload.get("messages")
    if isinstance(messages, list):
        parts = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content", "")
            if isinstance(content, list):
                text_bits = []
                for item in content:
                    if isinstance(item, dict) and "text" in item:
                        text_bits.append(str(item.get("text", "")))
                    elif isinstance(item, str):
                        text_bits.append(item)
                parts.append(" ".join(text_bits))
            else:
                parts.append(str(content))
        return " ".join(parts)
    return ""


def _forward_json(
    port: int,
    payload: dict,
    host: str = "127.0.0.1",
    timeout: float = 600.0,
    path: str = "/completion",
) -> tuple[bytes, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://{host}:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(), resp.headers.get("Content-Type", "application/json")


def make_proxy_handler(
    host: str,
    baseline_port: int,
    spec_port: int,
    timeout: float = 600.0,
    tracker: AcceptanceTracker | None = None,
):
    tracker = tracker if tracker is not None else AcceptanceTracker()

    class SpecProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quieter default logging
            return

        def _send(self, status: int, body: bytes, content_type: str = "application/json", route: str = "baseline"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Spec-Route", route)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"status": "ok", "service": "spec-router"}).encode("utf-8")
                self._send(200, body)
                return
            if self.path == "/routes":
                body = json.dumps(
                    {"baseline_port": baseline_port, "spec_port": spec_port, "acceptance": tracker.stats}
                ).encode("utf-8")
                self._send(200, body)
                return
            # Forward other GET paths to baseline.
            try:
                with urllib.request.urlopen(f"http://{host}:{baseline_port}{self.path}", timeout=30) as resp:
                    self._send(resp.status, resp.read(), resp.headers.get("Content-Type", "application/json"), "baseline")
            except Exception as exc:
                self._send(502, json.dumps({"error": str(exc)}).encode("utf-8"), route="error")

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in _ROUTABLE_PATHS:
                self._send(404, b'{"error":"unknown path"}', route="error")
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send(400, b'{"error":"invalid json"}', route="error")
                return
            if not isinstance(payload, dict):
                self._send(400, b'{"error":"json body must be an object"}', route="error")
                return

            prompt = extract_prompt_text(payload)
            decision = tracker.decide(prompt)
            cls = decision.get("class", "prose")
            target_port = spec_port if decision["route"] == "ngram-spec" else baseline_port

            def record_from_data(obj: dict):
                if decision["route"] != "ngram-spec":
                    return
                try:
                    timings = obj.get("timings") or {}
                    draft_n = int(timings.get("draft_n") or 0)
                    accepted = int(timings.get("draft_n_accepted") or 0)
                    if draft_n > 0:
                        tracker.record(cls, draft_n, accepted)
                except Exception:
                    pass

            if payload.get("stream"):
                try:
                    req = urllib.request.Request(
                        f"http://{host}:{target_port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Accept": "text/event-stream",
                        },
                    )
                    resp = urllib.request.urlopen(req, timeout=timeout)
                except urllib.error.HTTPError as exc:
                    err_body = exc.read()
                    self._send(exc.code, err_body, route=decision["route"])
                    return
                except Exception as exc:
                    self._send(502, json.dumps({"error": str(exc)}).encode("utf-8"), route="error")
                    return
                try:
                    self.send_response(resp.status)
                    self.send_header(
                        "Content-Type", resp.headers.get("Content-Type", "text/event-stream")
                    )
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Spec-Route", decision["route"])
                    self.send_header("Connection", "close")
                    self.end_headers()
                    tail = []
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        self.wfile.write(line)
                        self.wfile.flush()
                        if len(tail) < 400:
                            tail.append(line)
                    if decision["route"] == "ngram-spec":
                        for line in reversed(tail):
                            text = line.decode("utf-8", "replace").strip()
                            if not text.startswith("data:"):
                                continue
                            data_str = text[5:].strip()
                            if not data_str or data_str == "[DONE]":
                                continue
                            try:
                                obj = json.loads(data_str)
                            except Exception:
                                continue
                            if isinstance(obj, dict) and obj.get("timings"):
                                record_from_data(obj)
                                break
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    try:
                        resp.close()
                    except Exception:
                        pass
                return

            try:
                body, content_type = _forward_json(
                    target_port, payload, host=host, timeout=timeout, path=path
                )
            except urllib.error.HTTPError as exc:
                err_body = exc.read()
                self._send(exc.code, err_body, route=decision["route"])
                return
            except Exception as exc:
                self._send(502, json.dumps({"error": str(exc)}).encode("utf-8"), route="error")
                return
            if decision["route"] == "ngram-spec":
                try:
                    record_from_data(json.loads(body.decode("utf-8")))
                except Exception:
                    pass
            self._send(200, body, content_type=content_type, route=decision["route"])

    return SpecProxyHandler


def start_proxy(
    baseline_port: int,
    spec_port: int,
    *,
    listen_host: str = "127.0.0.1",
    listen_port: int = 8085,
    host: str = "127.0.0.1",
    tracker: AcceptanceTracker | None = None,
) -> ThreadingHTTPServer:
    handler = make_proxy_handler(host, baseline_port, spec_port, tracker=tracker)
    server = ThreadingHTTPServer((listen_host, listen_port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


class AdaptiveSpecStack:
    """
    Launch baseline + ngram-spec llama-servers and an adaptive proxy in front.

    Note: this loads the target model twice (one baseline, one with ngram
    speculation). On machines where two copies fit in memory, the proxy gives
    baseline speed for prose and ~2x for repetitive prompts. Use
    `manage_servers=False` to point at already-running servers instead.
    """

    def __init__(
        self,
        model_path: str,
        *,
        server_path: str | None = None,
        threads: int = 4,
        ctx: int = 2048,
        baseline_port: int = 8091,
        spec_port: int = 8092,
        proxy_port: int = 8085,
        ngram_draft_max: int = 4,
        state_path: str | None = None,
    ):
        self.model_path = model_path
        self.server_path = find_llama_server(server_path)
        self.threads = threads
        self.ctx = ctx
        self.baseline_port = baseline_port
        self.spec_port = spec_port
        self.proxy_port = proxy_port
        self.ngram_draft_max = ngram_draft_max
        self.state_path = state_path
        self._baseline = None
        self._spec = None
        self.proxy = None
        self.tracker = AcceptanceTracker(state_path=state_path)

    def __enter__(self):
        if not self.server_path:
            raise RuntimeError("llama-server binary not found")
        base_args = build_server_args(
            self.server_path,
            self.model_path,
            spec_type="none",
            threads=self.threads,
            ctx=self.ctx,
            port=self.baseline_port,
        )
        spec_args = build_server_args(
            self.server_path,
            self.model_path,
            spec_type="ngram-simple",
            threads=self.threads,
            ctx=self.ctx,
            port=self.spec_port,
            draft_n_max=self.ngram_draft_max,
        )
        self._baseline = LlamaServer(base_args, port=self.baseline_port).__enter__()
        try:
            self._spec = LlamaServer(spec_args, port=self.spec_port).__enter__()
            self.proxy = start_proxy(
                self.baseline_port,
                self.spec_port,
                listen_port=self.proxy_port,
                tracker=self.tracker,
            )
            if not wait_for_health(self.proxy_port, timeout=15):
                raise RuntimeError("spec-router proxy did not start")
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.proxy is not None:
            try:
                self.proxy.shutdown()
                self.proxy.server_close()
            except Exception:
                pass
            self.proxy = None
        if self._spec is not None:
            self._spec.close()
            self._spec = None
        if self._baseline is not None:
            self._baseline.close()
            self._baseline = None
        return False

    def complete(self, prompt: str, *, n_predict: int = 128, timeout: float = 600.0) -> dict:
        payload = {
            "prompt": prompt,
            "n_predict": int(n_predict),
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": False,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.proxy_port}/completion",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            route = resp.headers.get("X-Spec-Route", "unknown")
            data = json.loads(resp.read().decode("utf-8"))
        timings = data.get("timings", {}) or {}
        return {
            "route": route,
            "predicted_tps": round(float(timings.get("predicted_per_second") or 0.0), 3),
            "predicted_n": int(timings.get("predicted_n") or 0),
            "draft_n": int(timings.get("draft_n") or 0),
            "draft_n_accepted": int(timings.get("draft_n_accepted") or 0),
        }


def benchmark_adaptive_router(
    model_path: str,
    *,
    prompts: dict | None = None,
    repetitions: int = 2,
    n_predict: int = 128,
    threads: int = 4,
    ctx: int = 2048,
    server_path: str | None = None,
    baseline_port: int = 8091,
    spec_port: int = 8092,
    proxy_port: int = 8085,
    ngram_draft_max: int = 4,
    state_path: str | None = None,
) -> dict:
    """Benchmark the full adaptive stack end-to-end through the proxy."""
    import statistics

    from vram_pooler.llama_spec import DEFAULT_PROMPTS

    prompts = prompts or DEFAULT_PROMPTS
    results = {}
    try:
        with AdaptiveSpecStack(
            model_path,
            server_path=server_path,
            threads=threads,
            ctx=ctx,
            baseline_port=baseline_port,
            spec_port=spec_port,
            proxy_port=proxy_port,
            ngram_draft_max=ngram_draft_max,
            state_path=state_path,
        ) as stack:
            for name, prompt in prompts.items():
                runs = []
                for _ in range(max(1, repetitions)):
                    runs.append(stack.complete(prompt, n_predict=n_predict))
                tps_values = [r["predicted_tps"] for r in runs]
                draft_total = sum(r["draft_n"] for r in runs)
                accepted_total = sum(r["draft_n_accepted"] for r in runs)
                results[name] = {
                    "route": runs[0]["route"],
                    "routes_seen": [r["route"] for r in runs],
                    "predicted_tps_median": round(float(statistics.median(tps_values)), 3),
                    "predicted_tps_runs": tps_values,
                    "draft_n_total": draft_total,
                    "draft_n_accepted_total": accepted_total,
                    "acceptance_rate": round(accepted_total / draft_total, 3) if draft_total else 0.0,
                }
            results["_tracker"] = {
                "stats": stack.tracker.stats,
                "min_acceptance": stack.tracker.min_acceptance,
                "min_samples": stack.tracker.min_samples,
            }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "ok": True,
        "model": model_path,
        "threads": threads,
        "n_predict": n_predict,
        "repetitions": repetitions,
        "results": results,
    }


def wait_for_stack(ports: list[int], timeout: float = 120.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if all(wait_for_health(p, timeout=1) for p in ports):
            return True
        time.sleep(0.5)
    return False
