"""
Real inference benchmarking through a local Ollama server.

Unlike the old simulated benchmark, every number here comes from Ollama's own
timing fields (`eval_count`, `eval_duration`, `prompt_eval_count`, ...).  If no
server is reachable or the model is not installed, the result says so instead
of inventing a throughput number.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


def _url(path: str, host: str | None = None) -> str:
    return f"{(host or DEFAULT_HOST).rstrip('/')}{path}"


def request_json(path: str, payload: dict | None = None, timeout: float = 30.0, host: str | None = None):
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(_url(path, host), data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def is_server_running(host: str | None = None, timeout: float = 2.0) -> bool:
    try:
        request_json("/api/tags", timeout=timeout, host=host)
        return True
    except Exception:
        return False


def list_models(host: str | None = None) -> list:
    try:
        data = request_json("/api/tags", timeout=5.0, host=host)
    except Exception:
        return []
    models = []
    for m in data.get("models", []):
        details = m.get("details", {}) or {}
        models.append(
            {
                "name": m.get("name") or m.get("model"),
                "size_gb": round(float(m.get("size", 0)) / (1024 ** 3), 2),
                "parameter_size": details.get("parameter_size", ""),
                "quantization_level": details.get("quantization_level", ""),
                "family": details.get("family", ""),
            }
        )
    return models


def pull_model(model: str, host: str | None = None, timeout: float = 3600.0) -> dict:
    """Download a model through Ollama, consuming its streaming progress lines."""
    payload = {"name": model, "stream": True}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        _url("/api/pull", host), data=data, headers={"Content-Type": "application/json"}
    )
    last = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                try:
                    last = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if last.get("error"):
                    return {"ok": False, "error": last["error"]}
        return {"ok": True, "status": last.get("status", "success"), "model": model}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def benchmark_model(
    model: str,
    prompt: str | None = None,
    num_predict: int = 64,
    num_ctx: int = 2048,
    host: str | None = None,
    timeout: float = 600.0,
    options: dict | None = None,
) -> dict:
    """
    Run a real generation request and compute tokens/s from server timings.

    `prompt_eval_*` (prefill) and `eval_*` (decode/generation) are reported
    separately because decode speed is what single-stream users perceive.
    """
    if not prompt:
        prompt = (
            "Explain in two short paragraphs why memory bandwidth limits the "
            "tokens per second of large language model inference."
        )
    model_options = {
        "num_predict": int(num_predict),
        "num_ctx": int(num_ctx),
        "temperature": 0.0,
    }
    if options:
        model_options.update(options)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": model_options,
    }
    started = time.perf_counter()
    try:
        result = request_json("/api/generate", payload=payload, timeout=timeout, host=host)
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        return {
            "ok": False,
            "model": model,
            "error": f"HTTP {exc.code}: {body or exc.reason}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "model": model,
            "error": (
                f"{type(exc).__name__}: {exc}. "
                "Is Ollama running and is the model pulled?"
            ),
        }
    wall_seconds = time.perf_counter() - started

    eval_count = int(result.get("eval_count") or 0)
    eval_duration_ns = float(result.get("eval_duration") or 0.0)
    prompt_eval_count = int(result.get("prompt_eval_count") or 0)
    prompt_eval_duration_ns = float(result.get("prompt_eval_duration") or 0.0)
    load_duration_ns = float(result.get("load_duration") or 0.0)
    total_duration_ns = float(result.get("total_duration") or 0.0)

    decode_tps = (
        round(eval_count / (eval_duration_ns / 1e9), 2)
        if eval_count > 0 and eval_duration_ns > 0
        else 0.0
    )
    prefill_tps = (
        round(prompt_eval_count / (prompt_eval_duration_ns / 1e9), 2)
        if prompt_eval_count > 0 and prompt_eval_duration_ns > 0
        else 0.0
    )

    return {
        "ok": True,
        "model": model,
        "response": result.get("response", ""),
        "done_reason": result.get("done_reason", ""),
        "tokens_generated": eval_count,
        "prompt_tokens": prompt_eval_count,
        "decode_tokens_per_sec": decode_tps,
        "prefill_tokens_per_sec": prefill_tps,
        "load_seconds": round(load_duration_ns / 1e9, 3),
        "decode_seconds": round(eval_duration_ns / 1e9, 3),
        "server_total_seconds": round(total_duration_ns / 1e9, 3),
        "wall_seconds": round(wall_seconds, 3),
        "measured": True,
    }
