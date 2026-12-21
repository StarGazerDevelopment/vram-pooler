"""
Real speculative-decoding benchmark and server launcher for llama.cpp.

Speculative decoding accelerates *some* workloads and slows others; this module
measures instead of assuming. It drives a local `llama-server` binary over HTTP
and reads llama.cpp's own timing fields (`predicted_per_second`, `draft_n`,
`draft_n_accepted`).

Measured on the reference laptop (Ryzen 5 7530U, target llama3.2:3b Q4_K_M):
  * baseline:                ~13.9 tok/s
  * naive draft model (1B):  6.3-9.5 tok/s (draft model is too large; slower)
  * ngram-simple, prose:     12.2 tok/s (slightly slower)
  * ngram-simple, code:      13.8 tok/s (flat)
  * ngram-simple, repeated:  27.3 tok/s (~2x faster, 98/98 accepted)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_PROMPTS = {
    "prose": (
        "Explain in two short paragraphs why memory bandwidth limits the "
        "tokens per second of large language model inference."
    ),
    "code": (
        "Write a Python function that returns the Fibonacci sequence up to n "
        "using iteration. Include a docstring and three example calls."
    ),
    "repetitive": (
        "Write a haiku about mountains, then repeat it three times separated "
        "by blank lines."
    ),
}


def find_llama_server(explicit: str | None = None) -> str | None:
    """Locate a llama-server binary from explicit path, env, workspace, or PATH."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    env = os.environ.get("LLAMA_SERVER")
    if env:
        candidates.append(env)
    # Workspace layout: <workspace>/tools/llama.cpp/llama-server.exe
    pkg_dir = Path(__file__).resolve().parent
    workspace_tool = pkg_dir.parents[1] / "tools" / "llama.cpp" / "llama-server.exe"
    candidates.append(str(workspace_tool))
    found = shutil.which("llama-server")
    if found:
        candidates.append(found)
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def build_server_args(
    server_path: str,
    model_path: str,
    *,
    draft_model: str | None = None,
    spec_type: str = "none",
    threads: int = 4,
    ctx: int = 2048,
    port: int = 8084,
    host: str = "127.0.0.1",
    ngram_n: int = 4,
    ngram_m: int = 16,
    ngram_min_hits: int = 1,
    draft_n_max: int = 4,
) -> list[str]:
    args = [
        server_path,
        "-m",
        model_path,
        "-t",
        str(int(threads)),
        "-c",
        str(int(ctx)),
        "--host",
        host,
        "--port",
        str(int(port)),
        "--no-webui",
    ]
    if spec_type == "ngram-simple":
        args += [
            "--spec-type",
            "ngram-simple",
            "--spec-ngram-simple-size-n",
            str(int(ngram_n)),
            "--spec-ngram-simple-size-m",
            str(int(ngram_m)),
            "--spec-ngram-simple-min-hits",
            str(int(ngram_min_hits)),
            "--spec-draft-n-max",
            str(int(draft_n_max)),
        ]
    elif spec_type == "draft-simple":
        if not draft_model:
            raise ValueError("draft_model is required for spec_type='draft-simple'")
        args += [
            "-md",
            draft_model,
            "--spec-type",
            "draft-simple",
            "--spec-draft-n-max",
            str(int(draft_n_max)),
        ]
    elif spec_type not in ("none", "baseline", None):
        raise ValueError(f"Unsupported spec_type: {spec_type}")
    return args


def wait_for_health(port: int, timeout: float = 120.0, host: str = "127.0.0.1") -> bool:
    deadline = time.time() + timeout
    url = f"http://{host}:{port}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                body = resp.read().decode("utf-8", "replace")
                if '"ok"' in body or '"status":"ok"' in body:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


class LlamaServer:
    """Context manager that launches llama-server and terminates it on exit."""

    def __init__(self, args: list[str], port: int, host: str = "127.0.0.1", startup_timeout: float = 120.0):
        self.args = args
        self.port = port
        self.host = host
        self.startup_timeout = startup_timeout
        self.proc = None

    def __enter__(self):
        creationflags = 0
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW
        self.proc = subprocess.Popen(
            self.args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        if not wait_for_health(self.port, timeout=self.startup_timeout, host=self.host):
            self.close()
            raise RuntimeError("llama-server failed to become healthy in time")
        return self

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        finally:
            self.proc = None

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def llama_complete(
    port: int,
    prompt: str,
    *,
    n_predict: int = 128,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: float = 300.0,
    host: str = "127.0.0.1",
) -> dict:
    payload = {
        "prompt": prompt,
        "n_predict": int(n_predict),
        "temperature": temperature,
        "seed": seed,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        f"http://{host}:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - started
    timings = data.get("timings", {}) or {}
    draft_n = int(timings.get("draft_n") or 0)
    accepted = int(timings.get("draft_n_accepted") or 0)
    return {
        "predicted_tps": round(float(timings.get("predicted_per_second") or 0.0), 3),
        "predicted_n": int(timings.get("predicted_n") or data.get("tokens_predicted") or 0),
        "prompt_tps": round(float(timings.get("prompt_per_second") or 0.0), 3),
        "draft_n": draft_n,
        "draft_n_accepted": accepted,
        "acceptance_rate": round(accepted / draft_n, 3) if draft_n > 0 else 0.0,
        "wall_seconds": round(wall, 3),
    }


def _median(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return 0.0
    mid = len(vals) // 2
    if len(vals) % 2:
        return round(float(vals[mid]), 3)
    return round((vals[mid - 1] + vals[mid]) / 2.0, 3)


def benchmark_mode(
    server_path: str,
    model_path: str,
    *,
    spec_type: str = "none",
    draft_model: str | None = None,
    prompts: dict | None = None,
    repetitions: int = 2,
    n_predict: int = 128,
    threads: int = 4,
    ctx: int = 2048,
    port: int = 8084,
    draft_n_max: int = 4,
) -> dict:
    """Measure one server mode across prompts using real llama.cpp timings."""
    prompts = prompts or DEFAULT_PROMPTS
    args = build_server_args(
        server_path,
        model_path,
        draft_model=draft_model,
        spec_type=spec_type,
        threads=threads,
        ctx=ctx,
        port=port,
        draft_n_max=draft_n_max,
    )
    results = {}
    try:
        with LlamaServer(args, port=port):
            for name, prompt in prompts.items():
                runs = []
                for _ in range(max(1, repetitions)):
                    runs.append(llama_complete(port, prompt, n_predict=n_predict))
                results[name] = {
                    "predicted_tps_median": _median([r["predicted_tps"] for r in runs]),
                    "predicted_tps_runs": [r["predicted_tps"] for r in runs],
                    "acceptance_rate_median": _median([r["acceptance_rate"] for r in runs]),
                    "draft_n_total": sum(r["draft_n"] for r in runs),
                    "draft_n_accepted_total": sum(r["draft_n_accepted"] for r in runs),
                }
    except Exception as exc:
        return {"ok": False, "mode": spec_type, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "mode": spec_type, "results": results}


def benchmark_speculative(
    model_path: str,
    *,
    server_path: str | None = None,
    draft_model: str | None = None,
    modes: list[str] | None = None,
    repetitions: int = 2,
    n_predict: int = 128,
    threads: int = 4,
    ctx: int = 2048,
    port: int = 8084,
) -> dict:
    """Run baseline, ngram-simple and optionally draft-simple and compare them."""
    server = find_llama_server(server_path)
    if not server:
        return {"ok": False, "error": "llama-server binary not found (pass --server or set LLAMA_SERVER)"}
    if not os.path.isfile(model_path):
        return {"ok": False, "error": f"Model file not found: {model_path}"}
    if draft_model and not os.path.isfile(draft_model):
        return {"ok": False, "error": f"Draft model file not found: {draft_model}"}

    modes = modes or ["baseline", "ngram-simple"]
    if draft_model and "draft-simple" not in modes:
        modes.append("draft-simple")

    all_results = {}
    for mode in modes:
        spec_type = "none" if mode == "baseline" else mode
        all_results[mode] = benchmark_mode(
            server,
            model_path,
            spec_type=spec_type,
            draft_model=draft_model if mode == "draft-simple" else None,
            repetitions=repetitions,
            n_predict=n_predict,
            threads=threads,
            ctx=ctx,
            port=port,
        )

    baseline = all_results.get("baseline", {}).get("results", {})
    speedups = {}
    for mode, res in all_results.items():
        if mode == "baseline" or not res.get("ok"):
            continue
        speedups[mode] = {}
        for prompt_name, stats in res.get("results", {}).items():
            base = baseline.get(prompt_name, {}).get("predicted_tps_median", 0.0)
            if base:
                speedups[mode][prompt_name] = round(stats["predicted_tps_median"] / base, 3)

    return {
        "ok": True,
        "model": model_path,
        "server": server,
        "threads": threads,
        "n_predict": n_predict,
        "results": all_results,
        "speedups_vs_baseline": speedups,
    }


def sweep_ngram_draft_max(
    model_path: str,
    *,
    draft_max_values: list[int] | None = None,
    server_path: str | None = None,
    prompts: dict | None = None,
    repetitions: int = 1,
    n_predict: int = 128,
    threads: int = 4,
    ctx: int = 2048,
    port: int = 8084,
) -> dict:
    """Measure ngram-simple speed and acceptance across draft lengths."""
    server = find_llama_server(server_path)
    if not server:
        return {"ok": False, "error": "llama-server binary not found (pass --server or set LLAMA_SERVER)"}
    if not os.path.isfile(model_path):
        return {"ok": False, "error": f"Model file not found: {model_path}"}
    values = draft_max_values or [4, 8, 16, 32]
    results = {}
    for value in values:
        res = benchmark_mode(
            server,
            model_path,
            spec_type="ngram-simple",
            prompts=prompts,
            repetitions=repetitions,
            n_predict=n_predict,
            threads=threads,
            ctx=ctx,
            port=port,
            draft_n_max=value,
        )
        results[str(value)] = res
    return {
        "ok": True,
        "model": model_path,
        "threads": threads,
        "n_predict": n_predict,
        "repetitions": repetitions,
        "draft_max_values": values,
        "results": results,
    }
