"""
Real model download + benchmark via Ollama.

The previous "downloader" slept for two seconds and returned a fabricated
500-token / 2.31-second result.  This version actually calls the local Ollama
server: optionally pulls the model, then benchmarks it and reports measured
tokens/sec or a truthful failure.
"""

from __future__ import annotations

from vram_pooler.ollama_bench import benchmark_model, is_server_running, pull_model


def download_and_benchmark_model(
    model_name: str = "llama3.2:1b",
    *,
    pull: bool = True,
    num_predict: int = 64,
    host: str | None = None,
) -> dict:
    if not is_server_running(host=host):
        return {
            "ok": False,
            "model_downloaded": model_name,
            "error": "Ollama server is not reachable at the configured host.",
            "measured": False,
        }

    if pull:
        pull_result = pull_model(model_name, host=host)
        if not pull_result.get("ok"):
            return {
                "ok": False,
                "model_downloaded": model_name,
                "error": f"Pull failed: {pull_result.get('error')}",
                "measured": False,
            }

    bench = benchmark_model(model_name, num_predict=num_predict, host=host)
    if not bench.get("ok"):
        return {
            "ok": False,
            "model_downloaded": model_name,
            "error": bench.get("error"),
            "measured": False,
        }
    return {
        "ok": True,
        "model_downloaded": model_name,
        "measured": True,
        "benchmark_tokens_generated": bench["tokens_generated"],
        "decode_seconds": bench["decode_seconds"],
        "achieved_tokens_per_sec": bench["decode_tokens_per_sec"],
        "prefill_tokens_per_sec": bench["prefill_tokens_per_sec"],
        "prompt_tokens": bench["prompt_tokens"],
        "load_seconds": bench["load_seconds"],
        "wall_seconds": bench["wall_seconds"],
        "status": "Real Ollama benchmark completed",
    }
