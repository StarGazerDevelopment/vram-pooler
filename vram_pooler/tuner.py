"""
Real Ollama runtime tuning: sweep thread counts and context sizes to find the
fastest measured settings for a model on this machine.

Bottleneck notes from real measurements on the reference laptop:
  * Ollama's auto thread choice was already near-optimal (3B: ~15 tok/s), but
    forcing all 12 logical threads dropped throughput to ~11 tok/s (~26% loss)
    and forcing 2 threads dropped it to ~11 tok/s. The optimum is per-model:
    sweep rather than assume.
  * Decode speed scales inversely with model weight footprint (memory-bandwidth
    bound): 135M -> 98 tok/s, 0.5B -> 63, 1B -> 23, 3B -> 14.
  * Context length 512 vs 2048 vs 8192 changed decode speed by only ~5%.
"""

from __future__ import annotations

import statistics

from vram_pooler.detector import inspect_hardware
from vram_pooler.ollama_bench import benchmark_model, is_server_running


def recommended_thread_candidates(hardware: dict | None = None) -> list[int]:
    hw = hardware if hardware is not None else inspect_hardware()
    cpu = hw.get("cpu", {})
    physical = int(cpu.get("physical_cores") or 0)
    logical = int(cpu.get("logical_cores") or 0)
    if physical <= 0:
        physical = max(1, logical // 2 if logical > 2 else logical or 1)
    if logical <= 0:
        logical = physical
    raw = {
        2,
        max(1, physical // 2),
        physical,
        max(1, (physical * 3) // 4),
        max(1, (logical + physical) // 2),
    }
    return sorted(c for c in raw if 1 <= c <= max(logical, physical) and c <= 32)


def _measure(model: str, *, options: dict, num_predict: int, num_ctx: int, reps: int, host: str | None):
    values = []
    for _ in range(max(1, reps)):
        res = benchmark_model(
            model,
            num_predict=num_predict,
            num_ctx=num_ctx,
            options=options,
            host=host,
        )
        if not res.get("ok"):
            return None, res.get("error")
        values.append(res["decode_tokens_per_sec"])
    return round(statistics.median(values), 3), None


def tune_model(
    model: str,
    *,
    thread_candidates: list[int] | None = None,
    context_candidates: list[int] | None = None,
    repetitions: int = 2,
    num_predict: int = 48,
    host: str | None = None,
) -> dict:
    """Sweep thread counts (and contexts) and return the fastest measured combo."""
    if not is_server_running(host=host):
        return {"ok": False, "model": model, "error": "Ollama server is not reachable"}

    hw = inspect_hardware()
    candidates = thread_candidates or recommended_thread_candidates(hw)
    contexts = context_candidates or [512, 2048]

    # Baseline: Ollama defaults (auto threads, default context)
    baseline_tps, err = _measure(
        model,
        options={},
        num_predict=num_predict,
        num_ctx=2048,
        reps=repetitions,
        host=host,
    )
    if err:
        return {"ok": False, "model": model, "error": err}

    thread_results = []
    best = {"threads": None, "num_ctx": 2048, "decode_tps": baseline_tps}
    for threads in candidates:
        tps, err = _measure(
            model,
            options={"num_thread": threads},
            num_predict=num_predict,
            num_ctx=2048,
            reps=repetitions,
            host=host,
        )
        if err:
            thread_results.append({"num_thread": threads, "error": err})
            continue
        entry = {"num_thread": threads, "decode_tps": tps}
        thread_results.append(entry)
        if tps > best["decode_tps"]:
            best = {"threads": threads, "num_ctx": 2048, "decode_tps": tps}

    # Context sweep at the best thread count found so far.
    context_results = []
    for ctx in contexts:
        opts = {"num_thread": best["threads"]} if best["threads"] else {}
        tps, err = _measure(
            model,
            options=opts,
            num_predict=num_predict,
            num_ctx=ctx,
            reps=max(1, repetitions - 1) if repetitions > 1 else 1,
            host=host,
        )
        if err:
            context_results.append({"num_ctx": ctx, "error": err})
            continue
        context_results.append({"num_ctx": ctx, "decode_tps": tps})
        if tps > best["decode_tps"]:
            best = {
                "threads": best["threads"],
                "num_ctx": ctx,
                "decode_tps": tps,
            }

    speedup = round(best["decode_tps"] / baseline_tps, 3) if baseline_tps > 0 else 1.0
    return {
        "ok": True,
        "model": model,
        "measured": True,
        "cpu": hw.get("cpu", {}),
        "thread_candidates": candidates,
        "baseline_decode_tps": baseline_tps,
        "thread_sweep": thread_results,
        "context_sweep": context_results,
        "best_config": best,
        "best_options": {
            **({"num_thread": best["threads"]} if best["threads"] else {}),
            "num_ctx": best["num_ctx"],
        },
        "speedup_vs_default": speedup,
    }
