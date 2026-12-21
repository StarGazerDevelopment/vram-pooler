"""
Repeated-trial Ollama benchmark suite with statistics and roofline calibration.

A single timing can be noisy (model load, scheduler state, thermal effects).
This module runs the same real generation request multiple times, reports
median/mean/min/max spread, and computes effective model-streaming bandwidth
so the roofline assumptions can be tested against reality.
"""

from __future__ import annotations

import statistics
import time

from vram_pooler.ollama_bench import benchmark_model, is_server_running, pull_model


def summarize_samples(samples: list[float]) -> dict:
    """Return robust statistics for a list of positive measurements."""
    values = [float(v) for v in samples if v is not None and float(v) >= 0]
    if not values:
        return {
            "runs": 0,
            "median": 0.0,
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "stdev": 0.0,
        }
    return {
        "runs": len(values),
        "median": round(statistics.median(values), 3),
        "mean": round(statistics.mean(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "stdev": round(statistics.pstdev(values), 3) if len(values) > 1 else 0.0,
    }


def run_suite(
    model: str,
    *,
    repetitions: int = 3,
    num_predict: int = 64,
    num_ctx: int = 2048,
    prompt: str | None = None,
    host: str | None = None,
    pull: bool = False,
    warmup: bool = True,
    timeout: float = 600.0,
) -> dict:
    """Run a real Ollama model benchmark `repetitions` times and summarize it."""
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    if not is_server_running(host=host):
        return {"ok": False, "model": model, "error": "Ollama server is not reachable"}

    if pull:
        pulled = pull_model(model, host=host)
        if not pulled.get("ok"):
            return {"ok": False, "model": model, "error": f"Pull failed: {pulled.get('error')}"}

    if warmup:
        warm = benchmark_model(
            model,
            prompt=prompt,
            num_predict=min(8, num_predict),
            num_ctx=num_ctx,
            host=host,
            timeout=timeout,
        )
        if not warm.get("ok"):
            return {"ok": False, "model": model, "error": warm.get("error")}

    runs = []
    started = time.perf_counter()
    for i in range(repetitions):
        res = benchmark_model(
            model,
            prompt=prompt,
            num_predict=num_predict,
            num_ctx=num_ctx,
            host=host,
            timeout=timeout,
        )
        if not res.get("ok"):
            return {
                "ok": False,
                "model": model,
                "error": res.get("error"),
                "completed_runs": i,
            }
        runs.append(
            {
                "run": i + 1,
                "decode_tokens_per_sec": res["decode_tokens_per_sec"],
                "prefill_tokens_per_sec": res["prefill_tokens_per_sec"],
                "tokens_generated": res["tokens_generated"],
                "prompt_tokens": res["prompt_tokens"],
                "decode_seconds": res["decode_seconds"],
                "load_seconds": res["load_seconds"],
                "wall_seconds": res["wall_seconds"],
            }
        )

    decode_stats = summarize_samples([r["decode_tokens_per_sec"] for r in runs])
    prefill_stats = summarize_samples([r["prefill_tokens_per_sec"] for r in runs])
    return {
        "ok": True,
        "model": model,
        "repetitions": repetitions,
        "num_predict": num_predict,
        "num_ctx": num_ctx,
        "measured": True,
        "total_wall_seconds": round(time.perf_counter() - started, 3),
        "decode_tokens_per_sec": decode_stats,
        "prefill_tokens_per_sec": prefill_stats,
        "runs": runs,
    }


def calibrate_with_roofline(
    suite_result: dict,
    *,
    model_size_gb: float,
    measured_bandwidth_gbps: float,
) -> dict:
    """
    Compare measured decode speed against the roofline model.

    Effective streaming bandwidth = weight footprint * decode tokens/s.
    Efficiency = effective bandwidth / measured copy bandwidth.  Values above
    1.0 are possible for small/cache-resident models because the copy benchmark
    is not a perfect proxy for the inference kernel's read pattern.
    """
    if not suite_result.get("ok"):
        return {"ok": False, "error": "suite failed"}
    if model_size_gb <= 0 or measured_bandwidth_gbps <= 0:
        raise ValueError("model_size_gb and measured_bandwidth_gbps must be positive")

    decode_tps = float(suite_result["decode_tokens_per_sec"]["median"])
    effective_bw = decode_tps * model_size_gb
    theoretical_max_tps = measured_bandwidth_gbps / model_size_gb
    return {
        "ok": True,
        "model": suite_result.get("model"),
        "model_size_gb": round(model_size_gb, 4),
        "measured_decode_tps_median": decode_tps,
        "measured_decode_tps_min": suite_result["decode_tokens_per_sec"]["min"],
        "measured_decode_tps_max": suite_result["decode_tokens_per_sec"]["max"],
        "measured_copy_bandwidth_gbps": round(measured_bandwidth_gbps, 2),
        "effective_model_bandwidth_gbps": round(effective_bw, 2),
        "roofline_theoretical_max_tps": round(theoretical_max_tps, 2),
        "roofline_efficiency": round(effective_bw / measured_bandwidth_gbps, 3),
        "note": (
            "Effective bandwidth above measured copy bandwidth indicates "
            "cache-resident or multi-core read effects not captured by the copy test."
        ),
    }
