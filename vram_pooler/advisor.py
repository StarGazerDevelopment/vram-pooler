"""
Hardware-aware local model advisor.

Given detected hardware and measured memory bandwidth, ranks popular open
models/quantizations by whether they fit and their estimated decode speed.
All numbers come from the roofline model; no simulated benchmarks.
"""

from __future__ import annotations

from vram_pooler.detector import inspect_hardware
from vram_pooler.orchestrator import benchmark_streaming_bandwidth
from vram_pooler.roofline import (
    DEFAULT_EFFICIENCY,
    QUANTIZATION_ORDER,
    analyze_model,
    estimate_footprint_gb,
)

# Common open-weight models (parameter counts in billions, approximate).
MODEL_CATALOG = [
    {"name": "Qwen2.5-0.5B-Instruct", "params_b": 0.5, "family": "Qwen2.5"},
    {"name": "Llama-3.2-1B-Instruct", "params_b": 1.2, "family": "Llama 3.2"},
    {"name": "Qwen2.5-1.5B-Instruct", "params_b": 1.5, "family": "Qwen2.5"},
    {"name": "Llama-3.2-3B-Instruct", "params_b": 3.2, "family": "Llama 3.2"},
    {"name": "Qwen2.5-3B-Instruct", "params_b": 3.1, "family": "Qwen2.5"},
    {"name": "Phi-3.5-mini-instruct", "params_b": 3.8, "family": "Phi-3.5"},
    {"name": "Mistral-7B-Instruct-v0.3", "params_b": 7.2, "family": "Mistral"},
    {"name": "Qwen2.5-7B-Instruct", "params_b": 7.6, "family": "Qwen2.5"},
    {"name": "Llama-3.1-8B-Instruct", "params_b": 8.0, "family": "Llama 3.1"},
    {"name": "Gemma-2-9B-it", "params_b": 9.2, "family": "Gemma 2"},
    {"name": "Qwen2.5-14B-Instruct", "params_b": 14.7, "family": "Qwen2.5"},
    {"name": "Phi-4-14B", "params_b": 14.7, "family": "Phi-4"},
    {"name": "Gemma-2-27B-it", "params_b": 27.2, "family": "Gemma 2"},
    {"name": "Qwen2.5-32B-Instruct", "params_b": 32.5, "family": "Qwen2.5"},
    {"name": "Llama-3.3-70B-Instruct", "params_b": 70.6, "family": "Llama 3.3"},
    {"name": "DeepSeek-R1-Distill-Llama-70B", "params_b": 70.6, "family": "DeepSeek R1"},
]

# Order from highest quality/largest footprint to smallest.
_QUANT_PREFERENCE = [
    "F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0",
    "Q3_K_M", "Q2_K", "IQ2_XXS", "IQ1_M",
]


def _usable_memory(hardware: dict) -> tuple:
    system = hardware.get("system", {})
    total = float(system.get("total_gb", 0.0))
    available = float(system.get("available_gb", total))
    for gpu in hardware.get("gpus", []):
        if gpu.get("integrated"):
            continue
        total += float(gpu.get("vram_total_gb", 0.0))
        available += float(gpu.get("vram_free_gb", gpu.get("vram_total_gb", 0.0)))
    return total, available


def best_fitting_quant(params_b: float, available_memory_gb: float, kv_cache_gb: float = 0.0):
    for quant in _QUANT_PREFERENCE:
        if quant not in QUANTIZATION_ORDER:
            continue
        if estimate_footprint_gb(params_b, quant) + kv_cache_gb <= available_memory_gb:
            return quant
    return None


def advise_models(
    hardware: dict | None = None,
    *,
    bandwidth_gbps: float | None = None,
    target_tps: float = 20.0,
    memory_budget_gb: float | None = None,
    catalog: list | None = None,
    efficiency: float = DEFAULT_EFFICIENCY,
) -> dict:
    hw = hardware if hardware is not None else inspect_hardware()
    measured = bandwidth_gbps is not None
    bw = float(bandwidth_gbps) if measured else benchmark_streaming_bandwidth()
    total_mem, available_mem = _usable_memory(hw)
    budget = float(memory_budget_gb) if memory_budget_gb is not None else available_mem
    models = catalog if catalog is not None else MODEL_CATALOG

    recommendations = []
    for model in models:
        params_b = float(model["params_b"])
        quant = best_fitting_quant(params_b, budget)
        if quant is None:
            recommendations.append(
                {
                    "model": model["name"],
                    "params_b": params_b,
                    "fits": False,
                    "quantization": None,
                    "weight_footprint_gb": estimate_footprint_gb(params_b, "Q4_K_M"),
                    "estimated_tokens_per_sec": 0.0,
                    "meets_target_tps": False,
                    "note": "No supported quantization fits in available memory",
                }
            )
            continue

        analysis = analyze_model(
            params_b,
            quantization=quant,
            memory_budget_gb=budget,
            total_memory_gb=total_mem,
            bandwidth_gbps=bw,
            target_tps=target_tps,
            efficiency=efficiency,
        )
        recommendations.append(
            {
                "model": model["name"],
                "family": model.get("family", ""),
                "params_b": params_b,
                "fits": True,
                "quantization": quant,
                "weight_footprint_gb": analysis["weight_footprint_gb"],
                "estimated_tokens_per_sec": analysis["estimated_tokens_per_sec"],
                "theoretical_max_tps": analysis["theoretical_max_tps"],
                "meets_target_tps": analysis["target_met"],
                "note": "Estimated via memory-bandwidth roofline",
            }
        )

    fitting = sorted(
        [r for r in recommendations if r["fits"]],
        key=lambda r: (-r["params_b"], -r["estimated_tokens_per_sec"]),
    )
    non_fitting = sorted(
        [r for r in recommendations if not r["fits"]],
        key=lambda r: r["params_b"],
    )

    return {
        "hardware": {
            "cpu": hw.get("cpu", {}).get("name", "Unknown"),
            "system_ram_total_gb": hw.get("system", {}).get("total_gb", 0.0),
            "system_ram_available_gb": hw.get("system", {}).get("available_gb", 0.0),
            "usable_total_memory_gb": round(total_mem, 2),
            "usable_available_memory_gb": round(available_mem, 2),
            "analysis_memory_budget_gb": round(budget, 2),
            "measured_bandwidth_gbps": bw,
            "bandwidth_source": "measured" if measured else "measured_now",
        },
        "target_tps": target_tps,
        "efficiency": efficiency,
        "max_model_that_fits": fitting[0]["model"] if fitting else None,
        "largest_meeting_target": next(
            (r["model"] for r in fitting if r["meets_target_tps"]), None
        ),
        "fitting_models": fitting,
        "non_fitting_models": non_fitting,
    }
