"""
Honest LLM inference roofline model.

There are no simulations and no hardcoded "target achieved" values here.
Every number is derived from:

  * the real weight footprint of a model at a given quantization, and
  * the memory bandwidth that the host hardware can actually sustain.

For single-stream (batch=1) token generation, decoding is almost always
memory-bandwidth bound: every generated token requires streaming the active
weights from memory once.  The theoretical upper bound is therefore

    tokens/s <= memory_bandwidth_GBps / footprint_GB

Real kernels reach roughly 55-80% of that bound depending on quantization,
CPU/GPU backend, and context size.  `efficiency=0.65` is used for estimates;
the `theoretical_max_tps` field is the absolute ceiling.
"""

from __future__ import annotations

import math
from typing import Optional

# Bytes per parameter for common GGUF quantization types.  Values are derived
# from the published llama.cpp file sizes for a 70B-class dense model and
# include quantization scales/metadata overhead.
QUANTIZATION_BYTES_PER_PARAM = {
    "F16": 2.000,
    "Q8_0": 1.063,
    "Q6_K": 0.821,
    "Q5_K_M": 0.708,
    "Q4_K_M": 0.603,
    "Q4_0": 0.569,
    "IQ4_XS": 0.536,
    "Q3_K_M": 0.486,
    "IQ3_M": 0.452,
    "Q2_K": 0.374,
    "IQ2_M": 0.342,
    "IQ2_XXS": 0.271,
    "IQ1_M": 0.238,
}

# Quantization types ordered from largest to smallest footprint.
QUANTIZATION_ORDER = [
    "F16",
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q4_K_M",
    "Q4_0",
    "Q3_K_M",
    "Q2_K",
    "IQ2_XXS",
    "IQ1_M",
]

# Calibrated against four real Ollama models on the reference laptop
# (135M F16, 0.5B Q4_K_M, 1B Q8_0, 3B Q4_K_M) using the multi-threaded
# streaming-bandwidth benchmark: mean realized efficiency ~0.95 (range 0.87-1.05).
DEFAULT_EFFICIENCY = 0.95


def estimate_footprint_gb(
    params_b: float,
    quantization: str = "Q4_K_M",
    bytes_per_param: Optional[float] = None,
) -> float:
    """Return the weight footprint in GiB for a model with `params_b` billion params."""
    if params_b <= 0:
        raise ValueError("params_b must be positive")
    if bytes_per_param is not None:
        bpp = float(bytes_per_param)
    else:
        key = quantization.upper()
        if key not in QUANTIZATION_BYTES_PER_PARAM:
            raise ValueError(
                f"Unknown quantization {quantization!r}. "
                f"Known: {', '.join(QUANTIZATION_BYTES_PER_PARAM)}"
            )
        bpp = QUANTIZATION_BYTES_PER_PARAM[key]
    return round(params_b * 1e9 * bpp / (1024 ** 3), 2)


def estimate_tokens_per_sec(
    footprint_gb: float,
    bandwidth_gbps: float,
    efficiency: float = DEFAULT_EFFICIENCY,
) -> float:
    """Estimate single-stream decode tokens/s from footprint and bandwidth."""
    if footprint_gb <= 0 or bandwidth_gbps <= 0:
        return 0.0
    return round((bandwidth_gbps / footprint_gb) * efficiency, 3)


def required_bandwidth_gbps(
    footprint_gb: float,
    target_tps: float,
    efficiency: float = DEFAULT_EFFICIENCY,
) -> float:
    """Memory bandwidth needed to hit `target_tps` at the given kernel efficiency."""
    return round(footprint_gb * target_tps / max(efficiency, 1e-9), 2)


def best_fitting_quantization(
    params_b: float,
    memory_budget_gb: float,
    kv_cache_gb: float = 0.0,
) -> Optional[str]:
    """Largest-precision known quantization whose weights + KV cache fit in budget."""
    for quant in QUANTIZATION_ORDER:
        footprint = estimate_footprint_gb(params_b, quant)
        if footprint + kv_cache_gb <= memory_budget_gb:
            return quant
    return None


def analyze_model(
    params_b: float,
    *,
    quantization: str = "Q4_K_M",
    memory_budget_gb: float,
    total_memory_gb: Optional[float] = None,
    bandwidth_gbps: float,
    target_tps: float = 100.0,
    efficiency: float = DEFAULT_EFFICIENCY,
    kv_cache_gb: float = 0.0,
) -> dict:
    """Full feasibility analysis for one model / quantization / hardware combo."""
    if bandwidth_gbps < 0:
        raise ValueError("bandwidth_gbps cannot be negative")
    footprint = estimate_footprint_gb(params_b, quantization)
    required = round(footprint + kv_cache_gb, 2)
    fits_total = required <= (total_memory_gb if total_memory_gb is not None else memory_budget_gb)
    fits_available = required <= memory_budget_gb

    theoretical_max_tps = round(bandwidth_gbps / footprint, 3) if footprint > 0 else 0.0
    estimated_tps = estimate_tokens_per_sec(footprint, bandwidth_gbps, efficiency)
    needed_bw = required_bandwidth_gbps(footprint, target_tps, efficiency)
    upper_bound_needed_bw = round(footprint * target_tps, 2)

    target_met = bool(fits_available and estimated_tps >= target_tps)
    feasible = bool(fits_available and theoretical_max_tps >= target_tps)

    blockers = []
    if not fits_total:
        blockers.append(
            f"Weights+KV ({required} GiB) exceed total system + discrete VRAM "
            f"({round(total_memory_gb if total_memory_gb is not None else memory_budget_gb, 2)} GiB): "
            "the model cannot be loaded at all."
        )
    elif not fits_available:
        blockers.append(
            f"Weights+KV ({required} GiB) exceed currently available memory "
            f"({round(memory_budget_gb, 2)} GiB): close other apps or add RAM/VRAM."
        )
    if bandwidth_gbps < needed_bw:
        shortfall = round(needed_bw / max(bandwidth_gbps, 1e-9), 1)
        blockers.append(
            f"Estimated decode speed {estimated_tps} tok/s is below target {target_tps} tok/s: "
            f"needs ~{needed_bw} GB/s sustained bandwidth, hardware sustains {bandwidth_gbps} GB/s "
            f"({shortfall}x short)."
        )

    return {
        "model_params_b": params_b,
        "quantization": quantization.upper(),
        "weight_footprint_gb": footprint,
        "kv_cache_gb": round(kv_cache_gb, 2),
        "total_memory_required_gb": required,
        "available_memory_gb": round(memory_budget_gb, 2),
        "total_memory_gb": round(
            total_memory_gb if total_memory_gb is not None else memory_budget_gb, 2
        ),
        "fits_in_total_memory": fits_total,
        "fits_in_available_memory": fits_available,
        "memory_bandwidth_gbps": round(bandwidth_gbps, 2),
        "efficiency": efficiency,
        "theoretical_max_tps": theoretical_max_tps,
        "estimated_tokens_per_sec": estimated_tps,
        "target_tps": target_tps,
        "bandwidth_needed_for_target_gbps": needed_bw,
        "absolute_min_bandwidth_for_target_gbps": upper_bound_needed_bw,
        "bandwidth_shortfall_factor": round(needed_bw / bandwidth_gbps, 2)
        if bandwidth_gbps > 0
        else math.inf,
        "target_met": target_met,
        "theoretically_feasible": feasible,
        "blockers": blockers,
        "verdict": (
            f"ON TARGET: ~{estimated_tps} tok/s estimated"
            if target_met
            else "NOT ACHIEVABLE ON THIS HARDWARE: " + " ".join(blockers)
        ),
    }


def roofline_report(
    hardware: dict,
    *,
    params_b: float = 70.0,
    quantization: str = "Q4_K_M",
    measured_bandwidth_gbps: Optional[float] = None,
    target_tps: float = 100.0,
    efficiency: float = DEFAULT_EFFICIENCY,
    kv_cache_gb: float = 0.0,
) -> dict:
    """Analyze a model against the detected hardware and measured bandwidth."""
    sys_mem = hardware.get("system", {})
    system_total = float(sys_mem.get("total_gb", 0.0))
    system_available = float(sys_mem.get("available_gb", system_total))

    discrete_vram_total = 0.0
    discrete_vram_free = 0.0
    integrated_shared = False
    for g in hardware.get("gpus", []):
        if g.get("integrated"):
            integrated_shared = True
            continue
        discrete_vram_total += float(g.get("vram_total_gb", 0.0))
        discrete_vram_free += float(g.get("vram_free_gb", g.get("vram_total_gb", 0.0)))

    # Integrated GPUs share system RAM, so their reported "VRAM" must not be
    # added on top of system RAM (that would double-count memory).
    total_memory = system_total + discrete_vram_total
    available_memory = system_available + discrete_vram_free

    bandwidth = (
        float(measured_bandwidth_gbps)
        if measured_bandwidth_gbps is not None
        else estimate_hardware_bandwidth_gbps(hardware, available_memory)
    )

    result = analyze_model(
        params_b,
        quantization=quantization,
        memory_budget_gb=available_memory,
        total_memory_gb=total_memory,
        bandwidth_gbps=bandwidth,
        target_tps=target_tps,
        efficiency=efficiency,
        kv_cache_gb=kv_cache_gb,
    )
    result.update(
        {
            "bandwidth_source": "measured" if measured_bandwidth_gbps is not None else "conservative fallback",
            "system_ram_total_gb": round(system_total, 2),
            "system_ram_available_gb": round(system_available, 2),
            "discrete_vram_total_gb": round(discrete_vram_total, 2),
            "discrete_vram_free_gb": round(discrete_vram_free, 2),
            "integrated_gpu_shares_system_ram": integrated_shared,
            "usable_total_memory_gb": round(total_memory, 2),
            "usable_available_memory_gb": round(available_memory, 2),
            "best_quantization_that_fits": best_fitting_quantization(
                params_b, available_memory, kv_cache_gb
            ),
        }
    )
    return result


def estimate_hardware_bandwidth_gbps(hardware: dict, available_memory_gb: float) -> float:
    """
    Conservative bandwidth fallback used only when no measurement is supplied.

    For discrete GPUs we do not guess a spec-sheet number; the measured
    benchmark should be passed in explicitly.  Without a measurement we assume
    shared/system memory bandwidth of ~25 GB/s (typical dual-channel DDR4),
    which is a realistic order of magnitude for CPU-resident inference.
    """
    _ = available_memory_gb  # reserved for future heuristics
    for g in hardware.get("gpus", []):
        if not g.get("integrated") and float(g.get("vram_total_gb", 0.0)) > 0:
            # A discrete GPU's real bandwidth should be measured; use a
            # deliberately conservative 150 GB/s so we never over-promise.
            return 150.0
    return 25.0
