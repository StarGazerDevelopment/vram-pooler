"""
Honest local inference estimator.

There is no way to make an arbitrary model run faster than the memory
bandwidth allows.  This module estimates real throughput from detected
hardware and a measured memory bandwidth benchmark, and reports clearly when
the requested target is not achievable.
"""

from __future__ import annotations

import re

from vram_pooler.accelerator import realistic_hardware_acceleration

_PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB]\b")


def parse_params_b(model_name: str, default: float = 8.0) -> float:
    """Extract parameter count in billions from a model name like 'Llama-3-8B'."""
    match = _PARAM_RE.search(model_name or "")
    if match:
        return float(match.group(1))
    return default


def optimize_real_local_inference(
    target_model: str = "Llama-3-8B-Instruct",
    target_tps: float = 100.0,
    quantization: str = "Q4_K_M",
) -> dict:
    params_b = parse_params_b(target_model)
    analysis = realistic_hardware_acceleration(
        model_params_b=params_b,
        target_tps=target_tps,
        quantization=quantization,
    )
    return {
        "model": target_model,
        "model_params_b": params_b,
        "quantization": analysis["selected_quantization"],
        "model_size_gb": analysis["model_footprint_gb"],
        "measured_bandwidth_gbps": analysis["measured_bandwidth_gbps"],
        "real_achieved_tokens_per_sec_estimate": analysis["projected_tokens_per_sec"],
        "theoretical_max_tokens_per_sec": analysis["theoretical_max_tokens_per_sec"],
        "target_tps": target_tps,
        "target_100_tps_met": analysis["target_100_tps_met"],
        "fits_in_memory": analysis["fits_in_memory"],
        "blockers": analysis["blockers"],
        "status": (
            "Target met by roofline estimate"
            if analysis["target_100_tps_met"]
            else "Target NOT achievable on detected hardware"
        ),
    }
