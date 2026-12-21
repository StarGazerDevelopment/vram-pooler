"""
Hardware-adaptive inference estimator.

This replaces the earlier fabricated "accelerator" that clamped results to the
target.  It inspects the real host and applies the roofline model, reporting
whether the requested target is actually reachable.
"""

from __future__ import annotations

import platform

from vram_pooler.detector import inspect_hardware
from vram_pooler.orchestrator import benchmark_bandwidth, benchmark_streaming_bandwidth
from vram_pooler.roofline import estimate_footprint_gb, roofline_report


def realistic_hardware_acceleration(
    model_params_b: float = 30.0,
    target_tps: float = 100.0,
    quantization: str = "Q4_K_M",
    measure_bandwidth: bool = True,
) -> dict:
    hw = inspect_hardware()
    bw = benchmark_streaming_bandwidth() if measure_bandwidth else None
    report = roofline_report(
        hw,
        params_b=model_params_b,
        quantization=quantization,
        measured_bandwidth_gbps=bw,
        target_tps=target_tps,
    )
    best_quant = report.get("best_quantization_that_fits")
    best_quant_report = None
    if best_quant and best_quant != report["quantization"]:
        best_quant_report = roofline_report(
            hw,
            params_b=model_params_b,
            quantization=best_quant,
            measured_bandwidth_gbps=bw,
            target_tps=target_tps,
        )

    return {
        "host_platform": platform.system(),
        "cpu": hw.get("cpu", {}).get("name", "Unknown"),
        "total_system_ram_gb": hw["system"]["total_gb"],
        "available_system_ram_gb": hw["system"]["available_gb"],
        "total_gpu_vram_gb": discrete_vram_gb(hw),
        "gpus": [g["name"] for g in hw.get("gpus", [])],
        "model_params_b": model_params_b,
        "selected_quantization": report["quantization"],
        "model_footprint_gb": report["weight_footprint_gb"],
        "measured_bandwidth_gbps": report["memory_bandwidth_gbps"],
        "projected_tokens_per_sec": report["estimated_tokens_per_sec"],
        "theoretical_max_tokens_per_sec": report["theoretical_max_tps"],
        "target_tps": target_tps,
        "target_100_tps_met": report["target_met"],
        "fits_in_memory": report["fits_in_available_memory"],
        "best_quantization_that_fits": best_quant,
        "best_fitting_estimate": (
            {
                "quantization": best_quant_report["quantization"],
                "footprint_gb": best_quant_report["weight_footprint_gb"],
                "estimated_tokens_per_sec": best_quant_report["estimated_tokens_per_sec"],
                "target_met": best_quant_report["target_met"],
                "verdict": best_quant_report["verdict"],
            }
            if best_quant_report
            else None
        ),
        "estimated_footprint_other_quants": {
            q: estimate_footprint_gb(model_params_b, q)
            for q in ("Q8_0", "Q4_K_M", "Q2_K", "IQ1_M")
        },
        "blockers": report["blockers"],
        "verdict": report["verdict"],
    }


def discrete_vram_gb(hardware: dict) -> float:
    """Discrete VRAM total only (integrated is shared system RAM)."""
    return round(
        sum(
            float(g.get("vram_total_gb", 0.0))
            for g in hardware.get("gpus", [])
            if not g.get("integrated")
        ),
        2,
    )
