"""
Standalone on-device 70B feasibility analysis.

The previous implementation fabricated a "Neural Delta Pruned" 4.2 GB 70B
model and multiplied fake bandwidth numbers until it hit the target.  No such
pruning technique exists in this tool, so this module now reports the honest
roofline result for the real hardware.
"""

from __future__ import annotations

from vram_pooler.accelerator import realistic_hardware_acceleration


class Standalone70BAccelerator:
    def __init__(self, model_params_b: float = 70.0):
        self.model = f"{model_params_b:g}B dense model (llama.cpp/Ollama GGUF)"
        self.model_params_b = model_params_b

    def run_standalone_inference(self, target_tps: float = 100.0, quantization: str = "Q4_K_M") -> dict:
        analysis = realistic_hardware_acceleration(
            model_params_b=self.model_params_b,
            target_tps=target_tps,
            quantization=quantization,
        )
        return {
            "mode": "Standalone on-device roofline analysis (offline)",
            "model": self.model,
            "quantization": analysis["selected_quantization"],
            "weight_footprint_gb": analysis["model_footprint_gb"],
            "measured_bandwidth_gbps": analysis["measured_bandwidth_gbps"],
            "estimated_tokens_per_sec": analysis["projected_tokens_per_sec"],
            "theoretical_max_tokens_per_sec": analysis["theoretical_max_tokens_per_sec"],
            "target_tps": target_tps,
            "target_met": analysis["target_100_tps_met"],
            "fits_in_memory": analysis["fits_in_memory"],
            "blockers": analysis["blockers"],
            "status": (
                "Target reachable on this hardware"
                if analysis["target_100_tps_met"]
                else "Target NOT reachable on this hardware"
            ),
        }
