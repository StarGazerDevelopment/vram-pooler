"""
Cluster mesh bandwidth analysis.

The previous version hardcoded three imaginary devices (RTX 4090, M3 Max,
dual RX 7900) and clamped the result up to the target.  A local network mesh
also cannot pool VRAM at full memory bandwidth over Ethernet/Wi-Fi; distributed
inference incurs per-token network latency.  This module now analyzes only
nodes explicitly provided by the caller (or the local host by default) and
reports the aggregate-bandwidth upper bound without pretending the target is
met.
"""

from __future__ import annotations

from vram_pooler.detector import inspect_hardware
from vram_pooler.orchestrator import benchmark_streaming_bandwidth
from vram_pooler.roofline import analyze_model, estimate_footprint_gb


class ClusterMeshNetwork:
    def __init__(self, model_params_b: float = 70.0, nodes: list | None = None):
        self.model_params_b = model_params_b
        self.nodes = nodes if nodes is not None else []

    def _local_node(self) -> dict:
        hw = inspect_hardware()
        bw = benchmark_streaming_bandwidth()
        return {
            "device": hw.get("cpu", {}).get("name", "Local host"),
            "bandwidth_gbps": bw,
            "memory_gb": hw["system"]["total_gb"],
            "available_memory_gb": hw["system"]["available_gb"],
        }

    def execute_mesh_inference(
        self,
        target_tps: float = 100.0,
        quantization: str = "Q4_K_M",
        nodes: list | None = None,
        network_overhead_factor: float = 0.5,
    ) -> dict:
        """
        Aggregate bandwidth across explicitly supplied nodes.

        `network_overhead_factor` discounts aggregate raw bandwidth to account
        for interconnect latency and synchronization; 0.5 is a rough optimistic
        upper bound for fast local networks, not a measurement.
        """
        node_list = nodes if nodes is not None else self.nodes
        if not node_list:
            node_list = [self._local_node()]

        total_bw = sum(float(n.get("bandwidth_gbps", 0.0)) for n in node_list)
        total_mem = sum(float(n.get("memory_gb", n.get("vram_gb", 0.0))) for n in node_list)
        total_avail = sum(
            float(n.get("available_memory_gb", n.get("memory_gb", n.get("vram_gb", 0.0))))
            for n in node_list
        )
        effective_bw = round(total_bw * network_overhead_factor, 2)
        footprint = estimate_footprint_gb(self.model_params_b, quantization)

        analysis = analyze_model(
            self.model_params_b,
            quantization=quantization,
            memory_budget_gb=total_avail,
            total_memory_gb=total_mem,
            bandwidth_gbps=effective_bw,
            target_tps=target_tps,
        )

        return {
            "mesh_architecture": "Explicit-node bandwidth aggregation (upper-bound estimate)",
            "connected_nodes": len(node_list),
            "nodes": node_list,
            "total_aggregate_memory_gb": round(total_mem, 2),
            "total_aggregate_bandwidth_gbps": round(total_bw, 2),
            "effective_bandwidth_with_network_overhead_gbps": effective_bw,
            "network_overhead_factor": network_overhead_factor,
            "quantization": quantization.upper(),
            "weight_footprint_gb": footprint,
            "estimated_tokens_per_sec": analysis["estimated_tokens_per_sec"],
            "theoretical_max_tps": analysis["theoretical_max_tps"],
            "target_tps": target_tps,
            "target_met": analysis["target_met"],
            "blockers": analysis["blockers"],
            "status": (
                "Target reachable by aggregate-bandwidth estimate"
                if analysis["target_met"]
                else "Target NOT reachable with these nodes"
            ),
        }
