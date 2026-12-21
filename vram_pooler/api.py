"""
FastAPI REST Server for hardware inspection, cluster planning and roofline analysis.
"""

from fastapi import FastAPI
from pydantic import BaseModel

from vram_pooler.cluster import VRAMClusterNode, VRAMClusterOrchestrator
from vram_pooler.detector import inspect_hardware
from vram_pooler.optimizer import optimize_tensor_placement
from vram_pooler.orchestrator import benchmark_streaming_bandwidth
from vram_pooler.roofline import roofline_report

app = FastAPI(
    title="Universal VRAM Pooler & AI Memory Orchestrator API",
    version="3.0.0",
    description="Hardware inspection, memory-bandwidth roofline analysis and cluster planning.",
)


class ClusterRequest(BaseModel):
    model_size_gb: float
    nodes: list


class RooflineRequest(BaseModel):
    params_b: float = 70.0
    quantization: str = "Q4_K_M"
    target_tps: float = 100.0
    kv_cache_gb: float = 0.0
    measure_bandwidth: bool = True


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "vram-pooler-engine"}


@app.get("/hardware")
def get_hardware_info():
    return inspect_hardware()


@app.post("/roofline")
def analyze_roofline(req: RooflineRequest):
    hw = inspect_hardware()
    bw = benchmark_streaming_bandwidth() if req.measure_bandwidth else None
    return roofline_report(
        hw,
        params_b=req.params_b,
        quantization=req.quantization,
        measured_bandwidth_gbps=bw,
        target_tps=req.target_tps,
        kv_cache_gb=req.kv_cache_gb,
    )


@app.post("/cluster/optimize")
def optimize_cluster(req: ClusterRequest):
    orch = VRAMClusterOrchestrator()
    node_objs = []
    for n in req.nodes:
        node = VRAMClusterNode(
            n["node_id"], n["host"], n.get("port", 8990), n["vram_capacity_gb"]
        )
        orch.register_node(node)
        node_objs.append(node)

    plan = orch.distribute_tensor(req.model_size_gb)
    opt = optimize_tensor_placement(req.model_size_gb / 2.0, node_objs)

    return {"sharding_plan": plan, "optimization": opt}
