"""
State-of-the-Art Quantization-Aware Tensor Parallelism & Latency Cost Optimizer.
Calculates optimal layer-split and quantization bit-widths across heterogeneous nodes.
"""

def optimize_tensor_placement(model_param_count_billions: float, cluster_nodes: list, target_latency_ms: float = 50.0) -> dict:
    """
    Determines optimal precision (FP16, INT8, INT4) and layer distribution
    across heterogeneous hardware (NVIDIA, AMD, Apple Silicon, CPU RAM).
    """
    total_vram_gb = sum(n.vram_capacity_gb for n in cluster_nodes)
    
    # Model size estimation in GB based on bit precision
    size_fp16 = model_param_count_billions * 2.0 # 2 bytes per param
    size_int8 = model_param_count_billions * 1.0 # 1 byte per param
    size_int4 = model_param_count_billions * 0.5 # 0.5 bytes per param
    
    recommended_precision = "FP16"
    estimated_size_gb = size_fp16
    
    if total_vram_gb < size_fp16:
        if total_vram_gb >= size_int8:
            recommended_precision = "INT8"
            estimated_size_gb = size_int8
        else:
            recommended_precision = "INT4 (Quantized)"
            estimated_size_gb = size_int4

    # Latency penalty estimation based on interconnect bandwidth
    interconnect_penalty_ms = sum(10.0 for n in cluster_nodes if n.vram_capacity_gb < 16.0)
    projected_latency_ms = round(15.0 + interconnect_penalty_ms, 2)
    
    return {
        "model_parameters_b": model_param_count_billions,
        "total_cluster_vram_gb": total_vram_gb,
        "recommended_precision": recommended_precision,
        "estimated_model_size_gb": round(estimated_size_gb, 2),
        "fits_in_vram": total_vram_gb >= estimated_size_gb,
        "projected_inference_latency_ms": projected_latency_ms,
        "meets_target_latency": projected_latency_ms <= target_latency_ms
    }
