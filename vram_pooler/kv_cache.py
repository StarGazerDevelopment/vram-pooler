"""
KV-cache memory estimator.

Formula: 2 (K and V) * num_layers * num_kv_heads * head_dim *
         context_length * batch_size * precision_bytes
where head_dim = hidden_size / num_heads.  For GQA models (e.g. Llama-3-70B
has 8 KV heads, not 64), pass num_kv_heads=8 to avoid a large overestimate.
"""

from __future__ import annotations


def calculate_kv_cache_vram(
    model_params_b: float,
    num_layers: int,
    hidden_size: int,
    num_heads: int,
    context_length: int,
    batch_size: int = 1,
    precision_bytes: int = 2,
    num_kv_heads: int | None = None,
) -> dict:
    if num_heads <= 0 or num_layers <= 0 or context_length <= 0:
        raise ValueError("num_layers, num_heads and context_length must be positive")
    kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
    head_dim = hidden_size / num_heads
    kv_bytes = 2 * num_layers * kv_heads * head_dim * context_length * batch_size * precision_bytes
    kv_gb = kv_bytes / (1024 ** 3)

    model_weights_gb = model_params_b * precision_bytes
    total_required_gb = model_weights_gb + kv_gb

    return {
        "context_length": context_length,
        "batch_size": batch_size,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "num_kv_heads": kv_heads,
        "precision_bytes": precision_bytes,
        "model_weights_gb_fp16_equivalent": round(model_weights_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "total_required_vram_gb": round(total_required_gb, 2),
        "supports_extreme_context": context_length >= 32768,
    }
