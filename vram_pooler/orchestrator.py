"""
System memory / VRAM orchestration helpers built on real measurements.
"""

from __future__ import annotations

import array
import platform
import time

try:  # optional dependency
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - optional
    np = None


def _median(values):
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def benchmark_bandwidth(sample_mb: int = 128, runs: int = 3) -> float:
    """
    Measure sustained memory copy bandwidth in GB/s.

    Each copy streams the buffer once for reading and once for writing, so the
    reported figure counts both directions (read + write bytes / elapsed time).
    The benchmark takes the median of several runs.
    """
    if sample_mb <= 0:
        return 0.0
    n_bytes = int(sample_mb) * 1024 * 1024

    if np is not None:
        n_floats = n_bytes // 8
        src = np.ones(n_floats, dtype=np.float64)
        dst = np.empty_like(src)
        # Warm-up to fault pages in before timing.
        np.copyto(dst, src)
        samples = []
        for _ in range(max(1, runs)):
            t0 = time.perf_counter()
            np.copyto(dst, src)
            elapsed = time.perf_counter() - t0
            if elapsed > 0:
                samples.append((n_bytes * 2 / (1024 ** 3)) / elapsed)
        del src, dst
        return round(float(_median(samples)), 2) if samples else 0.0

    # Stdlib fallback: array slice copy (C-speed memcpy).
    n_floats = n_bytes // 4
    src = array.array("f", [1.0]) * n_floats
    dst = array.array("f", [0.0]) * n_floats
    dst[:] = src  # warm-up
    samples = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        dst[:] = src
        elapsed = time.perf_counter() - t0
        if elapsed > 0:
            samples.append((n_bytes * 2 / (1024 ** 3)) / elapsed)
    return round(float(_median(samples)), 2) if samples else 0.0


def benchmark_streaming_bandwidth(
    sample_mb: int = 128, runs: int = 5, threads: int | None = None
) -> float:
    """
    Measure sustained multi-threaded read+FMA streaming bandwidth in GB/s, the
    right proxy for LLM decode GEMV kernels.

    A plain memcpy benchmark counts writes too and understates the read-heavy
    pattern of token generation.  This runs large float32 dot products on one
    independent buffer per worker (so buffers do not share L3 cache), matching
    how CPU inference streams weights across several threads.

    Calibration against four real Ollama models on the reference laptop
    (135M F16, 0.5B Q4_K_M, 1B Q8_0, 3B Q4_K_M): effective model bandwidth was
    23.3-28.0 GB/s and this benchmark measured ~26-27 GB/s, predicting decode
    speed within roughly 10% at DEFAULT_EFFICIENCY = 0.95.

    Without NumPy it falls back to the copy benchmark.
    """
    if np is None:
        return round(benchmark_bandwidth(sample_mb=sample_mb, runs=runs) * 1.2, 2)
    if sample_mb <= 0:
        return 0.0
    import os
    from concurrent.futures import ThreadPoolExecutor

    workers = int(threads or min(4, os.cpu_count() or 1))
    workers = max(1, workers)
    n_floats = int(sample_mb) * 1024 * 1024 // 4  # float32 elements per buffer
    buffers = [np.ones(n_floats, dtype=np.float32) for _ in range(workers)]

    def _dot(buf) -> float:
        t0 = time.perf_counter()
        _ = float(np.dot(buf, buf))
        return time.perf_counter() - t0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Warm-up
        list(pool.map(_dot, buffers))
        samples = []
        for _ in range(max(1, runs)):
            t0 = time.perf_counter()
            list(pool.map(_dot, buffers))
            elapsed = time.perf_counter() - t0
            if elapsed > 0:
                bytes_read = workers * n_floats * 4
                samples.append((bytes_read / (1024 ** 3)) / elapsed)
    del buffers
    return round(float(_median(samples)), 2) if samples else 0.0


def _usable_memory(hardware_info: dict) -> tuple:
    """Return (usable_total_gb, usable_available_gb) without double-counting shared RAM."""
    system = hardware_info.get("system", {})
    total = float(system.get("total_gb", 0.0))
    available = float(system.get("available_gb", total))
    for gpu in hardware_info.get("gpus", []):
        if gpu.get("integrated"):
            continue  # integrated GPU memory is shared with system RAM
        total += float(gpu.get("vram_total_gb", 0.0))
        available += float(gpu.get("vram_free_gb", gpu.get("vram_total_gb", 0.0)))
    return total, available


def recommend_layers(model_size_gb: float, hardware_info: dict) -> dict:
    """Recommend a placement strategy for a model of `model_size_gb` GiB."""
    total_memory, available_memory = _usable_memory(hardware_info)
    discrete_vram = total_memory - float(hardware_info.get("system", {}).get("total_gb", 0.0))

    recommendations = {
        "model_size_gb": round(float(model_size_gb), 2),
        "total_vram_gb": round(discrete_vram, 2),
        "system_available_gb": hardware_info.get("system", {}).get("available_gb", 0),
        "usable_memory_gb": round(available_memory, 2),
        "strategy": "",
        "gpu_layers_pct": 0,
        "cpu_offload": True,
        "fits_in_memory": False,
    }

    if model_size_gb > total_memory:
        recommendations["strategy"] = (
            f"Impossible: model ({round(model_size_gb, 2)} GiB) exceeds total usable "
            f"memory ({round(total_memory, 2)} GiB); requires more RAM/VRAM or "
            "smaller quantization."
        )
        return recommendations

    recommendations["fits_in_memory"] = True

    available_warning = ""
    if model_size_gb > available_memory:
        available_warning = (
            f" WARNING: only {round(available_memory, 2)} GiB is currently available; "
            f"close other applications or add memory before loading {round(model_size_gb, 2)} GiB."
        )

    if discrete_vram >= model_size_gb:
        recommendations["strategy"] = "Full discrete VRAM offload (best performance)" + available_warning
        recommendations["gpu_layers_pct"] = 100
        recommendations["cpu_offload"] = False
    elif discrete_vram > 0 and total_memory >= model_size_gb:
        pct = int(min(99, max(1, (discrete_vram / model_size_gb) * 100)))
        recommendations["strategy"] = (
            f"Hybrid split: ~{pct}% on discrete GPU VRAM, remainder in system RAM "
            "(CPU offload; slower than full GPU)." + available_warning
        )
        recommendations["gpu_layers_pct"] = pct
        recommendations["cpu_offload"] = True
    else:
        recommendations["strategy"] = (
            "CPU / system RAM only (no usable discrete VRAM; low throughput, "
            "memory-bandwidth bound)." + available_warning
        )
        recommendations["gpu_layers_pct"] = 0
        recommendations["cpu_offload"] = True

    return recommendations
