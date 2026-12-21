# Measured Results — Reference Laptop

These are real measurements collected with `vram-pooler` against a local Ollama
0.40.25 server. No numbers in this file are simulated or extrapolated.

## Test Hardware

- CPU: AMD Ryzen 5 7530U with Radeon Graphics (6 physical cores, 12 logical threads)
- RAM: 13.86 GB total
- GPU: AMD Radeon integrated graphics, 2 GB shared (not discrete VRAM)
- OS: Windows

## Decode Speed Across Real Models

| Model | Parameters | Quantization | Ollama size (GB) | Runs | Median tok/s | Mean tok/s | Min | Max | Stdev |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| smollm2:135m | 134.5M | F16 | 0.25 | 5 | 98.25 | 95.51 | 88.42 | 98.62 | 3.98 |
| qwen2.5:0.5b | 494.0M | Q4_K_M | 0.37 | 5 | 63.01 | 62.52 | 60.82 | 63.71 | 1.15 |
| llama3.2:1b | 1.2B | Q8_0 | 1.23 | 5 | 22.78 | 22.56 | 21.63 | 23.21 | 0.58 |
| llama3.2:3b | 3.2B | Q4_K_M | 1.88 | 3 | 13.82 | 13.81 | 13.63 | 13.97 | 0.14 |

All runs used `num_predict=64` and `num_ctx=2048`.

## Derived Effective Model Bandwidth

Effective bandwidth = model file size × median decode tok/s.

| Model | Effective bandwidth (GB/s) |
|---|---:|
| smollm2:135m | 24.6 |
| qwen2.5:0.5b | 23.3 |
| llama3.2:1b | 28.0 |
| llama3.2:3b | 26.0 |

The effective rate is roughly constant (23–28 GB/s) regardless of model size,
which confirms single-stream CPU decode is memory-bandwidth bound on this
machine.

## Memory Bandwidth Microbenchmarks

| Benchmark | Result |
|---|---:|
| Copy (read+write, NumPy) | 17.7–22.2 GB/s (varies with system load) |
| Single-buffer dot (1 thread) | 16.5–20.5 GB/s |
| Multi-buffer dot (4 threads, 128 MB each) | 25.4–27.1 GB/s |
| Multi-buffer dot (4 threads, 256 MB each, standalone test) | 26.8 GB/s |

The multi-threaded streaming benchmark matches the effective model bandwidth
(23–28 GB/s), so it is the better predictor for decode speed. With
`DEFAULT_EFFICIENCY = 0.95`, the roofline predicts all four measured models
within roughly 10%.

## Thread Sweep (llama3.2:3b)

| Setting | Decode tok/s |
|---|---:|
| Auto / default | 15.10 |
| num_thread=2 | 10.97 |
| num_thread=3 | 13.88 |
| num_thread=4 | 14.56 |
| num_thread=6 | 14.55 |
| num_thread=9 | 12.46 |
| num_thread=12 (earlier run) | 11.14 |

Ollama's auto-thread default was already optimal here; forcing all logical
threads or too few threads reduces throughput.

## Thread Sweep (qwen2.5:0.5b)

| Setting | Decode tok/s |
|---|---:|
| Auto / default | 61.75 |
| num_thread=2 | 42.23 |
| num_thread=4 | 54.63 |
| num_thread=6 | 59.10 |
| num_thread=9 | 52.07 |

The optimal thread count depends on model size; the `tune` command measures it
instead of assuming.

## Context Length Sweep (llama3.2:3b, num_thread=4)

| num_ctx | Decode tok/s (median of 2) |
|---:|---:|
| 512 | 14.96 |
| 2048 | 14.81 |
| 8192 | 14.20 |

Context length has only a small (~5%) effect on decode speed at these sizes.

## Adaptive Router

Because memory-bandwidth-bound inference gets exponentially faster with smaller
models, `vram_pooler.router.AdaptiveModelRouter` routes simple prompts to
`smollm2:135m` (~98 tok/s) and code/math/reasoning/long prompts to
`llama3.2:3b` (~14 tok/s). Prompt classification is a reproducible heuristic,
and the route decision is returned for inspection.

## Reproduce

```bash
python -m vram_pooler.cli ollama-suite --model smollm2:135m --reps 5 --num-predict 64
python -m vram_pooler.cli ollama-suite --model qwen2.5:0.5b --reps 5 --num-predict 64
python -m vram_pooler.cli ollama-suite --model llama3.2:1b --reps 5 --num-predict 64
python -m vram_pooler.cli ollama-suite --model llama3.2:3b --reps 3 --num-predict 64
python -m vram_pooler.cli tune --model llama3.2:3b --reps 2 --num-predict 48
python -m vram_pooler.cli bench
```
