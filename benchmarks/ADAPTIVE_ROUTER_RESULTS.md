# Adaptive Self-Speculation Router — Measured End-to-End Results

Real measurements through the full proxy stack (`spec-router-bench`): one
baseline `llama-server` + one `ngram-simple` `llama-server`, both serving
`llama3.2:3b` Q4_K_M (1.88 GB), CPU x64 llama.cpp build `b13559`, 4 threads,
context 2048, `n_predict=128`, temperature 0, seed 42, 2 runs each.

| Prompt type | Route chosen | Median decode tok/s | Draft acceptance |
|---|---|---:|---:|
| Prose (explain bandwidth) | baseline | 13.879 | 0.0 |
| Code (Fibonacci function) | ngram-spec | 13.341 | 0.333 |
| Repetitive (haiku x3) | ngram-spec | 26.731 | 1.0 |

Compared with single-server numbers measured earlier:

| Workload | Baseline only | Ngram-spec only | Adaptive router |
|---|---:|---:|---:|
| Prose | 13.9–14.1 | 12.2 | **13.88** (route: baseline) |
| Code | 13.6–13.8 | 13.8 | 13.34 (route: ngram-spec) |
| Repetitive | 13.7–14.0 | 26.8–27.8 | **26.73** (route: ngram-spec) |

## Interpretation

- The adaptive router preserves the ~2x speedup on repetitive output
  (26.73 vs ~13.9 tok/s) while keeping prose at baseline speed (13.88 vs 12.2
  if ngram speculation were always on).
- Code prompts are classified as ngram-spec; here that measured slightly below
  baseline (13.34 vs ~13.7), showing the keyword classifier is imperfect and
  acceptance-rate feedback is the natural next improvement.
- Costs: the router runs two llama-server copies of the target model (~2x
  memory) and adds one local HTTP hop per request.

## Reproduce

```bash
python -m vram_pooler.cli spec-router-bench \
  --model C:/Users/<user>/.ollama/models/blobs/<llama3.2-3b-blob> \
  --reps 2 --num-predict 128 --threads 4 \
  --output benchmarks/router_results.json
```
