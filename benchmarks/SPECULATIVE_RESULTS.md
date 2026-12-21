# Speculative Decoding Experiment — Measured Results

Real measurements on the reference laptop (AMD Ryzen 5 7530U, 13.86 GB RAM,
Windows), using `llama-server` from llama.cpp build `b13559` (CPU x64) against
Ollama's GGUF blobs:

- Target: `llama3.2:3b` Q4_K_M (1.88 GB)
- Optional draft: `llama3.2:1b` Q8_0 (1.23 GB)
- Threads: 4, context: 2048, `n_predict=128`, `temperature=0`, `seed=42`

Every number below is `timings.predicted_per_second` reported by llama.cpp.
Each cell is two runs (run 1 / run 2).

## Throughput (tokens/sec)

| Prompt type | Baseline | Draft model (1B, draft-simple) | N-gram self-speculation |
|---|---:|---:|---:|
| Prose (explain bandwidth) | 13.87 / 14.10 | 6.32 / 6.43 | 12.18 / 12.29 |
| Code (Fibonacci function) | 13.62 / 13.81 | 7.68 / 9.50 | 13.81 / 13.89 |
| Repetitive (haiku repeated 3x) | 14.02 / 13.68 | 9.54 / 9.44 | **27.75 / 26.83** |

## Draft Acceptance

| Prompt type | Draft model accepted / drafted | N-gram accepted / drafted |
|---|---:|---:|
| Prose | 42 / 82 (51%) | 3 / 56 (5%) |
| Code | 48 / 55 (87%) | 17 / 51 (33%) |
| Repetitive | 48 / 57 (84%) | **98 / 98 (100%)** |

## Findings

1. **Draft-model speculation with a 1B draft is slower than baseline on this
   laptop** (6.3–9.5 vs 13.6–14.1 tok/s). The draft model (1.23 GB Q8) is
   nearly as expensive to run as the target (1.88 GB Q4), so drafting overhead
   exceeds the savings even at 51–87% acceptance.
2. **N-gram self-speculation (`ngram-simple`) has no extra model memory** and
   delivers a real **~2x speedup (27.3 vs 13.9 tok/s)** when output repeats
   earlier tokens (98/98 drafts accepted).
3. On general prose, n-gram speculation is ~12% slower (low hit rate);
   on ordinary code it is roughly neutral.
4. The practical tactic is therefore **workload-aware speculation**: enable
   n-gram speculation for repetitive/structured outputs, keep baseline for
   general prose. `vram_pooler.llama_spec` implements the benchmark and server
   launcher so this can be re-measured on any machine.

## Reproduce

```bash
python -m vram_pooler.cli spec-bench \
  --model C:/Users/<user>/.ollama/models/blobs/<llama3.2-3b-blob> \
  --draft-model C:/Users/<user>/.ollama/models/blobs/<llama3.2-1b-blob> \
  --reps 2 --num-predict 128 --threads 4
```
