# Ngram Draft Length (`n_max`) Sweep — Real Measurements

Measured with `spec-sweep` on `llama3.2:3b` Q4_K_M (1.88 GB), llama.cpp CPU
build `b13559`, 4 threads, context 2048, `n_predict=128`, 1 run per prompt per
setting. `ngram-simple` speculation was run alone (baseline was not re-measured
in this sweep; earlier baseline was ~13.9 tok/s prose/repetitive).

| `n_max` | Prose tok/s | Code tok/s | Repetitive tok/s | Prose acceptance |
|---:|---:|---:|---:|---:|
| **4** | **12.510** | **14.048** | 28.255 | 0.054 |
| 8 | 11.932 | 13.714 | **28.270** | 0.054 |
| 16 | 11.285 | 13.510 | 28.023 | 0.054 |
| 32 | 10.538 | 13.351 | 27.305 | 0.054 |

Code acceptance was 0.333 at every setting; repetitive acceptance was 1.000 at
every setting.

## Decision

Sixteen was the old default and is not optimal:

- `n_max=4` keeps essentially the same repetitive speedup (~28.3 tok/s vs
  28.0 at 16) and 100% acceptance.
- It reduces overhead on non-repetitive prompts: prose 12.51 vs 11.29 tok/s
  and code 14.05 vs 13.51 tok/s at `n_max=16`. Lower overhead matters for the
  router's exploration samples and any misrouted request.
- Consequently the default `ngram_draft_max` was changed from 16 to 4 across
  `build_server_args`, `AdaptiveSpecStack`, `benchmark_adaptive_router`, and
  both CLI backends.

## End-to-end verification with the new default

`spec-router-bench` (cold state, 3 reps, n_max default now 4):

| Prompt | Route | Median tok/s | Acceptance |
|---|---|---:|---:|
| Prose | baseline | 13.485 | — |
| Code | ngram-spec → feedback | 14.011 | 0.333 |
| Repetitive | ngram-spec | **27.994** | 1.000 |

Raw JSON: `benchmarks/router_nmax4_results.json`.

Reproduce:

```bash
python -m vram_pooler.cli spec-sweep --model <3b-gguf> \
  --draft-max 4,8,16,32 --reps 1 --num-predict 128 --threads 4 \
  --output benchmarks/ngram_draft_sweep.json
```
