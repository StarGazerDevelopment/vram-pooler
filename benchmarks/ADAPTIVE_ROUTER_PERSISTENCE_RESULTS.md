# Adaptive Router — Persistent Acceptance State (Live Verification)

Two consecutive `spec-router-bench` processes sharing one `--state-file`, each
with a fresh proxy stack (simulating a router restart). Model: `llama3.2:3b`
Q4_K_M, 4 threads, ctx 2048, `n_predict=128`.

## Run 1 (cold state, 3 reps)

| Prompt | Routes seen | Median tok/s | Acceptance |
|---|---|---:|---:|
| Prose | baseline ×3 | 14.460 | — |
| Code | ngram-spec, ngram-spec, baseline | 13.967 | 0.333 |
| Repetitive | ngram-spec ×3 | 27.733 | 1.000 |

State written after run 1: code acceptance 0.333 over 2 samples; repeat
acceptance 1.000 over 3 samples.

## Run 2 (warm state from Run 1, 2 reps)

| Prompt | Routes seen | Median tok/s | Acceptance |
|---|---|---:|---:|
| Prose | baseline ×2 | 14.215 | — |
| Code | **baseline ×2** | 14.185 | — |
| Repetitive | ngram-spec ×2 | **27.280** | 1.000 |

The restarted process immediately routed code to baseline (0 exploration
calls) while keeping repetitive prompts on ngram-spec at 27.28 tok/s (196/196
drafts accepted).

Reproduce:

```bash
python -m vram_pooler.cli spec-router-bench --model <3b-gguf> \
  --reps 3 --threads 4 --state-file benchmarks/router_acceptance_state.json \
  --output benchmarks/router_persist_run1.json
python -m vram_pooler.cli spec-router-bench --model <3b-gguf> \
  --reps 2 --threads 4 --state-file benchmarks/router_acceptance_state.json \
  --output benchmarks/router_persist_run2.json
```
