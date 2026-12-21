# Adaptive Router — Acceptance-Feedback Routing Results

Real end-to-end measurement (`spec-router-bench --reps 3`) through the
adaptive proxy stack: baseline `llama-server` + `ngram-simple` `llama-server`
serving `llama3.2:3b` Q4_K_M (1.88 GB), CPU x64 llama.cpp `b13559`, 4 threads,
context 2048, `n_predict=128`, temperature 0, seed 42.

The router now records `draft_n_accepted / draft_n` per prompt class. After
`min_samples=2` observations, classes below `min_acceptance=0.5` are sent to
the baseline server automatically.

| Prompt | Route on each of 3 runs | Median tok/s | Acceptance |
|---|---|---:|---:|
| Prose | baseline, baseline, baseline | 13.952 | — |
| Code | ngram-spec, ngram-spec, **baseline** | 13.787 | 0.333 |
| Repetitive | ngram-spec, ngram-spec, ngram-spec | **26.901** | 1.000 |

Tracker stats after the run:

```json
{
  "code":     {"draft_n": 102, "accepted": 34,  "samples": 2},
  "repeat":   {"draft_n": 294, "accepted": 294, "samples": 3}
}
```

## Interpretation

- Static keyword routing alone had routed code to ngram-spec permanently
  (measured 13.34–13.79 tok/s, slightly below baseline). With acceptance
  feedback, the code class self-corrected to baseline after two samples.
- Repetitive prompts keep the ~2x speedup (26.90 tok/s, 294/294 drafts
  accepted) and never get downgraded.
- Prose stays on baseline (13.95 tok/s) and avoids the ngram-only penalty.

## Reproduce

```bash
python -m vram_pooler.cli spec-router-bench \
  --model C:/Users/<user>/.ollama/models/blobs/<llama3.2-3b-blob> \
  --reps 3 --num-predict 128 --threads 4 \
  --output benchmarks/router_feedback_results.json
```
