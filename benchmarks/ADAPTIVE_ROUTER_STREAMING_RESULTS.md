# Adaptive Router — Live Streaming Test (v3.9.0)

Real request through `AdaptiveSpecStack` (baseline + ngram-spec `llama-server`,
`llama3.2:3b` Q4_K_M, 4 threads, ctx 2048, `ngram_draft_max=16`) using an
OpenAI-compatible streaming chat request:

```json
{
  "messages": [{"role": "user", "content": "Write a haiku about rain. Then repeat the exact same haiku three times."}],
  "stream": true,
  "max_tokens": 96,
  "temperature": 0
}
```

Observed:

```
route: ngram-spec
content_type: text/event-stream
sse_lines: 112
total_s: 3.7
first_chunk_at: 1.149
last_chunk_at: 3.699
tracker: {"repeat": {"draft_n": 32, "accepted": 31, "samples": 1}}
```

## Interpretation

- SSE lines arrived incrementally: first token chunk at 1.149 s, final chunk
  at 3.699 s — the proxy no longer buffers the whole response.
- The `X-Spec-Route` header and `text/event-stream` content type are preserved.
- Acceptance timings were parsed from the streamed final chunk and recorded:
  31/32 drafts accepted, so the repeat class stays on ngram-spec.
- Unit test coverage added for streaming SSE + timings extraction.
