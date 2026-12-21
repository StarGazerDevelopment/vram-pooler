# Changelog

All notable changes to this project will be documented in this file.

## [3.10.0] - 2026-12-21
- Added `spec-sweep` CLI and `sweep_ngram_draft_max` to measure ngram-simple
  draft lengths. Measured sweep (4, 8, 16, 32) selected `n_max=4` as the new
  default: repetitive ~28.3 tok/s (same as 8/16) with less prose/code overhead
  (prose 12.51 vs 11.29 tok/s, code 14.05 vs 13.51 tok/s at n_max=16).
- Results committed in `benchmarks/NGRAM_DRAFT_SWEEP_RESULTS.md`.
- End-to-end re-verification with n_max=4: prose 13.49 tok/s baseline, code
  14.01 tok/s, repetitive 27.99 tok/s (1.000 acceptance).

## [3.9.0] - 2026-12-21
- Added true streaming passthrough (`stream: true`): upstream SSE lines are
  forwarded and flushed incrementally instead of buffered until completion, and
  acceptance timings are extracted from the streamed final chunk.
- Only records acceptance samples when the backend actually reports `draft_n > 0`,
  preventing zero-draft responses from poisoning learned class stats.
- Added streaming SSE proxy test (46 tests total).
- Verified live with a real streaming chat request: 112 SSE lines, first chunk
  at 1.15 s and final at 3.70 s, route `ngram-spec`, 31/32 drafts accepted;
  results in `benchmarks/ADAPTIVE_ROUTER_STREAMING_RESULTS.md`.

## [3.8.0] - 2026-12-21
- Added persistent acceptance state (`AcceptanceTracker.load/save`, atomic
  temp-file + replace writes, corrupt-file tolerance) and `--state-file` on
  `spec-serve` and `spec-router-bench` in both CLI backends.
- Learned routing decisions now survive restarts instead of re-exploring.
- Verified live with two processes sharing a state file: the restarted router
  routed code straight to baseline (14.19 tok/s) while repetitive stayed on
  ngram-spec (27.28 tok/s, 196/196 accepted). Results in
  `benchmarks/ADAPTIVE_ROUTER_PERSISTENCE_RESULTS.md`.
- Added persistence and corrupt-state tests (45 tests total).

## [3.7.0] - 2026-12-21
- Added acceptance-feedback routing to the adaptive spec router
  (`AcceptanceTracker`, prompt classes, `/routes` acceptance stats). Classes
  with measured draft acceptance below threshold automatically fall back to the
  baseline server.
- Verified live: code class self-corrected from ngram-spec to baseline after
  two samples (33% acceptance); repetitive stayed at ~26.9 tok/s (100%
  acceptance); prose stayed baseline at ~13.95 tok/s.
- Added `tests/test_router_feedback.py` stub-server tests; committed results in
  `benchmarks/ADAPTIVE_ROUTER_FEEDBACK_RESULTS.md`.

## [3.6.2] - 2026-12-21
- Added `spec-router-bench` CLI and `benchmark_adaptive_router` to measure the
  full proxy stack end-to-end; committed results in
  `benchmarks/ADAPTIVE_ROUTER_RESULTS.md` (prose 13.88 tok/s baseline,
  repetitive 26.73 tok/s via ngram-spec, code 13.34 tok/s).

## [3.6.1] - 2026-12-21
- Adaptive spec router now supports OpenAI-compatible `/v1/completions` and
  `/v1/chat/completions` (including multimodal message content) in addition to
  raw `/completion`, and is exposed in both CLI backends via `spec-serve`.
- Added classifier and routing tests (40 tests total).

## [3.6.0] - 2026-12-21
- Added `spec_router.py` and `spec-serve` CLI: Adaptive Self-Speculation Router.
  Launches a baseline llama-server and an ngram-speculative llama-server behind
  a proxy that classifies each request. Verified end-to-end on the reference
  laptop: prose 14.05 tok/s via baseline, repetitive 27.66 tok/s via
  ngram-spec (98/98 drafts accepted), avoiding the prose slowdown of running
  ngram speculation globally.

## [3.5.0] - 2026-12-21
- Added `ask` CLI command: run AI offline using only already-installed local
  models (never downloads anything), automatically picking the smallest model
  for simple prompts and largest for complex ones via `select_installed_model`.

## [3.4.0] - 2026-12-21
- Added `doctor.py` and `doctor` CLI: end-to-end local LLM hardware diagnosis
  combining hardware detection, copy and streaming bandwidth measurements,
  truthful 70B/100 tok/s feasibility verdict, model-fit advice, installed
  Ollama models, and Markdown report export.
- Added real generated report at `benchmarks/DOCTOR_REPORT.md`.

## [3.3.0] - 2026-12-21
- Added `llama_spec.py` and `spec-bench` CLI for real llama.cpp speculative
  decoding benchmarks (baseline, ngram-simple, draft-simple) with server
  lifecycle management and measured acceptance rates.
- Added `benchmarks/SPECULATIVE_RESULTS.md` documenting real results:
  n-gram self-speculation ~2x on repetitive output; 1B draft model slower than
  baseline on this CPU.

## [3.2.0] - 2026-12-21
- Added multi-threaded streaming (read+FMA) bandwidth benchmark; recalibrated
  roofline model (`DEFAULT_EFFICIENCY = 0.95`) against four real Ollama models
  (prediction within ~10%).
- Added `benchmark_suite.py` and `ollama-suite` CLI with repeated-trial
  statistics and roofline calibration.
- Added `tuner.py` and `tune` CLI to empirically sweep thread/context settings.
- Added `router.py` and `route` CLI: adaptive mixture-of-models routing.
- Added physical-core detection; added benchmark results under `benchmarks/`.

## [3.1.0] - 2026-12-21
- Added `advisor.py` and `advise` CLI command: hardware-aware ranking of
  popular local models with honest fit/speed estimates.
- Added `gguf.py` and `gguf-info` CLI command: pure-stdlib GGUF v2/v3
  header/metadata/tensor parser (real parameter count, architecture,
  quantization, file size).
- Added stdlib `argparse` CLI fallback when click/rich are unavailable.
- Test suite expanded to 25 tests including GGUF synthetic-header parsing and
  advisor ranking.

## [3.0.0] - 2026-12-21
- Replaced fabricated throughput simulators (`holographic`, `standalone_70b`,
  `cluster_mesh`, `downloader`, `real_accelerator`, `accelerator`) with a real
  memory-bandwidth roofline model (`roofline.py`); results are never clamped to
  the target.
- Added real hardware detection for Windows registry, Linux sysfs, `nvidia-smi`,
  and stdlib RAM fallbacks; integrated GPUs are no longer double-counted.
- Added real Ollama benchmark client (`ollama_bench.py`) and CLI commands
  `ollama-bench`, `ollama-models`, `roofline`.
- Made KV-cache estimation GQA-aware; added `/roofline` API endpoint.
- Rewrote tests with stdlib `unittest` and honesty assertions.

## [1.0.0] - 2026-12-21
- Initial release of Universal Cross-Vendor VRAM Pooling.
- Added hardware detection, memory benchmarking, and layer-split recommendations.
