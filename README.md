# 01-vram-pooler

Hardware inspection, memory-bandwidth roofline analysis, and real local LLM
benchmarking.  Built for honesty: it tells you what your hardware can actually
sustain instead of inventing numbers.

## What it does

- **Real hardware discovery** — CPU, system RAM, and GPU adapters via `nvidia-smi`,
  Windows registry, Linux sysfs, and stdlib fallbacks. Integrated GPUs are
  flagged so shared memory is never double-counted as extra VRAM.
- **Measured memory bandwidth** — sustained copy benchmark (read + write GB/s)
  via NumPy or a stdlib `array` fallback.
- **Roofline feasibility model** (`vram_pooler/roofline.py`) — computes weight
  footprint by quantization, whether the model fits in memory, the theoretical
  bandwidth ceiling, and the bandwidth needed to hit a target tokens/sec.
- **Real Ollama benchmarking** (`vram_pooler/ollama_bench.py`) — pulls/benchmarks
  models through a local Ollama server and reports the server's own measured
  `eval_count / eval_duration` decode speed.
- **Cluster planning** — layer/VRAM allocation planning across explicitly
  supplied nodes (no imaginary devices, no fake throughput).
- **KV-cache estimator** — supports MHA and GQA (`--kv-heads`).

## What it does *not* do

It cannot make a 70B dense model run at 100 tokens/sec on consumer hardware.
Decode is memory-bandwidth bound: a 70B Q4_K_M model is ~40–42 GiB of weights,
and 100 tok/s requires roughly 6 TB/s of effective bandwidth (even before
kernel efficiency). A typical laptop has ~25–50 GB/s and 16 GB of RAM, so the
model does not fit and would run at well under 1 tok/s if it did. Hitting
100 tok/s for 70B-class dense models requires multi-GPU/server-class memory
bandwidth (e.g. aggregate H200/B200-class systems).  The CLI reports this as
`NOT ACHIEVABLE ON THIS HARDWARE` with the exact shortfall.

## Installation

```bash
pip install -r requirements.txt
python -m vram_pooler.cli --help
```

Core hardware detection, roofline analysis, and tests only need the Python
standard library; `click`/`rich` are needed for the CLI, and NumPy/FastAPI are
optional accelerators/features.

## Usage

```bash
# Hardware inventory + memory bandwidth + placement recommendation
python -m vram_pooler.cli inspect --model-size 13

# Honest 70B feasibility on this host (default Q4_K_M, target 100 tok/s)
python -m vram_pooler.cli roofline --params 70 --quant Q4_K_M --target 100

# Speed estimate for any model size/quantization
python -m vram_pooler.cli speed --params 8 --quant Q4_K_M

# KV-cache footprint (GQA-aware)
python -m vram_pooler.cli kv-cache --params 70 --context 32768 --kv-heads 8

# Real Ollama benchmark (requires a running `ollama serve`)
python -m vram_pooler.cli ollama-bench --model llama3.2:1b --pull

# Rank popular local models that fit this hardware (honest roofline estimates)
python -m vram_pooler.cli advise --target 20 --show-non-fitting

# Inspect a local GGUF file's real header, metadata, and parameter count
python -m vram_pooler.cli gguf-info --path /path/to/model.gguf

# Memory bandwidth benchmark
python -m vram_pooler.cli bench
```

## Performance Research

See [`benchmarks/MEASURED_RESULTS.md`](benchmarks/MEASURED_RESULTS.md) for real
measurements on the reference laptop (Ryzen 5 7530U, 13.86 GB RAM, integrated
Radeon). Key findings:

- Decode is memory-bandwidth bound: effective bandwidth was 23–28 GB/s across
  four Ollama models (135M -> 98 tok/s, 0.5B -> 63, 1B -> 23, 3B -> 14).
- Multi-threaded read+FMA streaming bandwidth (~26–27 GB/s) predicts decode
  speed within ~10% at efficiency 0.95; copy bandwidth alone underestimates the
  read-heavy inference pattern.
- Ollama's auto thread count was already optimal; forcing all 12 logical
  threads cut 3B speed by ~26%. `tune` sweeps threads/context per model.
- Context length (512–8192) changed decode speed by only ~5%.

```bash
# Repeated real benchmarks with statistics
python -m vram_pooler.cli ollama-suite --model llama3.2:3b --reps 3 --num-predict 64 --model-size-gb 1.88

# Sweep thread/context settings and report the fastest measured config
python -m vram_pooler.cli tune --model llama3.2:3b --reps 2 --num-predict 48

# Adaptive mixture-of-models routing (simple prompts -> fast small model)
python -m vram_pooler.cli route --prompt "Say hello in one sentence."

# Real llama.cpp speculative-decoding benchmark (baseline vs ngram vs draft)
python -m vram_pooler.cli spec-bench --model /path/to/target.gguf --reps 2 --num-predict 128 --threads 4
```

## Speculative Decoding Research

See [`benchmarks/SPECULATIVE_RESULTS.md`](benchmarks/SPECULATIVE_RESULTS.md).
Measured on the reference laptop with llama.cpp build `b13559`:

| Prompt type | Baseline | 1B draft model | N-gram self-speculation |
|---|---:|---:|---:|
| Prose | 13.9–14.1 tok/s | 6.3 tok/s | 12.2 tok/s |
| Code | 13.6–13.8 tok/s | 7.7–9.5 tok/s | 13.8 tok/s |
| Repetitive output | 13.7–14.0 tok/s | 9.4–9.5 tok/s | **26.8–27.8 tok/s (~2x)** |

Key finding: draft-model speculation with a 1B draft is *slower* on this CPU
because the draft is nearly as large as the target; n-gram self-speculation
needs no extra model memory and delivers a real ~2x speedup on repetitive
output (98/98 drafts accepted), while being ~9% slower on open prose. This is
why `llama_spec.py` measures workload-specific behavior instead of assuming
speculation always helps.

## New in 3.6

- **Adaptive Self-Speculation Router** (`spec_router.py`, `spec-serve`): runs a
  baseline llama-server and an ngram-speculative llama-server behind a local
  HTTP proxy, classifying each prompt. Verified end-to-end: prose routed to
  baseline at 14.05 tok/s; repetitive prompt routed to ngram speculation at
  27.66 tok/s (98/98 drafts accepted). This keeps the ~2x repetitive speedup
  without the ~9% prose slowdown. Drop-in compatible with llama.cpp's
  `/completion` and the OpenAI-compatible `/v1/completions` and
  `/v1/chat/completions` endpoints.
- End-to-end router results are in `benchmarks/ADAPTIVE_ROUTER_RESULTS.md`
  (prose 13.88 tok/s baseline, repetitive 26.73 tok/s ngram-spec, code 13.34
  tok/s), reproducible with `spec-router-bench`.
- **Acceptance-feedback routing** (v3.7): the router records real
  `draft_n_accepted / draft_n` per prompt class and automatically falls back to
  baseline for classes with poor acceptance. Verified live: code self-corrected
  to baseline after 2 samples (33% acceptance), repetitive stayed ngram-spec at
  ~26.9 tok/s (100% acceptance). Results in
  `benchmarks/ADAPTIVE_ROUTER_FEEDBACK_RESULTS.md`.
- **Persistent routing state** (v3.8): pass `--state-file path.json` to
  `spec-serve` or `spec-router-bench` to persist learned acceptance stats
  across restarts (atomic writes, corrupt files ignored). This avoids
  re-exploring known-bad routes every launch.
- **Streaming passthrough** (v3.9): `stream: true` requests are forwarded
  incrementally as SSE lines (flushed as they arrive) rather than buffered,
  with acceptance timings still parsed from the final streamed chunk.
- **Tuned draft length** (v3.10): `spec-sweep` measured `n_max` 4/8/16/32 and
  found `n_max=4` matches repetitive speed (~28.3 tok/s) with less overhead on
  prose/code; default changed to 4. Details in
  `benchmarks/NGRAM_DRAFT_SWEEP_RESULTS.md`.

## New in 3.4

- `doctor.py` / `doctor` command: one-shot local LLM hardware diagnosis report
  (hardware, measured bandwidth, feasibility verdict, fitting models, installed
  Ollama models, next steps). Exports Markdown with `--output`; example output
  in `benchmarks/DOCTOR_REPORT.md`.

## New in 3.3

- `llama_spec.py` / `spec-bench` command: launches real `llama-server`
  instances and benchmarks baseline vs `ngram-simple` vs `draft-simple`
  speculative decoding using llama.cpp's own timings.
- Real measured results committed in `benchmarks/SPECULATIVE_RESULTS.md`:
  n-gram self-speculation ~2x on repetitive output, draft-model speculation
  slower on this CPU due to draft model size.

## New in 3.2

- `tuner.py` / `tune` command: real thread/context sweep per model.
- `router.py` / `route` command: adaptive model router (mixture-of-models).
- `benchmark_suite.py` / `ollama-suite` command: repeated real Ollama benchmark
  statistics plus roofline calibration.
- Multi-threaded streaming-bandwidth benchmark and recalibrated roofline model
  (`DEFAULT_EFFICIENCY = 0.95`) validated against four real models.
- Physical-core detection and measured results committed under `benchmarks/`.

## New in 3.1

- `advisor.py` / `advise` command: ranks common open-weight models by whether
  they fit in detected memory and their estimated decode speed.
- `gguf.py` / `gguf-info` command: pure-stdlib GGUF v2/v3 header/metadata/tensor
  parser reporting real parameter count, file size, architecture, and
  quantization without loading weights.
- CLI falls back to a stdlib `argparse` interface if `click`/`rich` are absent.

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests assert, among other things, that the estimators never clamp their output
up to the target and that 70B @ 100 tok/s is reported as unattainable on
consumer CPU hardware.

## License

MIT
