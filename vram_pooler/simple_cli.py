"""
Standard-library CLI fallback used when click/rich are not installed.
Mirrors the main commands of the rich CLI.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys

from vram_pooler.accelerator import realistic_hardware_acceleration
from vram_pooler.advisor import advise_models
from vram_pooler.benchmark_suite import calibrate_with_roofline, run_suite
from vram_pooler.detector import inspect_hardware
from vram_pooler.doctor import build_doctor_report, format_doctor_markdown
from vram_pooler.gguf import GGUFError, inspect_gguf
from vram_pooler.kv_cache import calculate_kv_cache_vram
from vram_pooler.ollama_bench import benchmark_model, is_server_running, list_models, pull_model
from vram_pooler.orchestrator import benchmark_bandwidth, benchmark_streaming_bandwidth, recommend_layers
from vram_pooler.llama_spec import benchmark_speculative, sweep_ngram_draft_max
from vram_pooler.router import AdaptiveModelRouter, select_installed_model
from vram_pooler.spec_router import AdaptiveSpecStack, benchmark_adaptive_router
from vram_pooler.tuner import tune_model
from vram_pooler.roofline import QUANTIZATION_ORDER, roofline_report


def _print_table(title: str, rows: dict):
    print(f"\n=== {title} ===")
    if not rows:
        return
    width = max(len(str(k)) for k in rows)
    for k, v in rows.items():
        print(f"{str(k).ljust(width)} : {v}")


def _cmd_inspect(args):
    hw = inspect_hardware()
    bw = benchmark_bandwidth()
    sbw = benchmark_streaming_bandwidth()
    rec = recommend_layers(args.model_size, hw)
    print("=== VRAM Pooler & AI Memory Orchestration ===")
    print(f"CPU: {hw['cpu']['name']} ({hw['cpu']['logical_cores']} logical cores)")
    _print_table("System Memory (RAM)", hw["system"])
    print("\n=== GPU Inventory ===")
    if not hw["gpus"]:
        print("No GPU adapters detected (CPU only).")
    for g in hw["gpus"]:
        print(
            f"  {g['vendor']} | {g['name']} | VRAM {g['vram_total_gb']} GB | "
            f"integrated={g.get('integrated', False)}"
        )
    print(f"\nMeasured memory copy bandwidth (read+write): {bw} GB/s")
    print(f"Measured streaming bandwidth (read+FMA, decode proxy): {sbw} GB/s")
    _print_table(f"Placement Recommendation (model {args.model_size} GB)", rec)


def _cmd_roofline(args):
    hw = inspect_hardware()
    bw = benchmark_streaming_bandwidth()
    kv = 0.0
    if args.params >= 30 and args.context > 0:
        kv = calculate_kv_cache_vram(
            args.params, 80, 8192, 64, args.context, num_kv_heads=8
        )["kv_cache_gb"]
    res = roofline_report(
        hw,
        params_b=args.params,
        quantization=args.quant.upper(),
        measured_bandwidth_gbps=bw,
        target_tps=args.target,
        kv_cache_gb=kv,
    )
    _print_table(
        f"Roofline Feasibility ({args.params}B @ {args.quant.upper()})",
        {k: v for k, v in res.items() if k not in ("blockers",)},
    )
    for blocker in res.get("blockers", []):
        print(f"  - {blocker}")
    print(f"\n{res['verdict']}")
    return 0


def _cmd_speed(args):
    res = realistic_hardware_acceleration(
        model_params_b=args.params, target_tps=args.target, quantization=args.quant.upper()
    )
    _print_table(
        f"Hardware-Adaptive Speed Estimate ({args.params}B @ {args.quant.upper()})",
        {
            k: v
            for k, v in res.items()
            if k not in ("blockers", "estimated_footprint_other_quants", "gpus", "best_fitting_estimate")
        },
    )
    for blocker in res.get("blockers", []):
        print(f"  - {blocker}")
    return 0


def _cmd_kv_cache(args):
    res = calculate_kv_cache_vram(
        args.params, 80, 8192, 64, args.context, num_kv_heads=args.kv_heads
    )
    _print_table(f"KV-Cache Footprint ({args.context} tokens)", res)
    return 0


def _cmd_advise(args):
    res = advise_models(target_tps=args.target, memory_budget_gb=args.memory_budget)
    hw = res["hardware"]
    print("=== Local Model Advisor ===")
    print(f"CPU: {hw['cpu']}")
    print(f"Usable memory: {hw['usable_total_memory_gb']} GB total / {hw['usable_available_memory_gb']} GB available")
    print(f"Memory budget for analysis: {hw['analysis_memory_budget_gb']} GB")
    print(f"Measured bandwidth: {hw['measured_bandwidth_gbps']} GB/s | target: {res['target_tps']} tok/s")
    print(f"Largest model that fits: {res['max_model_that_fits']}")
    print(f"Largest meeting target: {res['largest_meeting_target']}")
    print("\nModels that fit (sorted by size):")
    print(f"  {'Model':38s} {'Params':>7s} {'Quant':>7s} {'Footprint':>10s} {'Est tok/s':>10s} {'Target':>7s}")
    for r in res["fitting_models"]:
        print(
            f"  {r['model']:38s} {r['params_b']:6.1f}B {r['quantization']:>7s} "
            f"{r['weight_footprint_gb']:8.2f}GB {r['estimated_tokens_per_sec']:10.2f} "
            f"{'yes' if r['meets_target_tps'] else 'no':>7s}"
        )
    if args.show_non_fitting and res["non_fitting_models"]:
        print("\nModels that do NOT fit in the memory budget:")
        for r in res["non_fitting_models"]:
            print(f"  {r['model']:38s} {r['params_b']:6.1f}B  (Q4_K_M ~{r['weight_footprint_gb']} GB)")
    return 0


def _cmd_gguf_info(args):
    try:
        info = inspect_gguf(args.path)
    except GGUFError as exc:
        print(f"GGUF error: {exc}", file=sys.stderr)
        return 1
    metadata = info.pop("metadata", {})
    _print_table(f"GGUF Inspection: {info['name']}", info)
    if metadata:
        print(f"\nMetadata keys ({len(metadata)} shown): {', '.join(sorted(metadata)[:20])}")
    return 0


def _cmd_bench(args):
    bw = benchmark_bandwidth()
    sbw = benchmark_streaming_bandwidth()
    print(f"Measured memory copy bandwidth (read+write): {bw} GB/s")
    print(f"Measured streaming bandwidth (read+FMA, decode proxy): {sbw} GB/s")
    return 0


def _cmd_ollama_bench(args):
    if not is_server_running(host=args.host):
        print("Ollama server is not reachable. Start 'ollama serve' first.", file=sys.stderr)
        return 1
    if args.pull:
        print(f"Pulling {args.model} ...")
        pulled = pull_model(args.model, host=args.host)
        if not pulled.get("ok"):
            print(f"Pull failed: {pulled.get('error')}", file=sys.stderr)
            return 1
    res = benchmark_model(args.model, num_predict=args.num_predict, host=args.host)
    if not res.get("ok"):
        print(f"Benchmark failed: {res.get('error')}", file=sys.stderr)
        return 1
    _print_table(
        f"Real Ollama Benchmark ({args.model})",
        {k: v for k, v in res.items() if k != "response"},
    )
    print(f"\nMeasured decode speed: {res['decode_tokens_per_sec']} tokens/sec")
    return 0


def _cmd_ollama_suite(args):
    res = run_suite(
        args.model,
        repetitions=args.reps,
        num_predict=args.num_predict,
        num_ctx=args.num_ctx,
        host=args.host,
        pull=args.pull,
    )
    if not res.get("ok"):
        print(f"Suite failed: {res.get('error')}", file=sys.stderr)
        return 1
    _print_table(
        f"Repeated Benchmark Suite ({args.model}, {args.reps} runs)",
        {
            "decode_tps_median": res["decode_tokens_per_sec"]["median"],
            "decode_tps_mean": res["decode_tokens_per_sec"]["mean"],
            "decode_tps_min": res["decode_tokens_per_sec"]["min"],
            "decode_tps_max": res["decode_tokens_per_sec"]["max"],
            "decode_tps_stdev": res["decode_tokens_per_sec"]["stdev"],
            "prefill_tps_median": res["prefill_tokens_per_sec"]["median"],
            "total_wall_seconds": res["total_wall_seconds"],
        },
    )
    if args.model_size_gb:
        bw = benchmark_streaming_bandwidth()
        cal = calibrate_with_roofline(
            res, model_size_gb=args.model_size_gb, measured_bandwidth_gbps=bw
        )
        _print_table("Roofline Calibration", {k: v for k, v in cal.items() if k != "ok"})
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nSaved full results to {args.output}")
    return 0


def _cmd_tune(args):
    res = tune_model(
        args.model,
        repetitions=args.reps,
        num_predict=args.num_predict,
        host=args.host,
    )
    if not res.get("ok"):
        print(f"Tune failed: {res.get('error')}", file=sys.stderr)
        return 1
    print(f"=== Speed Tuner ({args.model}) ===")
    print(f"baseline decode tok/s: {res['baseline_decode_tps']}")
    print("thread sweep:", res["thread_sweep"])
    print("context sweep:", res["context_sweep"])
    print(f"BEST: {res['best_config']}  speedup vs default: {res['speedup_vs_default']}x")
    print(f"Use options: {res['best_options']}")
    return 0


def _cmd_route(args):
    router = AdaptiveModelRouter(
        fast_model=args.fast_model,
        strong_model=args.strong_model,
        difficulty_threshold=args.threshold,
    )
    decision = router.choose_model(args.prompt)
    print(json.dumps(decision, indent=2))
    return 0


def _cmd_ask(args):
    """Run a prompt offline using only already-installed local models (no download)."""
    if not is_server_running(host=args.host):
        print(
            "No local Ollama server is running. Start 'ollama serve' or point --host at one.",
            file=sys.stderr,
        )
        return 1
    installed = list_models(host=args.host)
    if not installed:
        print(
            "No local models installed. Running AI offline needs at least one local model "
            "already on disk; vram-pooler will not download anything in this command.",
            file=sys.stderr,
        )
        return 1

    if args.model:
        names = {m["name"] for m in installed}
        model = next((n for n in names if n == args.model), None)
        if model is None:
            print(f"Model {args.model!r} is not installed. Installed: {sorted(names)}", file=sys.stderr)
            return 1
        decision = {"route": "forced", "difficulty": 0.0, "reasons": ["model forced via --model"]}
    else:
        decision = select_installed_model(args.prompt, installed, threshold=args.threshold)
        model = decision["model"]

    router = AdaptiveModelRouter(
        fast_model=model,
        strong_model=model,
        host=args.host,
    )
    try:
        res = router.generate(
            args.prompt,
            force_model=model,
            num_predict=args.num_predict,
            num_ctx=args.num_ctx,
            timeout=args.timeout,
        )
    except Exception as exc:
        print(f"Generation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"[offline local model: {res['model_used']} | route={decision.get('route')} | "
          f"difficulty={decision.get('difficulty')}]")
    print(res["response"])
    print(
        f"\n[measured: {res['tokens_generated']} tokens in "
        f"{res['wall_seconds']}s wall | decode {res['decode_tokens_per_sec']} tok/s | "
        f"downloaded_anything=False]"
    )
    return 0


def _cmd_doctor(args):
    models = []
    if is_server_running(host=None):
        try:
            models = list_models()
        except Exception:
            models = []
    report = build_doctor_report(
        target_tps=args.target,
        params_b=args.params,
        quantization=args.quant.upper(),
        ollama_models=models,
    )
    md = format_doctor_markdown(report)
    print(md)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"\nSaved Markdown report to {args.output}")
    return 0


def _cmd_spec_serve(args):
    import time as _time

    print("Starting adaptive self-speculation stack (baseline + ngram-spec + router)...")
    try:
        with AdaptiveSpecStack(
            args.model,
            server_path=args.server,
            threads=args.threads,
            ctx=args.ctx,
            baseline_port=args.baseline_port,
            spec_port=args.spec_port,
            proxy_port=args.port,
            ngram_draft_max=args.ngram_draft_max,
            state_path=args.state_file,
        ) as stack:
            print(
                f"Router ready at http://127.0.0.1:{stack.proxy_port} "
                f"(baseline:{stack.baseline_port}, ngram-spec:{stack.spec_port})"
            )
            if args.state_file:
                print(f"Acceptance state persisted at: {args.state_file}")
            print("POST prompts to /completion; repetitive prompts get ngram speculation, prose stays baseline.")
            print("Press Ctrl+C to stop.")
            while True:
                _time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except Exception as exc:
        print(f"Failed to start adaptive stack: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _cmd_spec_router_bench(args):
    res = benchmark_adaptive_router(
        args.model,
        repetitions=args.reps,
        n_predict=args.num_predict,
        threads=args.threads,
        ctx=args.ctx,
        server_path=args.server,
        baseline_port=args.baseline_port,
        spec_port=args.spec_port,
        proxy_port=args.port,
        ngram_draft_max=args.ngram_draft_max,
        state_path=args.state_file,
    )
    if not res.get("ok"):
        print(f"Adaptive router benchmark failed: {res.get('error')}", file=sys.stderr)
        return 1
    print("=== Adaptive Self-Speculation Router Benchmark ===")
    for name, stats in res["results"].items():
        if name.startswith("_"):
            continue
        print(
            f"{name:10s} route={stats['route']:10s} median={stats['predicted_tps_median']:7.2f} tok/s "
            f"acceptance={stats['acceptance_rate']:.3f} "
            f"routes_seen={','.join(stats.get('routes_seen', []))}"
        )
    if "_tracker" in res["results"]:
        print("tracker stats:", json.dumps(res["results"]["_tracker"]["stats"]))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"Saved full results to {args.output}")
    return 0


def _cmd_spec_sweep(args):
    values = [int(x) for x in args.draft_max.split(",") if x.strip()]
    res = sweep_ngram_draft_max(
        args.model,
        draft_max_values=values,
        server_path=args.server,
        repetitions=args.reps,
        n_predict=args.num_predict,
        threads=args.threads,
        ctx=args.ctx,
        port=args.port,
    )
    if not res.get("ok"):
        print(f"Ngram draft sweep failed: {res.get('error')}", file=sys.stderr)
        return 1
    for value in values:
        entry = res["results"][str(value)]
        if not entry.get("ok"):
            print(f"n_max={value}: ERROR {entry.get('error')}")
            continue
        print(f"n_max={value}:")
        for name, stats in entry["results"].items():
            print(
                f"  {name:10s} median={stats['predicted_tps_median']:7.2f} tok/s "
                f"acceptance={stats['acceptance_rate_median']:.3f}"
            )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"Saved full results to {args.output}")
    return 0


def _cmd_spec_bench(args):
    res = benchmark_speculative(
        args.model,
        server_path=args.server,
        draft_model=args.draft_model,
        repetitions=args.reps,
        n_predict=args.num_predict,
        threads=args.threads,
        ctx=args.ctx,
        port=args.port,
    )
    if not res.get("ok"):
        print(f"Speculative benchmark failed: {res.get('error')}", file=sys.stderr)
        return 1
    print("=== Speculative Decoding Benchmark (llama.cpp) ===")
    print(f"model: {res['model']} | threads: {res['threads']} | n_predict: {res['n_predict']}")
    for mode, data in res["results"].items():
        if not data.get("ok"):
            print(f"{mode}: ERROR {data.get('error')}")
            continue
        for pname, stats in data["results"].items():
            print(
                f"{mode:14s} {pname:10s} median={stats['predicted_tps_median']:7.2f} tok/s "
                f"acceptance={stats['acceptance_rate_median']:.3f}"
            )
    if res.get("speedups_vs_baseline"):
        print("speedups vs baseline:", json.dumps(res["speedups_vs_baseline"], indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"Saved full results to {args.output}")
    return 0


def _cmd_ollama_models(args):
    if not is_server_running(host=args.host):
        print("Ollama server is not reachable.", file=sys.stderr)
        return 1
    models = list_models(host=args.host)
    if not models:
        print("No Ollama models installed.")
        return 0
    print(json.dumps(models, indent=2))
    return 0


def _cmd_cluster(args):
    from vram_pooler.cluster import VRAMClusterNode, VRAMClusterOrchestrator

    orch = VRAMClusterOrchestrator()
    orch.register_node(VRAMClusterNode("node-1", "127.0.0.1", 8990, 24.0))
    orch.register_node(VRAMClusterNode("node-2", "127.0.0.1", 8991, 24.0))
    plan = orch.distribute_tensor(args.model_size)
    print("=== Illustrative Cluster Sharding Plan ===")
    print(json.dumps(plan, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vram-pooler",
        description="Hardware inspection, memory-bandwidth roofline analysis, and real LLM benchmarking.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="Inspect hardware, measure bandwidth, recommend placement")
    p.add_argument("--model-size", type=float, default=13.0)
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("roofline", help="Honest feasibility analysis for a model on this hardware")
    p.add_argument("--params", type=float, default=70.0)
    p.add_argument("--quant", default="Q4_K_M", choices=QUANTIZATION_ORDER)
    p.add_argument("--target", type=float, default=100.0)
    p.add_argument("--context", type=int, default=4096)
    p.set_defaults(func=_cmd_roofline)

    p = sub.add_parser("speed", help="Estimate decode speed for any model size/quantization")
    p.add_argument("--params", type=float, default=70.0)
    p.add_argument("--quant", default="Q4_K_M", choices=QUANTIZATION_ORDER)
    p.add_argument("--target", type=float, default=100.0)
    p.set_defaults(func=_cmd_speed)

    p = sub.add_parser("kv-cache", help="Compute KV-cache memory footprint")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--params", type=float, default=70.0)
    p.add_argument("--kv-heads", type=int, default=None)
    p.set_defaults(func=_cmd_kv_cache)

    p = sub.add_parser("bench", help="Measure memory bandwidth")
    p.set_defaults(func=_cmd_bench)

    p = sub.add_parser("advise", help="Rank popular local models that fit this hardware")
    p.add_argument("--target", type=float, default=20.0, help="Target decode tok/s")
    p.add_argument("--memory-budget", type=float, default=None, help="Override memory budget in GB")
    p.add_argument("--show-non-fitting", action="store_true", help="Also list models that don't fit")
    p.set_defaults(func=_cmd_advise)

    p = sub.add_parser("gguf-info", help="Inspect a local GGUF file header/metadata")
    p.add_argument("--path", required=True, help="Path to a .gguf file")
    p.set_defaults(func=_cmd_gguf_info)

    p = sub.add_parser("ollama-bench", help="Run a real benchmark against local Ollama")
    p.add_argument("--model", default="llama3.2:1b")
    p.add_argument("--pull", action="store_true")
    p.add_argument("--num-predict", type=int, default=64)
    p.add_argument("--host", default=None)
    p.set_defaults(func=_cmd_ollama_bench)

    p = sub.add_parser("ollama-suite", help="Run repeated real Ollama benchmarks with statistics")
    p.add_argument("--model", default="smollm2:135m")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--num-predict", type=int, default=64)
    p.add_argument("--num-ctx", type=int, default=2048)
    p.add_argument("--pull", action="store_true")
    p.add_argument("--host", default=None)
    p.add_argument("--model-size-gb", type=float, default=None, help="Known GGUF footprint for roofline calibration")
    p.add_argument("--output", default=None, help="Optional JSON output path")
    p.set_defaults(func=_cmd_ollama_suite)

    p = sub.add_parser("tune", help="Sweep Ollama thread/context settings to find the fastest config")
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--num-predict", type=int, default=48)
    p.add_argument("--host", default=None)
    p.set_defaults(func=_cmd_tune)

    p = sub.add_parser("route", help="Show which model the adaptive router would pick for a prompt")
    p.add_argument("--prompt", required=True)
    p.add_argument("--fast-model", default="smollm2:135m")
    p.add_argument("--strong-model", default="llama3.2:3b")
    p.add_argument("--threshold", type=float, default=0.45)
    p.set_defaults(func=_cmd_route)

    p = sub.add_parser("ask", help="Run AI offline with only already-installed models (no downloads)")
    p.add_argument("--prompt", required=True)
    p.add_argument("--model", default=None, help="Force a specific installed model")
    p.add_argument("--num-predict", type=int, default=128)
    p.add_argument("--num-ctx", type=int, default=2048)
    p.add_argument("--threshold", type=float, default=0.45)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--host", default=None)
    p.set_defaults(func=_cmd_ask)

    p = sub.add_parser("doctor", help="End-to-end local LLM hardware diagnosis report")
    p.add_argument("--params", type=float, default=70.0)
    p.add_argument("--quant", default="Q4_K_M", choices=QUANTIZATION_ORDER)
    p.add_argument("--target", type=float, default=100.0)
    p.add_argument("--output", default=None, help="Optional Markdown output path")
    p.set_defaults(func=_cmd_doctor)

    p = sub.add_parser("spec-serve", help="Serve an adaptive baseline/ngram-spec router (loads model twice)")
    p.add_argument("--model", required=True, help="Path to target GGUF")
    p.add_argument("--server", default=None, help="Path to llama-server binary")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--port", type=int, default=8085, help="Router listen port")
    p.add_argument("--baseline-port", type=int, default=8091)
    p.add_argument("--spec-port", type=int, default=8092)
    p.add_argument("--ngram-draft-max", type=int, default=4)
    p.add_argument("--state-file", default=None, help="JSON file to persist learned acceptance stats")
    p.set_defaults(func=_cmd_spec_serve)

    p = sub.add_parser("spec-router-bench", help="Benchmark the adaptive baseline/ngram-spec router end-to-end")
    p.add_argument("--model", required=True)
    p.add_argument("--server", default=None)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--num-predict", type=int, default=128)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--port", type=int, default=8085)
    p.add_argument("--baseline-port", type=int, default=8091)
    p.add_argument("--spec-port", type=int, default=8092)
    p.add_argument("--ngram-draft-max", type=int, default=4)
    p.add_argument("--state-file", default=None, help="Optional JSON file for acceptance stats")
    p.add_argument("--output", default=None)
    p.set_defaults(func=_cmd_spec_router_bench)

    p = sub.add_parser("spec-sweep", help="Sweep ngram-simple draft length (n_max) across prompts")
    p.add_argument("--model", required=True)
    p.add_argument("--server", default=None)
    p.add_argument("--draft-max", default="4,8,16,32")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--num-predict", type=int, default=128)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--port", type=int, default=8084)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_cmd_spec_sweep)

    p = sub.add_parser("spec-bench", help="Benchmark llama.cpp speculative decoding (baseline/ngram/draft)")
    p.add_argument("--model", required=True, help="Path to target GGUF")
    p.add_argument("--draft-model", default=None, help="Optional draft GGUF for draft-simple")
    p.add_argument("--server", default=None, help="Path to llama-server binary")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--num-predict", type=int, default=128)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--port", type=int, default=8084)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_cmd_spec_bench)

    p = sub.add_parser("ollama-models", help="List installed Ollama models")
    p.add_argument("--host", default=None)
    p.set_defaults(func=_cmd_ollama_models)

    p = sub.add_parser("cluster", help="Illustrative cluster sharding plan")
    p.add_argument("--model-size", type=float, default=32.0)
    p.set_defaults(func=_cmd_cluster)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
