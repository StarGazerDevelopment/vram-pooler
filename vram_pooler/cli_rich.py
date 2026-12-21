import click
from rich.console import Console
from rich.table import Table

from vram_pooler.accelerator import realistic_hardware_acceleration
from vram_pooler.advisor import advise_models
from vram_pooler.benchmark_suite import calibrate_with_roofline, run_suite
from vram_pooler.cluster import VRAMClusterNode, VRAMClusterOrchestrator
from vram_pooler.detector import inspect_hardware
from vram_pooler.doctor import build_doctor_report, format_doctor_markdown
from vram_pooler.gguf import GGUFError, inspect_gguf
from vram_pooler.kv_cache import calculate_kv_cache_vram
from vram_pooler.llama_spec import benchmark_speculative, sweep_ngram_draft_max
from vram_pooler.ollama_bench import benchmark_model, is_server_running, list_models
from vram_pooler.orchestrator import benchmark_bandwidth, benchmark_streaming_bandwidth, recommend_layers
from vram_pooler.router import AdaptiveModelRouter, select_installed_model
from vram_pooler.roofline import QUANTIZATION_ORDER, roofline_report
from vram_pooler.spec_router import AdaptiveSpecStack, benchmark_adaptive_router
from vram_pooler.tuner import tune_model

console = Console()


@click.group()
def main():
    """Universal Cross-Vendor VRAM Pooling and AI Memory Orchestration"""
    pass


def _print_roofline(res: dict):
    table = Table(title=f"Roofline Feasibility: {res['model_params_b']}B @ {res['quantization']}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    keys = [
        "weight_footprint_gb",
        "kv_cache_gb",
        "total_memory_required_gb",
        "system_ram_total_gb",
        "system_ram_available_gb",
        "discrete_vram_total_gb",
        "usable_total_memory_gb",
        "usable_available_memory_gb",
        "fits_in_total_memory",
        "fits_in_available_memory",
        "memory_bandwidth_gbps",
        "bandwidth_source",
        "theoretical_max_tps",
        "estimated_tokens_per_sec",
        "target_tps",
        "bandwidth_needed_for_target_gbps",
        "absolute_min_bandwidth_for_target_gbps",
        "bandwidth_shortfall_factor",
        "target_met",
        "theoretically_feasible",
        "best_quantization_that_fits",
    ]
    for key in keys:
        if key in res:
            table.add_row(key, str(res[key]))
    console.print(table)
    if res.get("target_met"):
        console.print(f"\n[bold green]{res['verdict']}[/bold green]")
    else:
        console.print(f"\n[bold red]{res['verdict']}[/bold red]")
        for blocker in res.get("blockers", []):
            console.print(f"  [yellow]- {blocker}[/yellow]")


@main.command()
@click.option("--params", default=70.0, help="Model parameters in billions (default: 70B)")
@click.option("--quant", default="Q4_K_M", type=click.Choice(QUANTIZATION_ORDER, case_sensitive=False), help="Quantization type")
@click.option("--target", default=100.0, help="Target tokens per second")
@click.option("--context", default=4096, help="Context length for KV-cache estimate")
def roofline(params, quant, target, context):
    """Honest memory-bandwidth feasibility analysis for a model on this hardware."""
    console.print(f"[bold cyan]=== Roofline Feasibility Analysis ({params}B @ {quant}) ===[/bold cyan]\n")
    with console.status("[bold green]Inspecting hardware and measuring memory bandwidth..."):
        hw = inspect_hardware()
        bw = benchmark_streaming_bandwidth()
        # Approximate KV cache for Llama-3-70B-class GQA (80 layers, 8 KV heads, head_dim 128)
        kv = calculate_kv_cache_vram(params, 80, 8192, 64, context, num_kv_heads=8)["kv_cache_gb"] if params >= 30 else 0.0
        res = roofline_report(
            hw,
            params_b=params,
            quantization=quant,
            measured_bandwidth_gbps=bw,
            target_tps=target,
            kv_cache_gb=kv,
        )
    _print_roofline(res)


@main.command()
@click.option("--params", default=70.0, help="Model parameters in billions")
@click.option("--quant", default="Q4_K_M", help="Quantization type")
@click.option("--target", default=100.0, help="Target tokens per second")
def speed(params, quant, target):
    """Estimate real decode speed for any model size on this host."""
    console.print(f"[bold cyan]=== Hardware-Adaptive Speed Estimate ({params}B, {quant}) ===[/bold cyan]\n")
    with console.status("[bold green]Inspecting hardware and measuring memory bandwidth..."):
        res = realistic_hardware_acceleration(params, target, quant)
    table = Table(title="Hardware & Inference Roofline")
    table.add_column("Parameter")
    table.add_column("Value", justify="right")
    for key, value in res.items():
        if key in ("blockers", "estimated_footprint_other_quants", "gpus", "best_fitting_estimate"):
            continue
        table.add_row(str(key), str(value))
    console.print(table)
    for blocker in res.get("blockers", []):
        console.print(f"  [yellow]- {blocker}[/yellow]")


@main.command()
@click.option("--context", default=32768, help="Target context length in tokens")
@click.option("--params", default=70.0, help="Model parameters in billions")
@click.option("--kv-heads", default=None, type=int, help="Number of KV heads (for GQA models, e.g. 8 for Llama-3-70B)")
def kv_cache(context, params, kv_heads):
    """Calculate exact KV-cache memory overhead for long contexts."""
    console.print(f"[bold cyan]=== KV-Cache Context Analyzer ({context} tokens) ===[/bold cyan]\n")
    res = calculate_kv_cache_vram(params, 80, 8192, 64, context, num_kv_heads=kv_heads)
    table = Table(title="KV-Cache Memory Footprint (FP16 cache)")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for key, value in res.items():
        table.add_row(str(key), str(value))
    console.print(table)


@main.command()
@click.option("--port", default=8000, help="Port to run FastAPI server")
def api(port):
    """Launch the FastAPI hardware/cluster analysis server."""
    import uvicorn

    console.print(f"[bold cyan]Launching vram-pooler API server on port {port}...[/bold cyan]")
    uvicorn.run("vram_pooler.api:app", host="0.0.0.0", port=port, reload=False)


@main.command()
@click.option("--model", default="llama3.2:1b", help="Model to pull and benchmark with Ollama")
@click.option("--pull/--no-pull", default=False, help="Pull the model first if missing")
@click.option("--num-predict", default=64, help="Tokens to generate")
@click.option("--host", default=None, help="Ollama server URL")
def ollama_bench(model, pull, num_predict, host):
    """Run a real token-generation benchmark against a local Ollama server."""
    if not is_server_running(host=host):
        console.print("[bold red]Ollama server is not reachable. Start 'ollama serve' first.[/bold red]")
        raise SystemExit(1)
    if pull:
        from vram_pooler.ollama_bench import pull_model

        console.print(f"[cyan]Pulling {model} ...[/cyan]")
        pull_result = pull_model(model, host=host)
        if not pull_result.get("ok"):
            console.print(f"[bold red]Pull failed: {pull_result.get('error')}[/bold red]")
            raise SystemExit(1)
    console.print(f"[bold cyan]=== Real Ollama Benchmark ({model}) ===[/bold cyan]\n")
    res = benchmark_model(model, num_predict=num_predict, host=host)
    if not res.get("ok"):
        console.print(f"[bold red]Benchmark failed: {res.get('error')}[/bold red]")
        raise SystemExit(1)
    table = Table(title="Measured Ollama Metrics")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for key, value in res.items():
        if key in ("response",):
            continue
        table.add_row(str(key), str(value))
    console.print(table)
    console.print(f"\n[bold green]Measured decode speed: {res['decode_tokens_per_sec']} tokens/sec[/bold green]")


@main.command()
@click.option("--model", default="smollm2:135m", help="Model to benchmark")
@click.option("--reps", default=3, type=int, help="Number of timed repetitions")
@click.option("--num-predict", default=64, type=int, help="Tokens per run")
@click.option("--num-ctx", default=2048, type=int, help="Context size")
@click.option("--pull/--no-pull", default=False, help="Pull model first if missing")
@click.option("--host", default=None, help="Ollama server URL")
@click.option("--model-size-gb", default=None, type=float, help="Known GGUF footprint for roofline calibration")
@click.option("--output", default=None, help="Optional JSON output path")
def ollama_suite(model, reps, num_predict, num_ctx, pull, host, model_size_gb, output):
    """Run repeated real Ollama benchmarks with statistics and roofline calibration."""
    res = run_suite(
        model,
        repetitions=reps,
        num_predict=num_predict,
        num_ctx=num_ctx,
        host=host,
        pull=pull,
    )
    if not res.get("ok"):
        console.print(f"[bold red]Suite failed: {res.get('error')}[/bold red]")
        raise SystemExit(1)
    table = Table(title=f"Repeated Benchmark Suite ({model}, {reps} runs)")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for key in ("median", "mean", "min", "max", "stdev"):
        table.add_row(f"decode tok/s {key}", str(res["decode_tokens_per_sec"][key]))
    table.add_row("prefill tok/s median", str(res["prefill_tokens_per_sec"]["median"]))
    table.add_row("total wall seconds", str(res["total_wall_seconds"]))
    console.print(table)
    if model_size_gb:
        cal = calibrate_with_roofline(
            res, model_size_gb=model_size_gb, measured_bandwidth_gbps=benchmark_streaming_bandwidth()
        )
        cal_table = Table(title="Roofline Calibration")
        cal_table.add_column("Metric")
        cal_table.add_column("Value", justify="right")
        for k, v in cal.items():
            if k != "ok":
                cal_table.add_row(str(k), str(v))
        console.print(cal_table)
    if output:
        import json

        with open(output, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        console.print(f"Saved full results to {output}")


@main.command()
@click.option("--model", default="llama3.2:3b", help="Model to tune")
@click.option("--reps", default=2, type=int, help="Repetitions per setting")
@click.option("--num-predict", default=48, type=int, help="Tokens per run")
@click.option("--host", default=None, help="Ollama server URL")
def tune(model, reps, num_predict, host):
    """Sweep Ollama thread/context settings to find the fastest measured config."""
    res = tune_model(model, repetitions=reps, num_predict=num_predict, host=host)
    if not res.get("ok"):
        console.print(f"[bold red]Tune failed: {res.get('error')}[/bold red]")
        raise SystemExit(1)
    table = Table(title=f"Speed Tuner ({model})")
    table.add_column("Setting")
    table.add_column("Decode tok/s", justify="right")
    table.add_row("baseline (auto threads)", str(res["baseline_decode_tps"]))
    for row in res["thread_sweep"]:
        if "decode_tps" in row:
            table.add_row(f"num_thread={row['num_thread']}", str(row["decode_tps"]))
    for row in res["context_sweep"]:
        if "decode_tps" in row:
            table.add_row(f"num_ctx={row['num_ctx']}", str(row["decode_tps"]))
    console.print(table)
    console.print(
        f"[bold green]Best:[/bold green] {res['best_config']} — "
        f"{res['speedup_vs_default']}x vs default. Options: {res['best_options']}"
    )


@main.command()
@click.option("--prompt", required=True, help="Prompt to classify")
@click.option("--fast-model", default="smollm2:135m")
@click.option("--strong-model", default="llama3.2:3b")
@click.option("--threshold", default=0.45, type=float)
def route(prompt, fast_model, strong_model, threshold):
    """Show which model the adaptive mixture-of-models router would pick."""
    router = AdaptiveModelRouter(
        fast_model=fast_model,
        strong_model=strong_model,
        difficulty_threshold=threshold,
    )
    console.print_json(data=router.choose_model(prompt))


@main.command()
@click.option("--prompt", required=True, help="Prompt to run offline")
@click.option("--model", default=None, help="Force a specific installed model")
@click.option("--num-predict", default=128, type=int)
@click.option("--num-ctx", default=2048, type=int)
@click.option("--threshold", default=0.45, type=float)
@click.option("--timeout", default=300.0, type=float)
@click.option("--host", default=None)
def ask(prompt, model, num_predict, num_ctx, threshold, timeout, host):
    """Run AI offline using only already-installed local models (no downloads)."""
    if not is_server_running(host=host):
        console.print("[bold red]No local Ollama server is running.[/bold red]")
        raise SystemExit(1)
    installed = list_models(host=host)
    if not installed:
        console.print("[bold red]No local models installed; this command never downloads.[/bold red]")
        raise SystemExit(1)
    if model:
        names = {m["name"] for m in installed}
        if model not in names:
            console.print(f"[bold red]Model {model!r} is not installed. Installed: {sorted(names)}[/bold red]")
            raise SystemExit(1)
        decision = {"route": "forced", "difficulty": 0.0, "reasons": ["forced"]}
    else:
        decision = select_installed_model(prompt, installed, threshold=threshold)
        model = decision["model"]
    router = AdaptiveModelRouter(fast_model=model, strong_model=model, host=host)
    try:
        res = router.generate(
            prompt,
            force_model=model,
            num_predict=num_predict,
            num_ctx=num_ctx,
            timeout=timeout,
        )
    except Exception as exc:
        console.print(f"[bold red]Generation failed: {type(exc).__name__}: {exc}[/bold red]")
        raise SystemExit(1)
    console.print(
        f"offline local model: {res['model_used']} | route={decision.get('route')} | "
        f"difficulty={decision.get('difficulty')}",
        style="bold cyan",
        markup=False,
    )
    console.print(res["response"], markup=False)
    console.print(
        f"\nmeasured: {res['tokens_generated']} tokens in {res['wall_seconds']}s wall | "
        f"decode {res['decode_tokens_per_sec']} tok/s | downloaded_anything=False",
        style="bold green",
        markup=False,
    )


@main.command()
@click.option("--params", default=70.0, type=float, help="Model parameters in billions")
@click.option("--quant", default="Q4_K_M", type=click.Choice(QUANTIZATION_ORDER, case_sensitive=False))
@click.option("--target", default=100.0, type=float, help="Target tokens/sec")
@click.option("--output", default=None, help="Optional Markdown output path")
def doctor(params, quant, target, output):
    """End-to-end local LLM hardware diagnosis report."""
    models = []
    if is_server_running():
        try:
            models = list_models()
        except Exception:
            models = []
    report = build_doctor_report(
        target_tps=target, params_b=params, quantization=quant.upper(), ollama_models=models
    )
    md = format_doctor_markdown(report)
    console.print(md)
    if output:
        with open(output, "w", encoding="utf-8") as fh:
            fh.write(md)
        console.print(f"\nSaved Markdown report to {output}")


@main.command()
@click.option("--model", required=True, help="Path to target GGUF")
@click.option("--server", default=None, help="Path to llama-server binary")
@click.option("--threads", default=4, type=int)
@click.option("--ctx", default=2048, type=int)
@click.option("--port", default=8085, type=int, help="Router listen port")
@click.option("--baseline-port", default=8091, type=int)
@click.option("--spec-port", default=8092, type=int)
@click.option("--ngram-draft-max", default=4, type=int)
@click.option("--state-file", default=None, help="JSON file to persist learned acceptance stats")
def spec_serve(model, server, threads, ctx, port, baseline_port, spec_port, ngram_draft_max, state_file):
    """Serve an adaptive baseline/ngram-spec router (loads target model twice)."""
    console.print("[bold cyan]Starting adaptive self-speculation stack...[/bold cyan]")
    try:
        with AdaptiveSpecStack(
            model,
            server_path=server,
            threads=threads,
            ctx=ctx,
            baseline_port=baseline_port,
            spec_port=spec_port,
            proxy_port=port,
            ngram_draft_max=ngram_draft_max,
            state_path=state_file,
        ) as stack:
            console.print(
                f"[bold green]Router ready[/bold green] at http://127.0.0.1:{stack.proxy_port} "
                f"(baseline:{stack.baseline_port}, ngram-spec:{stack.spec_port})"
            )
            if state_file:
                console.print(f"Acceptance state persisted at: {state_file}", markup=False)
            console.print("Supports /completion, /v1/completions, /v1/chat/completions. Press Ctrl+C to stop.")
            import time as _time

            while True:
                _time.sleep(1)
    except KeyboardInterrupt:
        console.print("\nStopped.")
    except Exception as exc:
        console.print(f"[bold red]Failed to start adaptive stack: {type(exc).__name__}: {exc}[/bold red]")
        raise SystemExit(1)


@main.command()
@click.option("--model", required=True, help="Path to target GGUF")
@click.option("--server", default=None, help="Path to llama-server binary")
@click.option("--reps", default=2, type=int)
@click.option("--num-predict", default=128, type=int)
@click.option("--threads", default=4, type=int)
@click.option("--ctx", default=2048, type=int)
@click.option("--port", default=8085, type=int)
@click.option("--baseline-port", default=8091, type=int)
@click.option("--spec-port", default=8092, type=int)
@click.option("--ngram-draft-max", default=4, type=int)
@click.option("--state-file", default=None, help="Optional JSON file for acceptance stats")
@click.option("--output", default=None)
def spec_router_bench(model, server, reps, num_predict, threads, ctx, port, baseline_port, spec_port, ngram_draft_max, state_file, output):
    """Benchmark the adaptive baseline/ngram-spec router end-to-end."""
    res = benchmark_adaptive_router(
        model,
        repetitions=reps,
        n_predict=num_predict,
        threads=threads,
        ctx=ctx,
        server_path=server,
        baseline_port=baseline_port,
        spec_port=spec_port,
        proxy_port=port,
        ngram_draft_max=ngram_draft_max,
        state_path=state_file,
    )
    if not res.get("ok"):
        console.print(f"[bold red]Adaptive router benchmark failed: {res.get('error')}[/bold red]")
        raise SystemExit(1)
    table = Table(title="Adaptive Self-Speculation Router Benchmark")
    table.add_column("Prompt")
    table.add_column("Route")
    table.add_column("Median tok/s", justify="right")
    table.add_column("Acceptance", justify="right")
    table.add_column("Routes seen")
    for name, stats in res["results"].items():
        if name.startswith("_"):
            continue
        table.add_row(
            name,
            stats["route"],
            str(stats["predicted_tps_median"]),
            str(stats["acceptance_rate"]),
            ",".join(stats.get("routes_seen", [])),
        )
    console.print(table)
    if output:
        import json

        with open(output, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        console.print(f"Saved full results to {output}")


@main.command()
@click.option("--model", required=True, help="Path to target GGUF")
@click.option("--server", default=None, help="Path to llama-server binary")
@click.option("--draft-max", default="4,8,16,32", help="Comma-separated n_max values")
@click.option("--reps", default=1, type=int)
@click.option("--num-predict", default=128, type=int)
@click.option("--threads", default=4, type=int)
@click.option("--ctx", default=2048, type=int)
@click.option("--port", default=8084, type=int)
@click.option("--output", default=None)
def spec_sweep(model, server, draft_max, reps, num_predict, threads, ctx, port, output):
    """Sweep ngram-simple draft length (n_max) across prompts."""
    values = [int(x) for x in draft_max.split(",") if x.strip()]
    res = sweep_ngram_draft_max(
        model,
        draft_max_values=values,
        server_path=server,
        repetitions=reps,
        n_predict=num_predict,
        threads=threads,
        ctx=ctx,
        port=port,
    )
    if not res.get("ok"):
        console.print(f"[bold red]Ngram draft sweep failed: {res.get('error')}[/bold red]")
        raise SystemExit(1)
    table = Table(title="Ngram Draft Length Sweep")
    table.add_column("n_max")
    table.add_column("Prompt")
    table.add_column("Median tok/s", justify="right")
    table.add_column("Acceptance", justify="right")
    for value in values:
        entry = res["results"][str(value)]
        if not entry.get("ok"):
            table.add_row(str(value), "ERROR", entry.get("error", ""), "")
            continue
        for name, stats in entry["results"].items():
            table.add_row(
                str(value),
                name,
                str(stats["predicted_tps_median"]),
                str(stats["acceptance_rate_median"]),
            )
    console.print(table)
    if output:
        import json

        with open(output, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        console.print(f"Saved full results to {output}")


@main.command()
@click.option("--model", required=True, help="Path to target GGUF")
@click.option("--draft-model", default=None, help="Optional draft GGUF")
@click.option("--server", default=None, help="Path to llama-server binary")
@click.option("--reps", default=2, type=int)
@click.option("--num-predict", default=128, type=int)
@click.option("--threads", default=4, type=int)
@click.option("--ctx", default=2048, type=int)
@click.option("--port", default=8084, type=int)
@click.option("--output", default=None)
def spec_bench(model, draft_model, server, reps, num_predict, threads, ctx, port, output):
    """Benchmark llama.cpp speculative decoding (baseline/ngram/draft)."""
    res = benchmark_speculative(
        model,
        server_path=server,
        draft_model=draft_model,
        repetitions=reps,
        n_predict=num_predict,
        threads=threads,
        ctx=ctx,
        port=port,
    )
    if not res.get("ok"):
        console.print(f"[bold red]Speculative benchmark failed: {res.get('error')}[/bold red]")
        raise SystemExit(1)
    table = Table(title="Speculative Decoding Benchmark (llama.cpp)")
    table.add_column("Mode")
    table.add_column("Prompt")
    table.add_column("Median tok/s", justify="right")
    table.add_column("Draft acceptance", justify="right")
    for mode, data in res["results"].items():
        if not data.get("ok"):
            console.print(f"[red]{mode}: {data.get('error')}[/red]")
            continue
        for pname, stats in data["results"].items():
            table.add_row(mode, pname, str(stats["predicted_tps_median"]), str(stats["acceptance_rate_median"]))
    console.print(table)
    if res.get("speedups_vs_baseline"):
        console.print(f"[bold green]Speedups vs baseline:[/bold green] {res['speedups_vs_baseline']}")
    if output:
        import json

        with open(output, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        console.print(f"Saved full results to {output}")


@main.command()
@click.option("--host", default=None, help="Ollama server URL")
def ollama_models(host):
    """List locally installed Ollama models."""
    if not is_server_running(host=host):
        console.print("[bold red]Ollama server is not reachable.[/bold red]")
        raise SystemExit(1)
    models = list_models(host=host)
    if not models:
        console.print("[yellow]No Ollama models installed.[/yellow]")
        return
    table = Table(title="Installed Ollama Models")
    table.add_column("Name")
    table.add_column("Size (GB)", justify="right")
    table.add_column("Parameters")
    table.add_column("Quantization")
    for m in models:
        table.add_row(str(m["name"]), str(m["size_gb"]), str(m["parameter_size"]), str(m["quantization_level"]))
    console.print(table)


@main.command()
@click.option("--model-size", default=32.0, help="Estimated model size in GB")
def cluster(model_size):
    """Plan tensor sharding across explicit cluster nodes (allocation planning only)."""
    console.print("[bold cyan]=== Cluster Tensor Sharding Plan ===[/bold cyan]\n")
    orch = VRAMClusterOrchestrator()
    # Example planning nodes; this does not connect to or measure these machines.
    orch.register_node(VRAMClusterNode("node-1", "127.0.0.1", 8990, 24.0))
    orch.register_node(VRAMClusterNode("node-2", "127.0.0.1", 8991, 24.0))
    plan = orch.distribute_tensor(model_size)
    table = Table(title=f"Sharding Plan (Model: {model_size} GB) - illustrative nodes")
    table.add_column("Node ID")
    table.add_column("Host")
    table.add_column("Shard Capacity (GB)", justify="right")
    for shard in plan["shards"]:
        table.add_row(shard["node_id"], shard["host"], str(shard["sharded_gb"]))
    console.print(table)
    console.print(f"\nFully pooled: {plan['fully_pooled']} (allocated {plan['successfully_allocated_gb']} GB)")


@main.command()
@click.option("--model-size", default=13.0, help="Estimated model size in GB")
def inspect(model_size):
    """Inspect hardware, benchmark memory bandwidth, and recommend model placement."""
    console.print("[bold cyan]=== VRAM Pooler & AI Memory Orchestration ===[/bold cyan]\n")
    with console.status("[bold green]Inspecting hardware and memory resources..."):
        hw = inspect_hardware()
        bw = benchmark_bandwidth()
        sbw = benchmark_streaming_bandwidth()
        rec = recommend_layers(model_size, hw)

    sys_table = Table(title="System Memory (RAM)")
    sys_table.add_column("Total (GB)", justify="right")
    sys_table.add_column("Available (GB)", justify="right")
    sys_table.add_column("Usage %", justify="right")
    sys = hw["system"]
    sys_table.add_row(str(sys["total_gb"]), str(sys["available_gb"]), f"{sys['percent']}%")
    console.print(sys_table)

    console.print(f"CPU: {hw.get('cpu', {}).get('name', 'Unknown')} ({hw.get('cpu', {}).get('logical_cores', '?')} logical cores)")

    gpu_table = Table(title="GPU Inventory")
    gpu_table.add_column("Vendor")
    gpu_table.add_column("Model")
    gpu_table.add_column("VRAM (GB)", justify="right")
    gpu_table.add_column("Integrated")
    for g in hw["gpus"]:
        gpu_table.add_row(
            str(g["vendor"]),
            str(g["name"]),
            str(g["vram_total_gb"]),
            str(g.get("integrated", False)),
        )
    console.print(gpu_table)
    if not hw["gpus"]:
        console.print("[yellow]No GPU adapters detected (CPU only).[/yellow]")

    console.print(f"\n[bold]Measured memory copy bandwidth (read+write):[/bold] {bw} GB/s")
    console.print(f"[bold]Measured streaming bandwidth (read+FMA, decode proxy):[/bold] {sbw} GB/s")
    console.print(f"\n[bold green]Placement Recommendation (Model Size: {model_size} GB):[/bold green]")
    console.print(f"  * Strategy: [yellow]{rec['strategy']}[/yellow]")
    console.print(f"  * GPU Layer Allocation: {rec['gpu_layers_pct']}%")
    console.print(f"  * CPU Offload Required: {rec['cpu_offload']}")


@main.command()
@click.option("--target", default=20.0, help="Target decode tokens/sec")
@click.option("--memory-budget", default=None, type=float, help="Override memory budget in GB")
@click.option("--show-non-fitting", is_flag=True, help="Also list models that do not fit")
def advise(target, memory_budget, show_non_fitting):
    """Rank popular local models that fit this hardware and estimate real speed."""
    res = advise_models(target_tps=target, memory_budget_gb=memory_budget)
    hw = res["hardware"]
    console.print(
        f"[cyan]CPU:[/cyan] {hw['cpu']}  |  usable memory: "
        f"{hw['usable_total_memory_gb']} GB total / {hw['usable_available_memory_gb']} GB available"
    )
    console.print(
        f"[cyan]Measured bandwidth:[/cyan] {hw['measured_bandwidth_gbps']} GB/s  |  "
        f"largest fit: {res['max_model_that_fits']}"
    )
    table = Table(title=f"Models that fit (target {target} tok/s)")
    table.add_column("Model")
    table.add_column("Params", justify="right")
    table.add_column("Quant")
    table.add_column("Footprint (GB)", justify="right")
    table.add_column("Est. tok/s", justify="right")
    table.add_column("Meets target")
    for r in res["fitting_models"]:
        table.add_row(
            r["model"],
            f"{r['params_b']}B",
            r["quantization"],
            str(r["weight_footprint_gb"]),
            str(r["estimated_tokens_per_sec"]),
            "yes" if r["meets_target_tps"] else "no",
        )
    console.print(table)
    if show_non_fitting and res["non_fitting_models"]:
        console.print("\n[yellow]Does not fit:[/yellow]")
        for r in res["non_fitting_models"]:
            console.print(f"  - {r['model']} ({r['params_b']}B, ~{r['weight_footprint_gb']} GB at Q4_K_M)")


@main.command()
@click.option("--path", required=True, help="Path to a .gguf file")
def gguf_info(path):
    """Inspect a local GGUF file's real header, metadata, and parameter count."""
    try:
        info = inspect_gguf(path)
    except GGUFError as exc:
        console.print(f"[bold red]GGUF error: {exc}[/bold red]")
        raise SystemExit(1)
    info.pop("metadata", None)
    table = Table(title="GGUF Inspection")
    table.add_column("Field")
    table.add_column("Value", justify="right")
    for k, v in info.items():
        table.add_row(str(k), str(v))
    console.print(table)


@main.command()
def bench():
    """Run memory bandwidth benchmark."""
    console.print("[bold cyan]Running memory bandwidth benchmark...[/bold cyan]")
    bw = benchmark_bandwidth()
    sbw = benchmark_streaming_bandwidth()
    console.print(f"[bold green]Measured memory copy bandwidth (read+write):[/bold green] {bw} GB/s")
    console.print(f"[bold green]Measured streaming bandwidth (read+FMA, decode proxy):[/bold green] {sbw} GB/s")


if __name__ == "__main__":
    main()
