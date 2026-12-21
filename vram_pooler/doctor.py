"""
Local LLM hardware doctor: one command that answers
  * What hardware do I have and how much memory is actually usable?
  * What memory bandwidth does it sustain (copy and decode-like streaming)?
  * Can it run a 70B model at 100 tok/s? (truthful roofline verdict)
  * Which real local models fit and roughly how fast will they decode?
  * What are the next concrete commands to run?

All numbers come from live hardware detection and real benchmarks; no simulator.
"""

from __future__ import annotations

import time

from vram_pooler.advisor import advise_models
from vram_pooler.detector import inspect_hardware
from vram_pooler.orchestrator import benchmark_bandwidth, benchmark_streaming_bandwidth
from vram_pooler.roofline import roofline_report


def build_doctor_report(
    *,
    hardware: dict | None = None,
    copy_bandwidth_gbps: float | None = None,
    streaming_bandwidth_gbps: float | None = None,
    target_tps: float = 100.0,
    params_b: float = 70.0,
    quantization: str = "Q4_K_M",
    include_advice: bool = True,
    ollama_models: list | None = None,
) -> dict:
    hw = hardware if hardware is not None else inspect_hardware()
    copy_bw = (
        float(copy_bandwidth_gbps)
        if copy_bandwidth_gbps is not None
        else benchmark_bandwidth()
    )
    stream_bw = (
        float(streaming_bandwidth_gbps)
        if streaming_bandwidth_gbps is not None
        else benchmark_streaming_bandwidth()
    )

    roof = roofline_report(
        hw,
        params_b=params_b,
        quantization=quantization,
        measured_bandwidth_gbps=stream_bw,
        target_tps=target_tps,
    )
    advice = (
        advise_models(hw, bandwidth_gbps=stream_bw, target_tps=20.0)
        if include_advice
        else None
    )

    sections = []
    sections.append(
        {
            "title": "Verdict",
            "lines": [
                f"Target {params_b}B @ {quantization}: "
                f"{'ACHIEVABLE' if roof['target_met'] else 'NOT ACHIEVABLE ON THIS HARDWARE'}",
                f"Estimated decode speed: {roof['estimated_tokens_per_sec']} tok/s "
                f"(theoretical max {roof['theoretical_max_tps']} tok/s)",
                f"Bandwidth needed for {target_tps} tok/s: "
                f"{roof['bandwidth_needed_for_target_gbps']} GB/s; "
                f"measured streaming bandwidth: {stream_bw} GB/s "
                f"({roof['bandwidth_shortfall_factor']}x short)",
            ],
        }
    )

    if advice:
        top = advice["fitting_models"][:5]
        lines = [
            f"Largest model that fits: {advice['max_model_that_fits']}",
            f"Largest meeting 20 tok/s estimate: {advice['largest_meeting_target']}",
        ]
        for r in top:
            lines.append(
                f"{r['model']} ({r['params_b']}B) {r['quantization']} "
                f"{r['weight_footprint_gb']} GB -> ~{r['estimated_tokens_per_sec']} tok/s"
            )
        sections.append({"title": "Model Fitting and Speed Estimates", "lines": lines})

    if ollama_models:
        lines = [
            f"{m['name']} | {m['size_gb']} GB | {m.get('parameter_size','')} | "
            f"{m.get('quantization_level','')}"
            for m in ollama_models
        ]
        sections.append({"title": "Installed Ollama Models", "lines": lines})

    return {
        "ok": True,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": hw,
        "copy_bandwidth_gbps": round(copy_bw, 2),
        "streaming_bandwidth_gbps": round(stream_bw, 2),
        "roofline": roof,
        "advice": advice,
        "ollama_models": ollama_models or [],
        "sections": sections,
        "next_steps": [
            "Run 'tune --model <model>' to sweep thread/context settings for your model.",
            "Run 'ollama-suite --model <model> --reps 3' to measure real decode speed.",
            "For repetitive outputs, try 'spec-bench --model <gguf>' (ngram self-speculation).",
        ],
    }


def format_doctor_markdown(report: dict) -> str:
    hw = report["hardware"]
    cpu = hw.get("cpu", {})
    sysmem = hw.get("system", {})
    out = []
    out.append("# Local LLM Hardware Doctor Report")
    out.append("")
    out.append(f"Generated: {report['generated_at']}")
    out.append("")
    out.append("## Hardware")
    out.append("")
    out.append(f"- CPU: {cpu.get('name', 'Unknown')} "
               f"({cpu.get('physical_cores', '?')} physical / {cpu.get('logical_cores', '?')} logical)")
    out.append(f"- RAM: {sysmem.get('total_gb', 0)} GB total, {sysmem.get('available_gb', 0)} GB available")
    gpus = hw.get("gpus", [])
    if not gpus:
        out.append("- GPU: none detected (CPU only)")
    else:
        for g in gpus:
            out.append(
                f"- GPU: {g.get('name')} ({g.get('vendor')}), {g.get('vram_total_gb')} GB, "
                f"integrated={g.get('integrated')}"
            )
    out.append("")
    out.append("## Measured Memory Bandwidth")
    out.append("")
    out.append(f"- Copy (read+write): {report['copy_bandwidth_gbps']} GB/s")
    out.append(f"- Streaming (read+FMA, decode proxy): {report['streaming_bandwidth_gbps']} GB/s")
    out.append("")
    for section in report["sections"]:
        out.append(f"## {section['title']}")
        out.append("")
        for line in section["lines"]:
            out.append(f"- {line}")
        out.append("")
    out.append("## Next Steps")
    out.append("")
    for step in report["next_steps"]:
        out.append(f"- {step}")
    out.append("")
    return "\n".join(out)
