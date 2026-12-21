"""
Adaptive local model router ("mixture of models" at the system level).

A small, fast model handles simple prompts at high tokens/s, while a larger,
stronger model handles prompts that look like code, math, multi-step reasoning,
or long/complex questions.  This is classic cascade routing applied locally —
not a new neural architecture, and it is reported honestly as such.

Real measured baseline on the reference laptop (Ollama, 4 threads for 3B):
  smollm2:135m  ~98 tok/s
  qwen2.5:0.5b  ~63 tok/s
  llama3.2:1b   ~23 tok/s
  llama3.2:3b   ~14 tok/s
"""

from __future__ import annotations

import re
import time

from vram_pooler.ollama_bench import request_json


def select_installed_model(prompt: str, installed_models: list, threshold: float = 0.45) -> dict:
    """
    Choose an already-installed model without downloading anything.

    Uses the router difficulty score: simple prompts get the smallest installed
    model (fastest), complex prompts get the largest installed model (strongest).
    """
    models = [m for m in installed_models if m.get("name")]
    if not models:
        return {"ok": False, "error": "No local models installed; running AI requires weights from somewhere."}
    scored = AdaptiveModelRouter.score_prompt(prompt)
    ordered = sorted(models, key=lambda m: float(m.get("size_gb", 0.0)))
    use_strong = scored["score"] >= threshold
    chosen = ordered[-1] if use_strong else ordered[0]
    return {
        "ok": True,
        "model": chosen["name"],
        "route": "strong" if use_strong else "fast",
        "difficulty": scored["score"],
        "reasons": scored["reasons"],
        "installed_count": len(ordered),
        "downloaded_anything": False,
    }


class AdaptiveModelRouter:
    def __init__(
        self,
        fast_model: str = "smollm2:135m",
        strong_model: str = "llama3.2:3b",
        difficulty_threshold: float = 0.45,
        host: str | None = None,
        strong_options: dict | None = None,
    ):
        self.fast_model = fast_model
        self.strong_model = strong_model
        self.difficulty_threshold = float(difficulty_threshold)
        self.host = host
        self.strong_options = strong_options or {}

    @staticmethod
    def score_prompt(prompt: str) -> dict:
        """Heuristic 0..1 difficulty score with human-readable reasons."""
        text = (prompt or "").strip()
        low = text.lower()
        score = 0.0
        reasons = []

        if len(text) > 500:
            score += 0.35
            reasons.append("long prompt (>500 chars)")
        elif len(text) > 220:
            score += 0.2
            reasons.append("medium-long prompt (>220 chars)")

        code_re = r"(```|def |class |function |import |return |#include|select .* from|error:|traceback)"
        if re.search(code_re, low):
            score += 0.35
            reasons.append("code/syntax detected")

        if re.search(r"(\bprove\b|\bderive\b|\bintegral\b|\btheorem\b|\bmatrix\b|\bequation\b|solve for)", low):
            score += 0.3
            reasons.append("math/reasoning keyword")

        if re.search(r"(\bstep[- ]by[- ]step\b|\bexplain why\b|\banaly[sz]e\b|\bcompare\b|\btrade-?offs?\b|\bdesign\b|\barchitecture\b|\bdebug\b)", low):
            score += 0.2
            reasons.append("analytical/reasoning keyword")

        if re.search(r"(\bwrite (a|an|the) |\bcreate a |\bimplement |\brefactor\b|\boptimize\b)", low):
            score += 0.15
            reasons.append("generation/coding request")

        if text.count("?") >= 2:
            score += 0.1
            reasons.append("multiple questions")

        score = round(min(1.0, score), 3)
        return {"score": score, "reasons": reasons or ["short/simple prompt"]}

    def choose_model(self, prompt: str) -> dict:
        scored = self.score_prompt(prompt)
        use_strong = scored["score"] >= self.difficulty_threshold
        return {
            "model": self.strong_model if use_strong else self.fast_model,
            "route": "strong" if use_strong else "fast",
            "difficulty": scored["score"],
            "reasons": scored["reasons"],
            "threshold": self.difficulty_threshold,
        }

    def generate(
        self,
        prompt: str,
        *,
        force_model: str | None = None,
        num_predict: int = 128,
        num_ctx: int = 2048,
        temperature: float = 0.7,
        timeout: float = 600.0,
    ) -> dict:
        """Route and generate with a real Ollama call; returns model and timings."""
        decision = self.choose_model(prompt)
        model = force_model or decision["model"]
        options = {"num_predict": int(num_predict), "num_ctx": int(num_ctx), "temperature": temperature}
        if model == self.strong_model:
            options.update(self.strong_options)
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        started = time.perf_counter()
        result = request_json("/api/generate", payload=payload, timeout=timeout, host=self.host)
        eval_count = int(result.get("eval_count") or 0)
        eval_duration_ns = float(result.get("eval_duration") or 0.0)
        decode_tps = round(eval_count / (eval_duration_ns / 1e9), 2) if eval_count and eval_duration_ns else 0.0
        return {
            "ok": True,
            "response": result.get("response", ""),
            "model_used": model,
            "route": "forced" if force_model else decision["route"],
            "difficulty": decision["difficulty"],
            "reasons": decision["reasons"],
            "tokens_generated": eval_count,
            "decode_tokens_per_sec": decode_tps,
            "wall_seconds": round(time.perf_counter() - started, 3),
            "measured": True,
        }
