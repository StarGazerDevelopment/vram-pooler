"""Dependency-light test suite for the rebuilt, honest vram-pooler core."""

import unittest

from vram_pooler.accelerator import realistic_hardware_acceleration
from vram_pooler.cluster import VRAMClusterNode, VRAMClusterOrchestrator
from vram_pooler.detector import inspect_hardware
from vram_pooler.doctor import build_doctor_report, format_doctor_markdown
from vram_pooler.holographic import Holographic70BEngine
from vram_pooler.kv_cache import calculate_kv_cache_vram
from vram_pooler.optimizer import optimize_tensor_placement
from vram_pooler.orchestrator import benchmark_bandwidth, recommend_layers
from vram_pooler.real_accelerator import optimize_real_local_inference, parse_params_b
from vram_pooler.roofline import (
    analyze_model,
    best_fitting_quantization,
    estimate_footprint_gb,
    estimate_tokens_per_sec,
    roofline_report,
)
from vram_pooler.standalone_70b import Standalone70BAccelerator
from vram_pooler.cluster_mesh import ClusterMeshNetwork
from vram_pooler import ollama_bench
from vram_pooler.advisor import advise_models
from vram_pooler.benchmark_suite import calibrate_with_roofline, summarize_samples
from vram_pooler.gguf import GGUFError, inspect_gguf_bytes
from vram_pooler.llama_spec import build_server_args, benchmark_speculative
from vram_pooler.spec_router import (
    AcceptanceTracker,
    classify_prompt,
    extract_prompt_text,
    prompt_class,
    start_proxy,
)
from vram_pooler.router import AdaptiveModelRouter, select_installed_model
from vram_pooler.tuner import recommended_thread_candidates


class TestDetector(unittest.TestCase):
    def test_inspect_hardware(self):
        hw = inspect_hardware()
        self.assertIn("system", hw)
        self.assertIn("gpus", hw)
        self.assertIn("cpu", hw)
        self.assertGreater(hw["system"]["total_gb"], 0)
        self.assertIsInstance(hw["gpus"], list)

    def test_no_fake_gpus(self):
        # Detection must never invent a GPU that isn't reported by the OS.
        hw = inspect_hardware()
        for g in hw["gpus"]:
            self.assertNotIn("fallback", str(g.get("name", "")).lower())


class TestMemory(unittest.TestCase):
    def test_benchmark_bandwidth(self):
        bw = benchmark_bandwidth(sample_mb=32, runs=1)
        self.assertIsInstance(bw, float)
        self.assertGreater(bw, 0.0)

    def test_benchmark_streaming_bandwidth(self):
        from vram_pooler.orchestrator import benchmark_streaming_bandwidth

        sbw = benchmark_streaming_bandwidth(sample_mb=32, runs=1)
        self.assertIsInstance(sbw, float)
        self.assertGreater(sbw, 0.0)

    def test_recommend_layers(self):
        hw = {
            "system": {"total_gb": 32.0, "available_gb": 16.0, "percent": 50.0},
            "gpus": [
                {
                    "vendor": "TestGPU",
                    "name": "Mock GPU",
                    "vram_total_gb": 8.0,
                    "vram_free_gb": 8.0,
                    "integrated": False,
                }
            ],
        }
        rec = recommend_layers(7.0, hw)
        self.assertEqual(rec["gpu_layers_pct"], 100)
        self.assertTrue(rec["fits_in_memory"])

        rec_large = recommend_layers(16.0, hw)
        self.assertEqual(rec_large["gpu_layers_pct"], 50)
        self.assertTrue(rec_large["fits_in_memory"])

        rec_impossible = recommend_layers(100.0, hw)
        self.assertFalse(rec_impossible["fits_in_memory"])
        self.assertIn("Impossible", rec_impossible["strategy"])

    def test_integrated_gpu_not_double_counted(self):
        hw = {
            "system": {"total_gb": 16.0, "available_gb": 8.0, "percent": 50.0},
            "gpus": [
                {
                    "vendor": "AMD",
                    "name": "Radeon Integrated",
                    "vram_total_gb": 2.0,
                    "vram_free_gb": 2.0,
                    "integrated": True,
                }
            ],
        }
        rec = recommend_layers(10.0, hw)
        self.assertEqual(rec["total_vram_gb"], 0.0)
        self.assertEqual(rec["usable_memory_gb"], 8.0)


class TestRoofline(unittest.TestCase):
    def test_footprint_quantization_scaling(self):
        self.assertGreater(
            estimate_footprint_gb(70.0, "Q8_0"), estimate_footprint_gb(70.0, "Q4_K_M")
        )
        self.assertGreater(
            estimate_footprint_gb(70.0, "Q4_K_M"), estimate_footprint_gb(70.0, "Q2_K")
        )
        # 70B Q4_K_M is roughly 40 GiB
        self.assertTrue(38.0 < estimate_footprint_gb(70.0, "Q4_K_M") < 45.0)

    def test_tokens_per_sec_formula(self):
        tps = estimate_tokens_per_sec(40.0, 1000.0, efficiency=0.65)
        self.assertAlmostEqual(tps, 16.25, places=2)

    def test_70b_100tps_is_not_met_on_consumer_cpu(self):
        hw = {
            "system": {"total_gb": 14.0, "available_gb": 10.0, "percent": 30.0},
            "gpus": [],
        }
        res = roofline_report(
            hw,
            params_b=70.0,
            quantization="Q4_K_M",
            measured_bandwidth_gbps=30.0,
            target_tps=100.0,
        )
        self.assertFalse(res["target_met"])
        self.assertFalse(res["fits_in_available_memory"])
        self.assertFalse(res["theoretically_feasible"])
        self.assertLess(res["estimated_tokens_per_sec"], 1.0)
        self.assertGreater(res["bandwidth_needed_for_target_gbps"], 3000.0)
        self.assertTrue(res["blockers"])
        self.assertIsNone(res["best_quantization_that_fits"])

    def test_feasible_case_is_reported_feasible(self):
        # Multi-GPU H200/B200-class aggregate bandwidth with huge memory:
        # target should be met.
        res = analyze_model(
            70.0,
            quantization="Q4_K_M",
            memory_budget_gb=200.0,
            total_memory_gb=200.0,
            bandwidth_gbps=8000.0,
            target_tps=100.0,
        )
        self.assertTrue(res["fits_in_available_memory"])
        self.assertTrue(res["target_met"])
        self.assertTrue(res["theoretically_feasible"])

    def test_best_fitting_quantization(self):
        self.assertIsNone(best_fitting_quantization(70.0, 13.0))
        self.assertEqual(best_fitting_quantization(70.0, 200.0), "F16")
        q = best_fitting_quantization(70.0, 50.0)
        self.assertIsNotNone(q)
        self.assertLessEqual(estimate_footprint_gb(70.0, q), 50.0)


class TestClusterAndOptimizer(unittest.TestCase):
    def test_cluster_sharding(self):
        orch = VRAMClusterOrchestrator()
        orch.register_node(VRAMClusterNode("node-1", "127.0.0.1", 8000, 16.0))
        plan = orch.distribute_tensor(10.0)
        self.assertTrue(plan["fully_pooled"])
        self.assertEqual(plan["successfully_allocated_gb"], 10.0)

    def test_optimizer(self):
        nodes = [VRAMClusterNode("n1", "127.0.0.1", 8000, 24.0)]
        res = optimize_tensor_placement(70.0, nodes)
        self.assertIn("recommended_precision", res)
        self.assertFalse(res["fits_in_vram"])

    def test_kv_cache(self):
        res = calculate_kv_cache_vram(7.0, 32, 4096, 32, 4096)
        self.assertIn("kv_cache_gb", res)
        self.assertGreater(res["total_required_vram_gb"], 0)

    def test_gqa_kv_cache_smaller(self):
        mha = calculate_kv_cache_vram(70.0, 80, 8192, 64, 8192, num_kv_heads=64)
        gqa = calculate_kv_cache_vram(70.0, 80, 8192, 64, 8192, num_kv_heads=8)
        self.assertAlmostEqual(mha["kv_cache_gb"] / gqa["kv_cache_gb"], 8.0, places=4)


class TestHonestEstimators(unittest.TestCase):
    def test_accelerator_does_not_clamp_to_target(self):
        res = realistic_hardware_acceleration(70.0, target_tps=100.0)
        self.assertIn("projected_tokens_per_sec", res)
        self.assertEqual(res["model_params_b"], 70.0)
        # On a normal machine 70B Q4 cannot hit 100 tok/s; the result must say so
        # rather than clamping to target.
        self.assertLess(res["projected_tokens_per_sec"], 100.0)
        self.assertFalse(res["target_100_tps_met"])

    def test_standalone_70b_is_not_fraudulent(self):
        res = Standalone70BAccelerator().run_standalone_inference(target_tps=100.0)
        self.assertFalse(res["target_met"])

    def test_holographic_is_not_fraudulent(self):
        res = Holographic70BEngine().execute_effortless_inference(target_tps=100.0)
        self.assertFalse(res["target_met"])
        self.assertIn("not a real feature", res["note"])

    def test_cluster_mesh_requires_real_nodes(self):
        mesh = ClusterMeshNetwork(70.0, nodes=[{"device": "local", "bandwidth_gbps": 50.0, "memory_gb": 16.0}])
        res = mesh.execute_mesh_inference(target_tps=100.0)
        self.assertEqual(res["connected_nodes"], 1)
        self.assertFalse(res["target_met"])

    def test_real_accelerator_parses_params(self):
        self.assertEqual(parse_params_b("Llama-3-8B-Instruct"), 8.0)
        self.assertEqual(parse_params_b("Meta-Llama-3-70B"), 70.0)
        res = optimize_real_local_inference("Llama-3-8B-Instruct", 100.0)
        self.assertEqual(res["model_params_b"], 8.0)
        self.assertIn("target_100_tps_met", res)


class TestGGUFAndAdvisor(unittest.TestCase):
    @staticmethod
    def _make_gguf_bytes() -> bytes:
        import struct

        parts = [b"GGUF", struct.pack("<I", 3), struct.pack("<QQ", 1, 2)]
        key = b"general.architecture"
        val = b"llama"
        parts.append(struct.pack("<Q", len(key)) + key)
        parts.append(struct.pack("<I", 8))  # string type
        parts.append(struct.pack("<Q", len(val)) + val)
        key = b"general.file_type"
        parts.append(struct.pack("<Q", len(key)) + key)
        parts.append(struct.pack("<II", 4, 15))  # uint32 = Q4_K_M
        name = b"blk.0.weight"
        parts.append(struct.pack("<Q", len(name)) + name)
        parts.append(struct.pack("<I", 2))  # n_dims
        parts.append(struct.pack("<QQ", 8, 4))  # dims -> 32 elements
        parts.append(struct.pack("<IQ", 0, 0))  # ggml_type, offset
        return b"".join(parts)

    def test_gguf_header_parsing(self):
        info = inspect_gguf_bytes(self._make_gguf_bytes())
        self.assertEqual(info["gguf_version"], 3)
        self.assertEqual(info["architecture"], "llama")
        self.assertEqual(info["quantization"], "Q4_K_M")
        self.assertEqual(info["tensor_count"], 1)
        self.assertEqual(info["param_count"], 32)
        self.assertGreater(info["file_size_bytes"], 0)

    def test_gguf_rejects_non_gguf(self):
        with self.assertRaises(GGUFError):
            inspect_gguf_bytes(b"not a gguf file at all")

    def test_advisor_ranks_fitting_models(self):
        hw = {
            "system": {"total_gb": 16.0, "available_gb": 10.0, "percent": 37.0},
            "cpu": {"name": "Test CPU"},
            "gpus": [],
        }
        catalog = [
            {"name": "Tiny-1B", "params_b": 1.0, "family": "test"},
            {"name": "Huge-70B", "params_b": 70.0, "family": "test"},
        ]
        res = advise_models(
            hardware=hw, bandwidth_gbps=20.0, target_tps=10.0, catalog=catalog
        )
        self.assertEqual(res["max_model_that_fits"], "Tiny-1B")
        self.assertEqual(len(res["fitting_models"]), 1)
        self.assertTrue(res["fitting_models"][0]["fits"])
        self.assertFalse(res["non_fitting_models"][0]["fits"])
        self.assertEqual(res["non_fitting_models"][0]["model"], "Huge-70B")


class TestBenchmarkSuite(unittest.TestCase):
    def test_summarize_samples(self):
        stats = summarize_samples([10.0, 12.0, 14.0])
        self.assertEqual(stats["runs"], 3)
        self.assertEqual(stats["median"], 12.0)
        self.assertEqual(stats["mean"], 12.0)
        self.assertEqual(stats["min"], 10.0)
        self.assertEqual(stats["max"], 14.0)
        self.assertGreater(stats["stdev"], 0.0)

    def test_summarize_empty(self):
        stats = summarize_samples([])
        self.assertEqual(stats["runs"], 0)
        self.assertEqual(stats["median"], 0.0)

    def test_roofline_calibration(self):
        suite = {
            "ok": True,
            "model": "test-model",
            "decode_tokens_per_sec": {"median": 100.0, "min": 90.0, "max": 110.0},
        }
        cal = calibrate_with_roofline(
            suite, model_size_gb=0.25, measured_bandwidth_gbps=20.0
        )
        self.assertTrue(cal["ok"])
        self.assertEqual(cal["effective_model_bandwidth_gbps"], 25.0)
        self.assertEqual(cal["roofline_efficiency"], 1.25)
        self.assertEqual(cal["roofline_theoretical_max_tps"], 80.0)


class TestRouterAndTuner(unittest.TestCase):
    def test_router_routes_simple_prompt_to_fast(self):
        router = AdaptiveModelRouter(fast_model="tiny", strong_model="big")
        decision = router.choose_model("Say hello in one sentence.")
        self.assertEqual(decision["route"], "fast")
        self.assertEqual(decision["model"], "tiny")

    def test_router_routes_code_math_prompt_to_strong(self):
        router = AdaptiveModelRouter(fast_model="tiny", strong_model="big")
        prompt = (
            "Write a Python function to implement binary search. Then explain why "
            "it is O(log n) step-by-step and compare trade-offs with linear search."
        )
        decision = router.choose_model(prompt)
        self.assertEqual(decision["route"], "strong")
        self.assertEqual(decision["model"], "big")
        self.assertGreater(decision["difficulty"], 0.45)

    def test_select_installed_model_no_download(self):
        models = [
            {"name": "tiny:135m", "size_gb": 0.25},
            {"name": "big:3b", "size_gb": 1.88},
        ]
        simple = select_installed_model("Say hello.", models)
        self.assertTrue(simple["ok"])
        self.assertEqual(simple["model"], "tiny:135m")
        self.assertFalse(simple["downloaded_anything"])
        complex_res = select_installed_model(
            "Write a Python function to implement binary search and explain its O(log n) complexity step-by-step.",
            models,
        )
        self.assertEqual(complex_res["model"], "big:3b")
        empty = select_installed_model("hello", [])
        self.assertFalse(empty["ok"])

    def test_thread_candidates_include_physical_cores(self):
        hw = {"cpu": {"physical_cores": 6, "logical_cores": 12}}
        cands = recommended_thread_candidates(hw)
        self.assertIn(6, cands)
        self.assertIn(4, cands)
        self.assertNotIn(0, cands)


class TestLlamaSpec(unittest.TestCase):
    def test_build_server_args_baseline(self):
        args = build_server_args("llama-server", "model.gguf", threads=4, port=8084)
        self.assertIn("-m", args)
        self.assertIn("model.gguf", args)
        self.assertIn("--no-webui", args)
        self.assertNotIn("--spec-type", args)

    def test_build_server_args_ngram(self):
        args = build_server_args(
            "llama-server", "model.gguf", spec_type="ngram-simple", draft_n_max=16
        )
        self.assertIn("--spec-type", args)
        self.assertIn("ngram-simple", args)
        self.assertIn("--spec-ngram-simple-size-n", args)

    def test_build_server_args_draft_requires_model(self):
        with self.assertRaises(ValueError):
            build_server_args("llama-server", "model.gguf", spec_type="draft-simple")
        args = build_server_args(
            "llama-server",
            "model.gguf",
            spec_type="draft-simple",
            draft_model="draft.gguf",
        )
        self.assertIn("-md", args)
        self.assertIn("draft.gguf", args)

    def test_build_server_args_ngram_draft_max(self):
        from vram_pooler.llama_spec import build_server_args, sweep_ngram_draft_max

        args = build_server_args(
            "llama-server", "model.gguf", spec_type="ngram-simple", draft_n_max=32
        )
        idx = args.index("--spec-draft-n-max")
        self.assertEqual(args[idx + 1], "32")

        res = sweep_ngram_draft_max("missing-model.gguf", draft_max_values=[4, 8])
        self.assertFalse(res["ok"])
        self.assertIn("not found", res["error"])

    def test_benchmark_missing_model_reports_error(self):
        res = benchmark_speculative("definitely_missing_model.gguf")
        self.assertFalse(res["ok"])
        self.assertIn("error", res)

    def test_extract_prompt_text(self):
        self.assertEqual(extract_prompt_text({"prompt": "hello"}), "hello")
        chat = {"messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "repeat this line"},
        ]}
        self.assertIn("repeat this line", extract_prompt_text(chat))
        multimodal = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "look at this"}, {"type": "image_url", "image_url": {}}
        ]}]}
        self.assertEqual(extract_prompt_text(multimodal), "look at this")

    def test_prompt_class_and_acceptance_tracker(self):
        self.assertEqual(prompt_class("Explain memory bandwidth."), "prose")
        self.assertEqual(prompt_class("Write a Python function to add numbers."), "code")
        self.assertEqual(prompt_class("Write a poem, then repeat it three times."), "repeat")
        self.assertEqual(
            prompt_class("Write a Python def add(a, b) function, then repeat it twice."), "code+repeat"
        )

        tracker = AcceptanceTracker(min_acceptance=0.5, min_samples=2)
        code_prompt = "Write a Python function named add."
        # Before enough data it explores (uses ngram-spec).
        self.assertEqual(tracker.decide(code_prompt)["route"], "ngram-spec")
        # Poor acceptance over two samples should switch the class to baseline.
        tracker.record("code", 10, 2)
        tracker.record("code", 10, 3)
        self.assertLess(tracker.acceptance_rate("code"), 0.5)
        self.assertEqual(tracker.decide(code_prompt)["route"], "baseline")
        # High acceptance keeps ngram-spec.
        tracker.record("repeat", 10, 10)
        tracker.record("repeat", 10, 9)
        self.assertEqual(
            tracker.decide("Write a poem, then repeat it three times.")["route"], "ngram-spec"
        )

    def test_spec_router_classifies_prompts(self):
        prose = classify_prompt(
            "Explain in two short paragraphs why memory bandwidth limits token speed."
        )
        self.assertEqual(prose["route"], "baseline")
        repeat = classify_prompt(
            "Write a haiku about mountains, then repeat it three times separated by blank lines."
        )
        self.assertEqual(repeat["route"], "ngram-spec")
        code = classify_prompt("Write a Python function named add that returns a + b.")
        self.assertEqual(code["route"], "ngram-spec")


class TestDoctor(unittest.TestCase):
    def test_doctor_report_is_truthful_on_consumer_cpu(self):
        hw = {
            "system": {"total_gb": 14.0, "available_gb": 8.0, "percent": 40.0},
            "cpu": {"name": "Test CPU", "physical_cores": 4, "logical_cores": 8},
            "gpus": [],
        }
        report = build_doctor_report(
            hardware=hw,
            copy_bandwidth_gbps=20.0,
            streaming_bandwidth_gbps=26.0,
            target_tps=100.0,
            params_b=70.0,
        )
        self.assertTrue(report["ok"])
        self.assertFalse(report["roofline"]["target_met"])
        self.assertEqual(report["copy_bandwidth_gbps"], 20.0)
        self.assertEqual(report["streaming_bandwidth_gbps"], 26.0)
        self.assertTrue(report["sections"])
        md = format_doctor_markdown(report)
        self.assertIn("# Local LLM Hardware Doctor Report", md)
        self.assertIn("NOT ACHIEVABLE", md)
        self.assertIn("Model Fitting", md)


class TestOllamaBench(unittest.TestCase):
    def test_unreachable_server_reports_failure(self):
        res = ollama_bench.benchmark_model(
            "does-not-exist", host="http://127.0.0.1:1", timeout=1.0
        )
        self.assertFalse(res["ok"])
        self.assertIn("error", res)


class TestAPI(unittest.TestCase):
    def test_api_health_if_fastapi_installed(self):
        try:
            from fastapi.testclient import TestClient
            from vram_pooler.api import app
        except Exception as exc:  # pragma: no cover - optional deps
            self.skipTest(f"fastapi/httpx not installed: {exc}")
        client = TestClient(app)
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")


if __name__ == "__main__":
    unittest.main()
