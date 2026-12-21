"""Check orchestration for a local 70B GGUF file when present (does not fake results)."""

import os
import unittest

from vram_pooler.cluster import VRAMClusterNode, VRAMClusterOrchestrator
from vram_pooler.detector import inspect_hardware
from vram_pooler.orchestrator import recommend_layers


class TestLocalModel(unittest.TestCase):
    def test_downloaded_model_orchestration_if_present(self):
        model_filename = "Meta-Llama-3-70B-Instruct-Q4_K_M.gguf"
        model_path = os.path.join(os.path.dirname(__file__), "..", model_filename)
        if not os.path.exists(model_path):
            self.skipTest("70B model file not present locally")
        file_size_gb = round(os.path.getsize(model_path) / (1024 ** 3), 2)
        hw = inspect_hardware()
        rec = recommend_layers(file_size_gb, hw)
        self.assertIn("strategy", rec)
        orch = VRAMClusterOrchestrator()
        orch.register_node(VRAMClusterNode("local-gpu", "127.0.0.1", 8000, 24.0))
        plan = orch.distribute_tensor(file_size_gb)
        self.assertIn("fully_pooled", plan)


if __name__ == "__main__":
    unittest.main()
