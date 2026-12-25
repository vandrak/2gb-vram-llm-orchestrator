import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vram_fit import read_gguf, solve, synthetic_gguf_header


PROFILES = [
    ("MiniCPM5-2B-Q4_K_M", 24, 2304, 6144, 12, 99),
    ("Qwen3.5-4B-UD-IQ3_XXS", 32, 2560, 6912, 8, 18, 151936, 18),
    ("SmolVLM2-256M", 12, 768, 2048, 12, 12),
    ("Moon-Beam-IQ1_M", 24, 2048, 5632, 8, 24),
    ("Bonsai-Q2_0", 28, 2048, 5632, 8, 28),
]


class VramFitTests(unittest.TestCase):
    def test_synthetic_header_profiles_and_partial_offload(self):
        for profile in PROFILES:
            name, layers, emb, ffn, kvh, expected, *extra = profile
            with self.subTest(model=name):
                vocab, quant = (extra + [32000, 2])[:2]
                parsed = read_gguf(io.BytesIO(synthetic_gguf_header(layers=layers, embedding=emb, ffn=ffn, kv_heads=kvh, model_name=name, vocab=vocab, quant=quant)))
                plan = solve(parsed, 1920, 7680 if name == "Qwen3.5-4B-UD-IQ3_XXS" else 4096)
                self.assertEqual(plan["model"], name)
                self.assertEqual(plan["layers"], layers)
                self.assertGreater(plan["ngl"], 0)
                self.assertLessEqual(plan["ngl"], layers)
                self.assertEqual(plan["backend"], "CUDA0")
                if name == "Qwen3.5-4B-UD-IQ3_XXS": self.assertEqual(plan["ngl"], expected)
                self.assertIn("-ctk", plan["parameters"])
                if expected < layers: self.assertLess(plan["ngl"], layers)

    def test_backend_and_validation(self):
        model = read_gguf(io.BytesIO(synthetic_gguf_header(layers=4, embedding=512, ffn=1024)))
        self.assertEqual(solve(model, backend="vulkan")["backend"], "Vulkan0")
        with self.assertRaises(ValueError): solve(model, ctk="bad")


if __name__ == "__main__": unittest.main()
