from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vram_fit import synthetic_gguf_header

fixture = Path(__file__).with_name("benchmark.gguf")
fixture.write_bytes(synthetic_gguf_header(
    layers=32,
    embedding=2560,
    ffn=6912,
    kv_heads=8,
    vocab=151936,
    quant=18,
    model_name="Qwen3.5-4B-IQ3-XXS-synthetic",
))
