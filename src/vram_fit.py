"""Deterministic, standard-library GGUF VRAM planner for small GPUs."""
from __future__ import annotations

import argparse
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

MIB = 1024 * 1024
_TYPE_FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_QUANT = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 24: (256, 144), 25: (256, 176), 26: (256, 210), 27: (256, 292), 28: (256, 66), 29: (256, 74), 30: (256, 98), 31: (1, 1), 32: (1, 2), 33: (1, 4), 34: (1, 8), 35: (1, 8), 36: (1, 8), 37: (1, 8), 38: (1, 8), 39: (1, 8)}
_QUANT_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: " IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "IQ1_M", 25: "BF16", 26: "Q4_0_4_4", 27: "Q4_0_4_8", 28: "TQ1_0", 29: "TQ2_0"}


class GGUFError(ValueError):
    pass


class _Reader:
    def __init__(self, stream: BinaryIO): self.s = stream
    def read(self, n: int) -> bytes:
        b = self.s.read(n)
        if len(b) != n: raise GGUFError("truncated GGUF")
        return b
    def u(self, fmt: str): return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
    def string(self) -> str:
        n = self.u("<Q")
        if n > 16 * 1024 * 1024: raise GGUFError("unreasonable GGUF string length")
        return self.read(n).decode("utf-8", "replace")
    def value(self, t: int):
        if t in _TYPE_FORMATS: return self.u(_TYPE_FORMATS[t])
        if t == 8: return self.string()
        if t == 9:
            elem, count = self.u("<I"), self.u("<Q")
            if count > 1_000_000: raise GGUFError("unreasonable GGUF array length")
            return [self.value(elem) for _ in range(count)]
        raise GGUFError(f"unsupported GGUF metadata type {t}")


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple[int, ...]
    type_id: int
    @property
    def bytes(self) -> int:
        n = math.prod(self.dims)
        block, size = _QUANT.get(self.type_id, (1, 4))
        return math.ceil(n / block) * size


def read_gguf(source: str | Path | BinaryIO) -> dict:
    close = not hasattr(source, "read")
    f = open(source, "rb") if close else source
    try:
        r = _Reader(f)
        if r.read(4) != b"GGUF": raise GGUFError("not a GGUF file")
        version, nt, nk = r.u("<I"), r.u("<Q"), r.u("<Q")
        if version not in (2, 3): raise GGUFError(f"unsupported GGUF version {version}")
        meta = {}
        for _ in range(nk):
            key, typ = r.string(), r.u("<I")
            meta[key] = r.value(typ)
        tensors = []
        for _ in range(nt):
            name, nd = r.string(), r.u("<I")
            dims = tuple(r.u("<Q") for _ in range(nd))
            tid = r.u("<I")
            r.read(8)  # relative data offset; tensor payloads are deliberately not read
            tensors.append(Tensor(name, dims, tid))
        return {"metadata": meta, "tensors": tensors, "version": version}
    finally:
        if close: f.close()


def synthetic_gguf_header(*, layers: int, embedding: int, ffn: int, quant: int = 2,
                          kv_heads: int = 8, head_dim: int | None = None,
                          vocab: int = 32000, model_name: str = "synthetic") -> bytes:
    """Build a small valid v3 GGUF header and tensor directory, without weights."""
    head_dim = head_dim or embedding // max(1, kv_heads)
    entries = [("general.name", 8, model_name), ("general.file_type", 4, quant),
               ("llama.block_count", 4, layers), ("llama.embedding_length", 4, embedding),
               ("llama.feed_forward_length", 4, ffn), ("llama.attention.head_count_kv", 4, kv_heads),
               ("llama.attention.key_length", 4, head_dim), ("llama.attention.value_length", 4, head_dim),
               ("tokenizer.ggml.tokens", 9, (8, [f"t{i}" for i in range(vocab)]))]
    def st(s):
        b = s.encode(); return struct.pack("<Q", len(b)) + b
    def val(t, v):
        if t == 8: return st(v)
        if t == 9:
            elem, arr = v
            return struct.pack("<IQ", elem, len(arr)) + b"".join(st(x) for x in arr)
        return struct.pack(_TYPE_FORMATS[t], v)
    tensors = []
    def add(name, dims): tensors.append((name, dims, quant))
    add("token_embd.weight", (embedding, vocab))
    for i in range(layers):
        p = f"blk.{i}."
        for suffix, dims in (("attn_q.weight", (embedding, embedding)), ("attn_k.weight", (embedding, kv_heads * head_dim)),
                             ("attn_v.weight", (embedding, kv_heads * head_dim)), ("attn_output.weight", (embedding, embedding)),
                             ("ffn_up.weight", (embedding, ffn)), ("ffn_down.weight", (ffn, embedding))): add(p + suffix, dims)
    add("output.weight", (embedding, vocab))
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(entries)))
    for key, typ, value in entries: out += st(key) + struct.pack("<I", typ) + val(typ, value)
    for name, dims, tid in tensors:
        out += st(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", tid, 0)
    return bytes(out)


def _format_size(t: Tensor) -> int: return t.bytes


def solve(gguf: dict, vram_mib: int = 1920, ctx: int | None = None, ctk: str = "q8_0",
          ctv: str = "q4_0", backend: str = "auto") -> dict:
    meta, tensors = gguf["metadata"], gguf["tensors"]
    layers = int(meta.get("llama.block_count", 0))
    emb = int(meta.get("llama.embedding_length", 0)); ffn = int(meta.get("llama.feed_forward_length", 0))
    if layers < 1 or emb < 1: raise GGUFError("missing layer or embedding metadata")
    kvh = int(meta.get("llama.attention.head_count_kv", meta.get("llama.attention.head_count", 1)))
    kh = int(meta.get("llama.attention.key_length", emb // max(1, int(meta.get("llama.attention.head_count", kvh)))))
    vh = int(meta.get("llama.attention.value_length", kh))
    quant_hist = {}
    for t in tensors: quant_hist[t.type_id] = quant_hist.get(t.type_id, 0) + t.bytes
    qid = max(quant_hist, key=quant_hist.get) if quant_hist else int(meta.get("general.file_type", 0))
    qname = _QUANT_NAMES.get(qid, f"GGML_TYPE_{qid}")
    layer_bytes = [sum(t.bytes for t in tensors if t.name.startswith(f"blk.{i}.")) for i in range(layers)]
    total_weights = sum(t.bytes for t in tensors)
    ctx = ctx or 4096
    kv_type_bytes = {"f16": 2, "bf16": 2, "q8_0": 1.0625, "q4_0": 0.5625}
    if ctk not in kv_type_bytes or ctv not in kv_type_bytes: raise ValueError("ctk/ctv must be f16, bf16, q8_0, or q4_0")
    kv_per_token = layers * kvh * (kh * kv_type_bytes[ctk] + vh * kv_type_bytes[ctv])
    # Reserve for context/compute/runtime; Vulkan has a larger conservative reserve on 2 GB cards.
    chosen_backend = ("CUDA0" if backend in ("auto", "cuda") else "Vulkan0")
    reserve = 256 * MIB if chosen_backend == "CUDA0" else 384 * MIB
    layer_total = sum(layer_bytes)
    fixed_weights = max(0, total_weights - layer_total)
    budget = max(0, vram_mib * MIB - reserve - ctx * kv_per_token - fixed_weights)
    # CUDA offload order starts at the output side. Select a contiguous suffix of transformer layers.
    selected, used = 0, 0
    for size in reversed(layer_bytes):
        if used + size > budget: break
        used += size; selected += 1
    fit_ctx = ctx
    if selected == 0 and budget >= 0:
        per = max(1.0, kv_per_token)
        fit_ctx = max(128, int((vram_mib * MIB - reserve) / per))
    model_name = str(meta.get("general.name", "model"))
    return {"model": model_name, "quantization": qname, "layers": layers, "embedding": emb, "ffn": ffn,
            "kv_heads": kvh, "ctx": min(ctx, fit_ctx), "ctk": ctk, "ctv": ctv,
            "ngl": selected, "backend": chosen_backend, "vram_mib": vram_mib,
            "estimated_weight_bytes": total_weights, "estimated_fixed_weight_bytes": fixed_weights, "estimated_layer_bytes": layer_bytes,
            "estimated_kv_bytes": int(min(ctx, fit_ctx) * kv_per_token), "reserve_bytes": reserve,
            "parameters": ["-ngl", str(selected), "-c", str(min(ctx, fit_ctx)), "-ctk", ctk, "-ctv", ctv,
                           "--device", chosen_backend]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help="GGUF path (header/tensor directory only)")
    p.add_argument("--vram-mib", type=int, default=1920); p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--ctk", default="q8_0"); p.add_argument("--ctv", default="q4_0")
    p.add_argument("--backend", choices=("auto", "cuda", "vulkan"), default="auto")
    p.add_argument("--format", choices=("json", "yaml"), default="json")
    a = p.parse_args(); result = solve(read_gguf(a.model), a.vram_mib, a.ctx, a.ctk, a.ctv, a.backend)
    if a.format == "json": print(json.dumps(result, indent=2))
    else:
        for k, v in result.items(): print(f"{k}: {json.dumps(v) if isinstance(v, (list, dict)) else v}")

if __name__ == "__main__": main()
