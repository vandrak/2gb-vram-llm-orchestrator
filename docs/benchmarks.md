# Benchmarks and Diagnostics

All measurements below were collected on a 2014 laptop edge node:
- CPU: Intel Core i5-4200H (Haswell, 2C/4T)
- GPU: NVIDIA GeForce GTX 850M (2048 MiB VRAM, Maxwell)
- RAM: 12 GiB DDR3
- Backend: `llama.cpp` compiled with Vulkan (`Release`, `GGML_NATIVE=ON`, `GGML_CPU_REPACK=ON`)
- Hard VRAM ceiling: `<= 1900 MiB` (reserving ~148 MiB for driver/display stability)

## 1. KV Cache Quantization Diagnosis (`coder-1.5b`, Q4_K_M)

During initial testing on Vulkan with `-c 8192`, `qwen2.5-coder-1.5b-instruct-q4_k_m` exhibited severe output degradation (repetition loops such as `for for for...` and premature 1-token stops). A controlled 3-arm A/B test across 10 deterministic coding tasks (`temperature=0`, `seed=42`, `-c 8192`, `ngram-mod` disabled) isolated KV cache quantization as the root cause:

| KV Cache Type | Flash Attn | Pass Rate | Repetition Loops | Throughput (tok/s) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|
| `f16` (K/V) | off | 10 / 10 | 0 | 23.35 | 1243 |
| `f16` (K/V) | `auto` | 10 / 10 | 0 | 23.35 | 1243 |
| `q8_0` (K/V) | off | 10 / 10 | 0 | 22.82 | 1141 |
| `q8_0` (K/V) | `auto` | 10 / 10 | 0 | 22.79 | 1141 |
| `q4_0` (K/V) | off | 1 / 10 | 2 | 18.18 | 1085 |
| `q4_0` (K/V) | `auto` | 1 / 10 | 2 | 18.19 | 1085 |

**Takeaway:** Never use `q4_0` KV cache on small 1.5B coding models under Vulkan. Use `f16` when VRAM permits (`coder-1.5b` at 1243 MiB), or `q8_0` when tighter VRAM headroom is required (`qwen3-1.7b`, `patch-4b`).

## 2. Five-Model VRAM Budget Validation (`llama-swap` Exclusive Group)

All five profiles operate under `exclusive: true` so loading any model tears down the active `llama-server` child process cleanly:

| Profile | Quant | Offload (`-ngl`) | KV Cache | Context (`-c`) | Peak VRAM (MiB) | Status |
|---|---|---:|---|---:|---:|---|
| `coder-1.5b` | Q4_K_M | 99 | `f16` | 8192 | 1243 | Verified (`<= 1900`) |
| `qwen3-1.7b` | Q4_K_M | 99 | `q8_0` | 8192 | 1163 | Verified (`<= 1900`) |
| `lfm3-1.7b` | Q4_K_M | 99 | `f16` | 8192 | ~1180 | Verified (`<= 1900`) |
| `patch-4b` (`DR-Tulu2-4B`) | IQ3_M | 22 | `q8_0` | 8192 | 1751–1844 | Verified (`-ngl 26` OOMs) |
| `vision-256m` (`SmolVLM2`) | Q8_0 | 99 | `f16` | 8192 | < 1900 | Verified (`<= 1900`) |

Note on `patch-4b`: With `-ngl 22 -c 8192 --cache-type-k q8_0 --cache-type-v q8_0 -t 4 -fa auto`, the 4B model loads at 1749 MiB (peak 1751–1844 MiB) and runs at ~4.01 tok/s generation / 12.76 tok/s prompt eval at 48 °C. Setting `-ngl 26` triggers Vulkan OOM across all KV cache types.

## 3. Speculative Decoding (`ngram-mod`) A/B Test

To test whether `ngram-mod` accelerates deterministic code generation on `coder-1.5b` (`f16` KV, `-fa auto`, 10 tasks, `temperature=0`, `seed=42`):

- `ngram-mod` **OFF**: 10 / 10 pass, `23.37 tok/s`, 0 repeats
- `ngram-mod` **ON**: 10 / 10 pass, `23.22 tok/s` (`-0.6%`), 0 repeats, `10/10` exact match

**Decision:** `ngram-mod` remains **disabled** because it yielded `-0.6%` throughput (below the `+3%` promotion threshold).

## 4. Shadow Build Promotion Discipline (`llama.cpp` Upstream Tracking)

Instead of blindly upgrading the production binary, candidate upstream tags are compiled in an isolated shadow directory and evaluated via paired `llama-bench` (`-r 3`, control -> candidate -> control) on `coder-1.5b` (`Q4_K_M`, `f16` KV). Promotion requires `>= +3%` real throughput gain with zero accuracy regression.

Example paired `llama-bench` comparison (upstream candidate `+69` commits ahead of baseline):

| Metric | Control 1 / Candidate / Control 2 (tok/s) | Delta | Noise |
|---|---|---:|---:|
| `pp` (`d=0`) | 67.43 / 67.37 / 67.42 | -0.08% | 0.01% |
| `pp` (`d=2048`) | 63.70 / 63.66 / 63.78 | -0.13% | 0.13% |
| `tg` (`d=0`) | 23.89 / 23.90 / 23.91 | -0.01% | 0.10% |
| `tg` (`d=2048`) | 22.34 / 22.35 / 22.34 | +0.06% | 0.01% |

**Decision:** Rejected (`< +3%`). The shadow build directory was deleted and the baseline binary remained untouched.

## 5. Low-Resource CPU ONNX OCR Evaluation Methodology

When 2 GB VRAM is reserved for LLM inference, document parsing and OCR should stay on CPU with strict memory and latency telemetry:

1. **Format & Licensing Gate:** Verify ungated weights and CPU-compatible ONNX/GGUF format before downloading.
2. **Cold vs. Warm Latency:** Measure first-call cold load separately from warm median latency (`n >= 5`) at fixed input resolution (e.g., `1080x1400`, `workers=1`).
3. **Peak Resident Memory (`VmHWM`) & Zero-GPU Check:** Confirm `GPU VRAM = 0 MiB` and track `VmHWM` (system RAM budget).
4. **Accuracy & Diacritic Retention:** Measure Character Error Rate (CER), bounding-box count, and target-language diacritic retention rather than English-only benchmarks.

Reference baseline (`OCRia-nano-1`, ~48 MB ONNX, CPU-only, `1080x1400`, `1 worker`):
- Cold first call: `1188 ms`
- Warm median (`n=5`): `780.3 ms`
- Peak Resident Memory (`VmHWM`): `344.1 MiB`, GPU VRAM: `0 / 0 MiB`
- Line CER: `0.0374` (32 boxes detected)

## 6. Thermal and Idle Baseline

With `llama-swap` TTL (`120 s`) tearing down inactive `llama-server` processes:
- Idle GPU VRAM: `0 / 2048 MiB` (`0%` utilization)
- Idle GPU temperature: `33–34 °C`
- Active 4B partial-offload inference temperature: `~48 °C`
