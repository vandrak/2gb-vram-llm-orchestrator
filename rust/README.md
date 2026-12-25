# Rust port

A standard-library-only Rust port of the two Python tools in the parent `src/` directory.
The Cargo package has two binaries and no third-party dependencies.

## Build and use

```powershell
cargo test
cargo clippy --all-targets -- -D warnings
cargo build --release
.\target\release\vram-fit.exe MODEL.gguf --vram-mib 1920 --ctx 4096 --backend auto --format json
.\target\release\vram-fit.exe MODEL.gguf --ctv q4_0 --format args
.\target\release\kv-handover-proxy.exe --cuda-url http://127.0.0.1:8081 --vulkan-url http://127.0.0.1:8082
```

`vram-fit` defaults to `ctk=q8_0, ctv=q8_0`. Explicit `--ctv q4_0` prints a stderr warning about the observed Vulkan KV repeat-loop risk. GGUF tensor payloads are not read. The proxy supports `POST /v1/chat/completions`, HTTP backends, a cost gate, serialized handovers, timeout/error/cancel fallback and temporary KV cleanup.

## Verification and measurement

Measured on Windows with Rust 1.100.1, Python 3.14.7, release binaries, and one 2,180,122-byte synthetic GGUF directory (32 layers, embedding 2560, FFN 6912, 8 KV heads, vocabulary 151936, tensor type 18). Both programs received identical `q8_0/q8_0`, 1920 MiB, 7680 context and automatic backend arguments. No model weight payload was present.

| Measurement | Python reference | Rust release |
|---|---:|---:|
| JSON result fields differing | 0 | 0 |
| Process start + parse median (9 direct invocations) | 130.56 ms | 23.09 ms |
| Process start + parse mean (9 direct invocations) | 130.33 ms | 23.36 ms |
| Sampled peak working set (one run, 5 ms polling) | 27.2 MiB | 3.8 MiB |
| Binary size | Python interpreter shared | `vram-fit.exe` 192,000 bytes; `kv-handover-proxy.exe` 268,800 bytes |
| Planner source size | `src/vram_fit.py`: 9,447 bytes | `rust/src/vram_fit.rs`: 9,640 bytes |
| Handover source size | `src/kv_handover_proxy.py`: 5,881 bytes | `rust/src/handover.rs`: 17,691 bytes |

Timing includes process startup and PowerShell invocation; it is a local comparison, not a portable benchmark. Working-set sampling can miss short peaks. Recreate the fixture and repeat the parity/timing/RSS checks with `./run-benchmark.ps1` after building release binaries.

The Python reference tests passed: 8 tests total (2 VRAM planner, 6 handover). Rust tests passed: 15 tests, including five model profiles, malformed/v2/v3 GGUF, local HTTP backend, handover, cancellation, timeout, fallback and temporary cleanup. `cargo clippy --all-targets -- -D warnings` passed. The build used Cargo's default release profile.

## Separate ASUS GTX 850M observations

The following measurements come from a separately reported ASUS GTX 850M (`sm_50`) running `llama.cpp` `e922afc`; they are not results of this Rust fixture benchmark. CUDA prompt-processing (pp) and generation (tg) ratios versus the comparison backend were: `coder-1.5b`, pp **x5.83** / tg **x0.97**; `qwen35-4b-iq3-cuda`, pp **x5.95** / tg **x1.02**. `minicpm5-2b` remained on Vulkan: pp **x4.12**, tg **x0.92**, because generation declined beyond the promotion threshold. These model and backend observations are hardware-specific.



