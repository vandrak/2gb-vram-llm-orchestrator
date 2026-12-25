<img src="docs/img/logo.svg" width="96" alt="2GB VRAM LLM orchestrator logo">

# 2gb-vram-llm-orchestrator

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) ![VRAM ≤ 1900 MiB](https://img.shields.io/badge/VRAM-%E2%89%A4%201900%20MiB-76B900) ![llama.cpp Vulkan](https://img.shields.io/badge/llama.cpp-Vulkan-AC162C) ![Rust std-only](https://img.shields.io/badge/rust-std--only-DEA584) [![Rust CI](https://github.com/vandrak/2gb-vram-llm-orchestrator/actions/workflows/rust.yml/badge.svg)](https://github.com/vandrak/2gb-vram-llm-orchestrator/actions/workflows/rust.yml) ![Python optional](https://img.shields.io/badge/python-optional%20stdlib-3776AB)

[Türkçe](README.tr.md)

> **TL;DR:** Rust-first setup and measured benchmarks for 5 model profiles (4 text LLMs + 1 VLM) under a **1900 MiB VRAM ceiling** on a 2014 2 GB GPU (GTX 850M, Linux + Vulkan), with **0 MiB idle VRAM** (`33–34 °C`) via `llama-swap` process teardown.

The primary tools are the zero-dependency Rust CLI binaries **`vram-fit`** (GGUF VRAM/offload planner) and **`kv-handover-proxy`** (KV handover proxy) in `rust/`, published as static **v2.0.0** release binaries. Includes the 5-profile `llama-swap` configuration, A/B measurements of `q4_0` KV cache repetition loops, and `systemd` units. KV defaults to `q8_0`; use `q4_0` only by explicit choice and heed its warning. The Python stdlib scripts in `src/` remain as an **optional reference/helper** only.

![Measured VRAM per model profile under a 1900 MiB ceiling, KV cache test results (f16 10/10, q8_0 10/10, q4_0 1/10) and the llama-swap load and teardown cycle](docs/img/overview.svg)

## Quickstart: Rust static binaries (v2.0.0)

`vram-fit` and `kv-handover-proxy` are std-only Rust binaries with zero third-party crates. Download the prebuilt v2.0.0 release assets or build from source, then run them directly — no Python required.

```bash
# Linux x86_64 (static musl)
base=https://github.com/vandrak/2gb-vram-llm-orchestrator/releases/download/v2.0.0
curl -LO "$base/vram-fit-v2.0.0-linux-x86_64-musl.tar.gz"
curl -LO "$base/kv-handover-proxy-v2.0.0-linux-x86_64-musl.tar.gz"
curl -LO "$base/SHA256SUMS.txt"
sha256sum -c SHA256SUMS.txt --ignore-missing
tar -xzf vram-fit-v2.0.0-linux-x86_64-musl.tar.gz
tar -xzf kv-handover-proxy-v2.0.0-linux-x86_64-musl.tar.gz
```

```powershell
# Windows x86_64 (+crt-static)
$base = "https://github.com/vandrak/2gb-vram-llm-orchestrator/releases/download/v2.0.0"
Invoke-WebRequest "$base/vram-fit-v2.0.0-windows-x86_64.zip" -OutFile vram-fit.zip
Invoke-WebRequest "$base/kv-handover-proxy-v2.0.0-windows-x86_64.zip" -OutFile kv-handover-proxy.zip
Invoke-WebRequest "$base/SHA256SUMS.txt" -OutFile SHA256SUMS.txt
Expand-Archive vram-fit.zip -DestinationPath .
Expand-Archive kv-handover-proxy.zip -DestinationPath .
```

Or build from source: `cd rust && cargo build --release --locked` (Rust stable, zero external crates).

```bash
# Plan VRAM / offload for a GGUF (defaults: q8_0 KV; --ctv q4_0 warns)
./vram-fit MODEL.gguf --vram-mib 1920 --ctx 4096 --backend auto --format json

# Run the KV handover proxy
./kv-handover-proxy --cuda-url http://127.0.0.1:8081 --vulkan-url http://127.0.0.1:8082
# GET /health -> {"status":"ok","service":"kv-handover-proxy"}
```

Next: build `llama.cpp` with Vulkan (`-DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON`) and copy `configs/llama-swap.example.yaml` to `~/.config/llama-swap/config.yaml`, replacing `/path/to/...` entries. Optional Python reference helper: `python3 src/draft_and_patch.py --self-test` (prints `SELF_TEST OK`).

## Set it up with your AI agent

Paste this into your agent (Claude Code, Codex, Gemini CLI…) as is:

```text
Adapt the setup from https://github.com/vandrak/2gb-vram-llm-orchestrator to this machine.
1. Clone the repository and read README.md and docs/benchmarks.md.
2. Find my GPU and VRAM (nvidia-smi, or vulkaninfo --summary) and tell me.
3. Draft ~/.config/llama-swap/config.yaml from configs/llama-swap.example.yaml:
   fill the /path/to/... entries with my llama.cpp binary and model files, and pick -ngl and the
   KV cache type for my VRAM (≤ 1900 MiB ceiling on 2 GB, never q4_0 KV).
   Show me the file before writing it.
4. Download or build the v2.0.0 static Rust binaries `vram-fit` and `kv-handover-proxy`
   (see the README Quickstart) and run `vram-fit` on one of my GGUF files with --vram-mib 1920
   to check the plan. Python `src/draft_and_patch.py --self-test` is optional reference only.
5. Ask me before installing systemd units, starting services or downloading models.
```

Summary for agents: [llms.txt](llms.txt).

## Hardware Profile

- **Machine:** 2014 ASUS Laptop (Edge Node)
- **CPU:** Intel Core i5-4200H (Haswell, 2C/4T)
- **GPU:** NVIDIA GeForce GTX 850M (2048 MiB VRAM, Maxwell)
- **System RAM:** 12 GiB DDR3
- **OS & Backend:** Linux, `llama.cpp` compiled with Vulkan (`Release`, `GGML_NATIVE=ON`, `GGML_CPU_REPACK=ON`)
- **Hard VRAM Ceiling:** `<= 1900 MiB` (reserving ~148 MiB for display/driver stability)

---

## Why `llama-swap` Beats In-Process Routing on Low VRAM

On 2 GB VRAM hardware, keeping multiple models resident or relying on in-process dynamic unloading risks Vulkan memory fragmentation and sudden out-of-memory (OOM) crashes. This architecture places [`llama-swap`](https://github.com/mostlygeek/llama-swap) in front of `llama-server` with an `exclusive: true` swap group:

1. **OS-Level Process Teardown:** Switching models or hitting the idle `ttl` (`120 s`) terminates the `llama-server` child process cleanly at the OS level, guaranteeing **0 MiB idle VRAM**.
2. **Per-Model Flag Isolation:** Each model profile carries its own `-ngl`, context length (`-c`), thread count (`-t`), and KV cache quantization (`--cache-type-k` / `--cache-type-v`).
3. **Zero Idle Thermal Load:** With process teardown active, the GPU drops to **33–34 °C** and **0 / 2048 MiB** VRAM when idle.

```text
Client / Orchestrator
        |
        v  (OpenAI-compatible HTTP on 127.0.0.1:8080)
  [ llama-swap ]  <-- exclusive: true, ttl: 120s (0 MiB idle guarantee)
        |
        +---> coder-1.5b   (Q4_K_M, -ngl 99, f16 KV,  1243 MiB)
        +---> qwen3-1.7b   (Q4_K_M, -ngl 99, q8_0 KV, 1163 MiB)
        +---> lfm3-1.7b    (Q4_K_M, -ngl 99, f16 KV, ~1180 MiB)
        +---> patch-4b     (IQ3_M,  -ngl 22, q8_0 KV, 1751-1844 MiB)
        +---> vision-256m  (Q8_0,   -ngl 99, f16 KV,  < 1900 MiB)
```

---

## Benchmarks and Diagnostics

### 1. Five-Model VRAM Budget Validation (`<= 1900 MiB`)

| Profile | Model / Quant | `-ngl` | KV Cache | Context | Peak VRAM | Notes |
|---|---|---:|---|---:|---:|---|
| `coder-1.5b` | Qwen2.5-Coder 1.5B `Q4_K_M` | 99 | `f16` | 8192 | 1243 MiB | Fast draft & deterministic coding (`23.35 tok/s`) |
| `qwen3-1.7b` | Qwen3 1.7B `Q4_K_M` | 99 | `q8_0` | 8192 | 1163 MiB | `f16` KV risks OOM on this profile; `q8_0` fits safely |
| `lfm3-1.7b` | LFM3 1.7B `Q4_K_M` | 99 | `f16` | 8192 | ~1180 MiB | Hybrid/recurrent model baseline |
| `patch-4b` | DR-Tulu2 4B `IQ3_M` | 22 | `q8_0` | 8192 | 1751–1844 MiB | Partial offload (`-ngl 26` OOMs); `4.01 tok/s`, `48 °C` |
| `vision-256m` | SmolVLM2 256M `Q8_0` | 99 | `f16` | 8192 | < 1900 MiB | Compact multimodal + `mmproj` |

### 2. Fixing `q4_0` KV Cache Repetition Loops on Vulkan (`coder-1.5b`, `-c 8192`)

Under Vulkan at `-c 8192`, `q4_0` KV cache caused severe repetition loops (`for for for...`) and premature 1-token stops on `coder-1.5b`. Controlled 3-arm A/B testing across 10 deterministic coding tasks (`temperature=0`, `seed=42`, `ngram-mod` off):

| KV Cache | Flash Attn | Pass Rate | Repeats | Speed (tok/s) | Peak VRAM |
|---|---|---:|---:|---:|---:|
| `f16` | off / `auto` | **10 / 10** | 0 | **23.35** | 1243 MiB |
| `q8_0` | off / `auto` | **10 / 10** | 0 | 22.82 / 22.79 | 1141 MiB |
| `q4_0` | off / `auto` | 1 / 10 | 2 | 18.18 / 18.19 | 1085 MiB |

**Result:** `f16` KV cache is mandatory for `coder-1.5b` when VRAM allows; `q8_0` is the safe fallback for tighter budgets. `q4_0` KV cache is disabled.

### 3. `ngram-mod` & Shadow Build Promotion Discipline

- **`ngram-mod` speculative decoding:** Measured `-0.6%` on `coder-1.5b` (`f16` KV, `23.22 tok/s` ON vs `23.37 tok/s` OFF, `10/10` exact match). Kept **disabled** because gains did not clear the `+3%` promotion gate.
- **Shadow build discipline:** Upstream `llama.cpp` tags are built in an isolated shadow directory and benchmarked via paired `llama-bench` (`-r 3`). An upstream candidate (`+69` commits) measured `-0.08%` (`pp d=0`), `-0.13%` (`pp d=2048`), `-0.01%` (`tg d=0`), and `+0.06%` (`tg d=2048`), so the shadow build was discarded without touching the active binary.

### 4. Thermal & Idle Telemetry

- **Idle GPU:** `0 / 2048 MiB` VRAM, `0%` utilization, **33–34 °C**
- **Active 4B partial offload (`-ngl 22`):** `~48 °C`

See [`docs/benchmarks.md`](docs/benchmarks.md) for the full methodology, including low-resource CPU-only ONNX OCR evaluation.

### 5. Standard-library Rust tools and parity

The `rust/` crate provides `vram-fit` and `kv-handover-proxy` without third-party dependencies. On the documented Windows fixture, `vram-fit` measured **23.09 ms** median process-start-plus-parse and **3.8 MiB** sampled peak working set, versus Python's **130.56 ms** and **27.2 MiB** — **5.65x faster** and **7.16x lower memory**, with **0 differing result fields**. Rust binaries measured 192 KB (`vram-fit`) and 268 KB (`kv-handover-proxy`). Rust tests: **23/23 PASS** (21 unit + 2 CLI); Python parity tests: **8/8 PASS**; `clippy` clean. These are local fixture measurements, not portable performance claims. See [`rust/README.md`](rust/README.md).

![Horizontal bar chart: process start plus GGUF parse median 130.56 ms in Python vs 23.09 ms in Rust (5.65x faster); sampled peak working set 27.2 MiB vs 3.8 MiB (7.16x lower); Rust binary size 192 KB for vram-fit and 268 KB for kv-handover-proxy](docs/img/benchmark-rust.svg)

**New in v2.0.0:**

- **Architecture-agnostic GGUF planning:** `vram-fit` reads `general.architecture` (`llama`, `qwen2`, `qwen3`, `gemma2`, `deepseek2`), accepts per-layer `attention.head_count_kv` arrays (`U64Array`), caps KV tokens at `attention.sliding_window` for sliding-window models (`gemma2`), computes MLA KV size from `attention.kv_lora_rank + attention.qk_rope_head_dim` (`deepseek2`), and maps GGUF tensor type 20 to `"IQ4_NL"` (fix). The GGUF handling is an MIT-licensed adaptation of `gguf-parser-go`.
- **`kv-handover-proxy` health and TTL cleanup:** adds `GET /health` → `{"status":"ok","service":"kv-handover-proxy"}` and `cleanup_stale_kv_dirs`, which removes only `kv-handover-*` temporary files/directories older than the given TTL and leaves newer entries and other files alone. The proxy is an MIT-licensed adaptation of `llama-swap`.
- **Prebuilt static binaries:** every `v2.0.0` [Release](https://github.com/vandrak/2gb-vram-llm-orchestrator/releases/tag/v2.0.0) publishes `vram-fit` and `kv-handover-proxy` for Linux x86_64 (static musl) and Windows x86_64 (`+crt-static`), plus `SHA256SUMS.txt`. The workflow builds with `cargo build --release --locked` and zero third-party crates.

`vram-fit` defaults to `q8_0` for both KV caches. Explicit `--ctv q4_0` emits a warning due to observed Vulkan repetition-loop risk. The Python `draft_and_patch.py` self-test prints `SELF_TEST OK`; its suite includes four failure-path tests.

#### Prebuilt v2.0.0 binaries

See [Quickstart: Rust static binaries (v2.0.0)](#quickstart-rust-static-binaries-v200) above for the release download commands (Linux x86_64 static musl, Windows x86_64 `+crt-static`, `SHA256SUMS.txt`) and the source build (`cd rust && cargo build --release --locked`).

### 6. Separate ASUS CUDA/Vulkan observations

On the separately reported ASUS GTX 850M (`sm_50`, `llama.cpp` `e922afc`), CUDA prompt processing measured 5.83x for `coder-1.5b` and 5.95x for `qwen35-4b-iq3-cuda`; generation was 0.97x and 1.02x respectively. `minicpm5-2b` stayed on Vulkan: its prompt rate was 4.12x, but generation was 0.92x. These are hardware-specific observations, not this repository's default backend recommendation. Full notes: [`rust/README.md`](rust/README.md).

---

## Repository Contents

```text
.
├── .gitignore
├── LICENSE
├── README.md / README.tr.md
├── configs/
│   └── llama-swap.example.yaml   # 5-profile 2 GB VRAM llama-swap template
├── docs/
│   └── benchmarks.md             # KV cache, VRAM budget, shadow build & CPU OCR methodology
├── rust/                         # std-only vram-fit and kv-handover-proxy
├── src/
│   └── draft_and_patch.py        # Stdlib-only Draft-and-Patch & Multi-Candidate Arbiter skeleton
└── systemd/
    ├── edge-health.py            # Lightweight read-only HTTP /health probe
    ├── edge-health.service       # User systemd unit for edge-health.py
    ├── llama-swap.service        # User systemd unit for llama-swap
    ├── shadow-eval.service       # Weekly evaluation unit (DRY-RUN by default)
    └── shadow-eval.timer         # Weekly systemd timer
```

---

## 2 GB VRAM / 4 GB VRAM Tuning and Setup

1. **Build `llama.cpp` with Vulkan (or CUDA if supported):**
   Enable native CPU flags (`-DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON`) so partially offloaded layers (`-ngl < 99`) execute efficiently on CPU.
2. **Configure `llama-swap`:**
   Copy `configs/llama-swap.example.yaml` to `~/.config/llama-swap/config.yaml` and replace `/path/to/...` with your binary, model, and slot-cache paths.
   - For **2 GB VRAM**, keep the `<= 1900 MiB` ceiling (`-ngl 22` for 4B IQ3_M, `q8_0` or `f16` KV).
   - For **4 GB VRAM**, you can raise `-ngl` on 4B–7B models and keep `f16` KV cache across more profiles while preserving `exclusive: true` to avoid fragmentation.
3. **Install User Systemd Units (Optional):**
   Copy the unit files from `systemd/` to `~/.config/systemd/user/`, adjust paths, and run:
   ```bash
   systemctl --user daemon-reload
   systemctl --user enable --now llama-swap.service edge-health.service
   ```
4. **Verify the Rust Planner Offline:**
   ```bash
   ./vram-fit MODEL.gguf --vram-mib 1920 --ctx 4096 --backend auto --format json
   ./kv-handover-proxy --help
   ```
   Optional Python reference helper (not required): `python3 src/draft_and_patch.py --self-test` prints `SELF_TEST OK draft_and_patch=patch(patch-4b) arbiter_candidate=1`.
5. **Check Node Health Probe (`GET http://127.0.0.1:8081/health`):**
   ```json
   {
     "timestamp": "2026-12-07T12:00:00+0000",
     "hostname": "edge-node",
     "llama_swap": {
       "unit": "active",
       "port": 8080,
       "port_open": true
     },
     "disk_free_gib": 142.5,
     "gpu": {
       "available": "true",
       "temp_c": "33",
       "vram_used_mib": "0",
       "vram_total_mib": "2048",
       "util_pct": "0"
     }
   }
   ```

---

## FAQ

**Can several local LLMs share a 2 GB VRAM GPU?**
Yes, one at a time: `llama-swap` with an `exclusive: true` group and a 120 s idle `ttl`. Process teardown returns VRAM to `0 / 2048 MiB` when idle.

**Why did `q4_0` KV cache fail on `coder-1.5b` under Vulkan?**
In a 10-task deterministic coding test (`-c 8192`, `temperature=0`, `seed=42`), `q4_0` passed 1/10 with repetition loops and early stops. `f16` (1243 MiB) and `q8_0` (1141 MiB) both passed 10/10.

**Does this work on 4 GB VRAM GPUs?**
Not measured. The same layout should apply, with room to raise `-ngl` or keep `f16` KV cache on more profiles. If you tried it on 4 GB, please share a [hardware report](https://github.com/vandrak/2gb-vram-llm-orchestrator/issues/new?template=donanim-sonucu.yml).

## Contributing

Measured this on your own low-VRAM GPU? Fill in the [hardware report form](https://github.com/vandrak/2gb-vram-llm-orchestrator/issues/new?template=donanim-sonucu.yml); results from other cards are added to the table. Details: [CONTRIBUTING.md](CONTRIBUTING.md), and [AGENTS.md](AGENTS.md) for agents.

## Related projects

These run next to the local agents set up here, with no GPU and no model calls:

- [turkcelint](https://github.com/vandrak/turkcelint): checks that a Turkish rewrite kept its numbers, dates, negations and conditions. Useful when the rewrite comes from a small local model.
- [turkce-tetik](https://github.com/vandrak/turkce-tetik): routes Turkish prompts to the matching agent skill with local rules, before any model call.

## Author

Built by [Süleyman Arif Gürü](https://www.sektorpostasi.com/yazarlar/suleyman-arif-guru/), a digital marketing and SEO specialist. He writes about Turkish SEO, AI search and measurement on [Sektör Postası](https://www.sektorpostasi.com/); more tools at [github.com/vandrak](https://github.com/vandrak).

## License

[MIT License](LICENSE) © 2026 vandrak. You may use, modify and distribute the code, including commercially, as long as the copyright and license notice are kept. The software is provided "as is", without warranty.
