# Changelog

All notable changes to `2gb-vram-llm-orchestrator` are recorded here.

## [2.0.0] - 2026-12-25

### Added

- **Standard-library Rust tools (`rust/`):** zero-dependency `vram-fit` VRAM/offload planner and `kv-handover-proxy` HTTP handover proxy with serialized handovers, cost gate, timeout/error/cancel fallback and temporary KV cleanup.
- **Architecture-agnostic GGUF planning:** `vram-fit` reads `general.architecture` (`llama`, `qwen2`, `qwen3`, `gemma2`, `deepseek2`), per-layer `attention.head_count_kv` arrays (`U64Array`), `attention.sliding_window` KV token cap, MLA KV sizing via `attention.kv_lora_rank + attention.qk_rope_head_dim` for `deepseek2`, and maps tensor type 20 to `IQ4_NL`. GGUF parsing is an MIT-licensed adaptation of `gguf-parser-go`.
- **Proxy health and stale KV cleanup:** `GET /health` returns `{"status":"ok","service":"kv-handover-proxy"}`; `cleanup_stale_kv_dirs` removes only `kv-handover-*` temp entries older than the TTL. MIT-licensed adaptation of `llama-swap`.
- **Rust CI and release workflows:** `.github/workflows/rust.yml` runs `cargo test`, `cargo clippy --all-targets -- -D warnings` and `cargo build --release` on Ubuntu and Windows. `.github/workflows/release.yml` (tags `v*` or manual dispatch) builds static `x86_64-unknown-linux-musl` and `x86_64-pc-windows-msvc` (`+crt-static`) binaries with `cargo build --release --locked` and publishes them with `SHA256SUMS.txt`.
- **Benchmark chart:** `docs/img/benchmark-rust.svg` shows the verified Windows fixture measurements: Python 130.56 ms → Rust 23.09 ms (5.65x faster), peak working set 27.2 MiB → 3.8 MiB (7.16x lower), binaries 192 KB (`vram-fit`) and 268 KB (`kv-handover-proxy`), 0 differing result fields.

### Documentation

- `README.md`, `README.tr.md` and `rust/README.md` document the v2.0.0 Rust tools, add Rust CI and std-only badges, and link the v2.0.0 release binaries.
- `llms.txt` lists the Rust tools and release assets.

## [1.0.0] - 2026-12-07

- Initial release: 5-profile `llama-swap` configuration under a 1900 MiB VRAM ceiling on a 2 GB GTX 850M, KV cache A/B measurements, stdlib-only Python `draft_and_patch.py`, `systemd` units and health probe.
