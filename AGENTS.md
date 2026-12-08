# AGENTS.md

For agents and contributors changing this repository. To use the setup, read [README.md](README.md).

## Layout

- `configs/llama-swap.example.yaml`: the 5-profile template. Keep `/path/to/...` placeholders; never commit real local paths.
- `docs/benchmarks.md`: methodology and raw numbers behind the README tables.
- `src/draft_and_patch.py`: Python standard library only. `python3 src/draft_and_patch.py --self-test` must print `SELF_TEST OK`.
- `systemd/`: user units. `shadow-eval.service` stays DRY-RUN by default.

## Rules

- Every number in the README comes from a measurement in `docs/benchmarks.md`. Add the measurement before the number; mark unmeasured cases as "not measured".
- No third-party Python packages in `src/` or `systemd/edge-health.py`.
- `README.md` (English) and `README.tr.md` (Turkish) are updated together.
- Hardware reports from other GPUs go into a separate table with the reporter's card, driver and llama.cpp version.
