#!/usr/bin/env python3
"""Draft-and-Patch and Multi-Candidate Arbiter orchestration skeleton.

Stdlib-only reference implementation for 2 GB VRAM edge nodes running
llama-swap. Demonstrates two low-VRAM inference patterns:
1. draft_and_patch(): fast 1.5B draft -> deterministic validator -> targeted 4B patch.
2. multi_candidate_arbiter(): short bounded candidates filtered by deterministic rules.

Run `--self-test` for an offline verification using mock model responses.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from typing import Any, Callable, Dict, List, Optional

DEFAULT_SWAP_URL = os.environ.get("EDGE_SWAP_URL", "http://127.0.0.1:8080")
VALIDATOR_TIMEOUT_S = 15

SYSTEM_PROMPT_DRAFT = (
    "You are a concise, deterministic coding assistant. "
    "Implement the requested specification cleanly in a single fenced code block."
)

SYSTEM_PROMPT_PATCH = (
    "You are a concise, deterministic code repair assistant. "
    "Fix the broken draft using ONLY the deterministic validator error below. "
    "Return ONLY the corrected code inside a single fenced code block."
)


def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def extract_code_block(text: str) -> str:
    """Extract the first fenced code block, or return trimmed text if none."""
    match = re.search(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", text or "", flags=re.DOTALL)
    return (match.group(1) if match else (text or "")).strip()


def normalize_stderr(err: str, max_lines: int = 12) -> str:
    """Trim validator stderr to concise, deterministic feedback."""
    lines = [line.rstrip() for line in (err or "").splitlines() if line.strip()]
    return "\n".join(lines[:max_lines]) if lines else "Unknown validation error"


def validate_code(code: str, filename: str) -> Dict[str, Any]:
    """Run deterministic syntax/format validation based on file extension."""
    if not code or not code.strip():
        return {"ok": False, "validator": "non_empty", "error": "Empty code output"}

    ext = os.path.splitext(filename)[1].lower()
    if ext == ".json":
        try:
            json.loads(code)
            return {"ok": True, "validator": "json.loads", "error": ""}
        except json.JSONDecodeError as exc:
            return {"ok": False, "validator": "json.loads", "error": str(exc)}

    if ext == ".py":
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = os.path.join(tmpdir, "draft.py")
            pyc_path = os.path.join(tmpdir, "draft.pyc")
            with open(tmp_path, "w", encoding="utf-8") as tmp:
                tmp.write(code)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import py_compile, sys; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)",
                    tmp_path,
                    pyc_path,
                ],
                capture_output=True,
                text=True,
                timeout=VALIDATOR_TIMEOUT_S,
            )
            if proc.returncode == 0:
                return {"ok": True, "validator": "py_compile", "error": ""}
            return {"ok": False, "validator": "py_compile", "error": proc.stderr or proc.stdout}

    return {"ok": True, "validator": "basic", "error": ""}


def call_openai_chat(
    swap_url: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.1,
    max_tokens: int = 512,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Call llama-swap OpenAI-compatible /v1/chat/completions endpoint."""
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{swap_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = (data.get("choices") or [{}])[0]
    return {"content": (choice.get("message") or {}).get("content", "")}


def _invoke_model(
    swap_url: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    generate_fn: Optional[Callable[[str, List[Dict[str, str]], float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if generate_fn is not None:
        return generate_fn(model, messages, temperature)
    return call_openai_chat(swap_url, model, messages, temperature=temperature, max_tokens=max_tokens)


def draft_and_patch(
    task_spec: str,
    filename: str,
    swap_url: str = DEFAULT_SWAP_URL,
    draft_model: str = "coder-1.5b",
    patch_model: str = "patch-4b",
    generate_fn: Optional[Callable[[str, List[Dict[str, str]], float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Generate a fast draft, validate deterministically, and patch with a larger model on failure."""
    draft_messages = [
        {"role": "system", "content": SYSTEM_PROMPT_DRAFT},
        {"role": "user", "content": f"Target file: {filename}\n\n{task_spec}"},
    ]
    raw_draft = _invoke_model(swap_url, draft_model, draft_messages, 0.1, 512, generate_fn)
    draft_code = extract_code_block(strip_think_tags(raw_draft.get("content", "")))
    v1 = validate_code(draft_code, filename)
    if v1["ok"]:
        return {"status": "ok", "path": "draft", "model": draft_model, "code": draft_code, "validation": v1}

    err_summary = normalize_stderr(v1.get("error", ""))
    patch_messages = [
        {"role": "system", "content": SYSTEM_PROMPT_PATCH},
        {
            "role": "user",
            "content": (
                f"Target file: {filename}\n"
                f"Validator ({v1.get('validator')}) error:\n{err_summary}\n\n"
                f"Broken draft:\n```\n{draft_code}\n```\n"
                "Return ONLY the corrected code."
            ),
        },
    ]
    raw_patch = _invoke_model(swap_url, patch_model, patch_messages, 0.1, 512, generate_fn)
    patched_code = extract_code_block(strip_think_tags(raw_patch.get("content", "")))
    v2 = validate_code(patched_code, filename)
    return {
        "status": "ok" if v2["ok"] else "failed",
        "path": "patch",
        "model": patch_model,
        "code": patched_code,
        "initial_error": v1.get("error", ""),
        "validation": v2,
    }


def multi_candidate_arbiter(
    task_spec: str,
    filename: str,
    rule_fn: Optional[Callable[[str], bool]] = None,
    num_candidates: int = 3,
    swap_url: str = DEFAULT_SWAP_URL,
    model: str = "coder-1.5b",
    generate_fn: Optional[Callable[[str, List[Dict[str, str]], float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Generate up to 3 short candidates; select the first passing deterministic checks."""
    count = max(1, min(int(num_candidates), 3))
    temperatures = [0.0, 0.2, 0.4]
    errors: List[str] = []

    for idx in range(count):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_DRAFT},
            {"role": "user", "content": f"Candidate #{idx + 1} for {filename}:\n\n{task_spec}"},
        ]
        raw = _invoke_model(swap_url, model, messages, temperatures[idx], 160, generate_fn)
        code = extract_code_block(strip_think_tags(raw.get("content", "")))
        v = validate_code(code, filename)
        if v["ok"] and (rule_fn is None or bool(rule_fn(code))):
            return {"status": "ok", "selected_candidate": idx, "attempts": idx + 1, "code": code, "validation": v}
        errors.append(v.get("error") or "Rejected by rule_fn")

    return {"status": "failed", "selected_candidate": None, "attempts": count, "errors": errors}


def self_test() -> int:
    """Offline self-test using deterministic mock responses (no server required)."""
    def mock_draft_then_patch(model: str, _messages: List[Dict[str, str]], _temp: float) -> Dict[str, Any]:
        if model == "coder-1.5b":
            return {"content": "```python\ndef add(a, b)\n    return a + b\n```"}
        return {"content": "```python\ndef add(a, b):\n    return a + b\n```"}

    dp_res = draft_and_patch(
        task_spec="Write a Python function add(a, b) returning their sum.",
        filename="add.py",
        generate_fn=mock_draft_then_patch,
    )
    assert dp_res["status"] == "ok", f"draft_and_patch failed: {dp_res}"
    assert dp_res["path"] == "patch", f"expected patch path: {dp_res}"
    assert dp_res["model"] == "patch-4b", f"expected patch-4b: {dp_res}"

    attempts = {"n": 0}

    def mock_arbiter(_model: str, _messages: List[Dict[str, str]], _temp: float) -> Dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return {"content": "```python\ndef square(x):\n    return x * 2\n```"}
        return {"content": "```python\ndef square(x):\n    return x * x\n```"}

    arb_res = multi_candidate_arbiter(
        task_spec="Write square(x) returning x * x.",
        filename="square.py",
        rule_fn=lambda code: "x * x" in code,
        generate_fn=mock_arbiter,
    )
    assert arb_res["status"] == "ok", f"multi_candidate_arbiter failed: {arb_res}"
    assert arb_res["selected_candidate"] == 1, f"expected candidate 1: {arb_res}"

    # Failure-case coverage via generate_fn.
    # 1) Empty draft response must not be treated as success even if patch returns valid code.
    empty_calls: List[str] = []

    def mock_empty_draft(model: str, _messages: List[Dict[str, str]], _temp: float) -> Dict[str, Any]:
        empty_calls.append(model)
        if model == "coder-1.5b":
            return {"content": ""}
        return {"content": "```python\ndef add(a, b):\n    return a + b\n```"}

    empty_res = draft_and_patch(task_spec="add", filename="add.py", generate_fn=mock_empty_draft)
    assert empty_res["path"] == "patch", f"empty draft should fall through to patch: {empty_res}"
    assert empty_res["initial_error"] == "Empty code output", f"unexpected empty error: {empty_res}"
    assert empty_calls == ["coder-1.5b", "patch-4b"], f"unexpected calls for empty draft: {empty_calls}"

    # 2) Empty response on both models must be reported as failed, not ok.
    empty_both_calls: List[str] = []

    def mock_empty_both(model: str, _messages: List[Dict[str, str]], _temp: float) -> Dict[str, Any]:
        empty_both_calls.append(model)
        return {"content": ""}

    empty_both_res = draft_and_patch(task_spec="add", filename="add.py", generate_fn=mock_empty_both)
    assert empty_both_res["status"] == "failed", f"empty responses must fail: {empty_both_res}"
    assert empty_both_res["validation"]["ok"] is False, f"empty validation must be false: {empty_both_res}"
    assert empty_both_calls == ["coder-1.5b", "patch-4b"], f"unexpected calls for empty both: {empty_both_calls}"

    # 3) Two broken JSON outputs (draft then patch) must not succeed.
    broken_calls: List[str] = []

    def mock_broken_json(model: str, _messages: List[Dict[str, str]], _temp: float) -> Dict[str, Any]:
        broken_calls.append(model)
        return {"content": "{not valid json" if model == "coder-1.5b" else "{still not valid"}

    broken_res = draft_and_patch(task_spec="json", filename="data.json", generate_fn=mock_broken_json)
    assert broken_res["status"] == "failed", f"broken JSON must fail: {broken_res}"
    assert broken_res["validation"]["ok"] is False, f"broken JSON validation must be false: {broken_res}"
    assert broken_res["validation"]["validator"] == "json.loads", f"unexpected validator: {broken_res}"
    assert broken_res["initial_error"], f"initial JSON error must be recorded: {broken_res}"
    assert broken_calls == ["coder-1.5b", "patch-4b"], f"unexpected calls for broken JSON: {broken_calls}"

    # 4) All candidates rejected by rule_fn -> failed with no selected candidate.
    reject_calls: List[str] = []

    def mock_reject(_model: str, _messages: List[Dict[str, str]], _temp: float) -> Dict[str, Any]:
        reject_calls.append(_model)
        return {"content": "```python\ndef rejected(x):\n    return x\n```"}

    reject_res = multi_candidate_arbiter(
        task_spec="Write square(x) returning x * x.",
        filename="square.py",
        rule_fn=lambda code: "x * x" in code,
        num_candidates=3,
        generate_fn=mock_reject,
    )
    assert reject_res["status"] == "failed", f"all rejected candidates must fail: {reject_res}"
    assert reject_res["selected_candidate"] is None, f"no candidate should be selected: {reject_res}"
    assert reject_res["attempts"] == 3, f"expected 3 attempts: {reject_res}"
    assert len(reject_res["errors"]) == 3, f"expected 3 rejection errors: {reject_res}"
    assert all("Rejected by rule_fn" in e for e in reject_res["errors"]), f"unexpected errors: {reject_res}"
    assert len(reject_calls) == 3, f"expected 3 mock calls, got {reject_calls}"

    # 5) Valid Python on the first draft must succeed and never call the patch model.
    first_ok_calls: List[str] = []

    def mock_first_ok(model: str, _messages: List[Dict[str, str]], _temp: float) -> Dict[str, Any]:
        first_ok_calls.append(model)
        return {"content": "```python\ndef add(a, b):\n    return a + b\n```"}

    first_ok_res = draft_and_patch(task_spec="add", filename="add.py", generate_fn=mock_first_ok)
    assert first_ok_res["status"] == "ok", f"first-try valid Python must succeed: {first_ok_res}"
    assert first_ok_res["path"] == "draft", f"expected draft path: {first_ok_res}"
    assert first_ok_res["model"] == "coder-1.5b", f"unexpected model: {first_ok_res}"
    assert first_ok_res["validation"]["ok"] is True, f"validation must be true: {first_ok_res}"
    assert first_ok_calls == ["coder-1.5b"], f"patch-4b must not be called: {first_ok_calls}"

    print(
        f"SELF_TEST OK draft_and_patch={dp_res['path']}({dp_res['model']}) "
        f"arbiter_candidate={arb_res['selected_candidate']}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Micro-VRAM draft-and-patch orchestrator")
    parser.add_argument("--self-test", action="store_true", help="Run offline mock self-test")
    parser.add_argument("--task", default="Write a Python function fib(n) returning the nth Fibonacci number.")
    parser.add_argument("--file", default="fib.py")
    parser.add_argument("--swap-url", default=DEFAULT_SWAP_URL)
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    result = draft_and_patch(task_spec=args.task, filename=args.file, swap_url=args.swap_url)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
