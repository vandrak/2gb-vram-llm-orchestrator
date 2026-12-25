"""Minimal OpenAI-compatible proxy with an injectable CUDA-to-Vulkan handover."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol


class Backend(Protocol):
    def post(self, route: str, payload: dict | None = None, timeout: float = 30) -> bytes: ...


class HTTPBackend:
    def __init__(self, base_url: str): self.base_url = base_url.rstrip("/")
    def post(self, route: str, payload: dict | None = None, timeout: float = 30) -> bytes:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.base_url + route, data=data,
                                     headers={"Content-Type": "application/json"} if data is not None else {}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as response: return response.read()


class State:
    IDLE = "idle"; PREFILL = "prefill"; SAVED = "saved"; SWITCHED = "switched"; RESTORED = "restored"; DECODE = "decode"; FALLBACK = "fallback"; DONE = "done"


def should_handover(t_saved_prefill: float, t_saved_decode: float, t_swap: float, t_kv_io: float) -> bool:
    return t_saved_prefill + t_saved_decode > t_swap + t_kv_io


class HandoverProxy:
    """Backend protocol: /v1/internal/prefill, slot save/restore, /v1/internal/decode."""
    def __init__(self, cuda: Backend, vulkan: Backend, temp_root: str | Path | None = None,
                 timeout: float = 30, cost=(1.0, 1.0, 0.5, 0.5)):
        self.cuda, self.vulkan, self.timeout, self.cost = cuda, vulkan, timeout, cost
        self.temp_root = Path(temp_root) if temp_root else None
        self.state = State.IDLE
        self._lock = threading.Lock()

    def _post(self, backend, route, payload=None): return backend.post(route, payload, self.timeout)

    def complete(self, request: dict, cancelled: threading.Event | None = None) -> bytes:
        cancelled = cancelled or threading.Event()
        with self._lock:
            self.state = State.IDLE
            if not should_handover(*self.cost):
                self.state = State.FALLBACK
                return self._post(self.vulkan, "/v1/chat/completions", request)
            work = Path(tempfile.mkdtemp(prefix="kv-handover-", dir=self.temp_root))
            kv = work / "slot-0.kv"
            try:
                self.state = State.PREFILL
                prefill = self._post(self.cuda, "/v1/internal/prefill", request)
                if cancelled.is_set(): raise InterruptedError("request cancelled")
                self.state = State.SAVED
                # llama-server writes slot state to this path on its local filesystem.
                self._post(self.cuda, "/slots/0?action=save", {"filename": str(kv)})
                if not kv.exists():
                    # Mock or compatible servers can return KV bytes instead of writing locally.
                    kv.write_bytes(prefill)
                if cancelled.is_set(): raise InterruptedError("request cancelled")
                self.state = State.SWITCHED
                self.state = State.RESTORED
                self._post(self.vulkan, "/slots/0?action=restore", {"filename": str(kv)})
                if cancelled.is_set(): raise InterruptedError("request cancelled")
                self.state = State.DECODE
                result = self._post(self.vulkan, "/v1/internal/decode", request)
                self.state = State.DONE
                return result
            except (Exception,):
                # A failed state transfer must not leave partial output or a mixed request.
                self.state = State.FALLBACK
                return self._post(self.vulkan, "/v1/chat/completions", request)
            finally:
                shutil.rmtree(work, ignore_errors=True)


class OpenAIHandler(BaseHTTPRequestHandler):
    proxy: HandoverProxy
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404); return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length))
            result = self.proxy.complete(request)
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(result))); self.end_headers(); self.wfile.write(result)
        except (ValueError, TimeoutError, urllib.error.URLError) as exc:
            body = json.dumps({"error": {"message": str(exc), "type": "backend_error"}}).encode()
            self.send_response(502); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, fmt, *args): pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda-url", required=True); p.add_argument("--vulkan-url", required=True)
    p.add_argument("--listen", default="127.0.0.1:8088"); p.add_argument("--temp-dir")
    p.add_argument("--timeout", type=float, default=30); p.add_argument("--saved-prefill", type=float, default=1)
    p.add_argument("--saved-decode", type=float, default=1); p.add_argument("--swap", type=float, default=.5); p.add_argument("--kv-io", type=float, default=.5)
    a = p.parse_args(); host, port = a.listen.rsplit(":", 1)
    proxy = HandoverProxy(HTTPBackend(a.cuda_url), HTTPBackend(a.vulkan_url), a.temp_dir, a.timeout,
                          (a.saved_prefill, a.saved_decode, a.swap, a.kv_io))
    handler = type("ConfiguredHandler", (OpenAIHandler,), {"proxy": proxy})
    ThreadingHTTPServer((host, int(port)), handler).serve_forever()

if __name__ == "__main__": main()
