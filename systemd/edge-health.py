#!/usr/bin/env python3
"""Lightweight read-only HTTP health probe for a micro-VRAM edge node.

Stdlib-only template. Binds to loopback by default and reports systemd user
unit status, TCP port reachability, disk usage, and GPU telemetry without
exposing secrets or accepting unauthenticated mutations.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

BIND_HOST = os.environ.get("EDGE_HEALTH_HOST", "127.0.0.1")
BIND_PORT = int(os.environ.get("EDGE_HEALTH_PORT", "8081"))
SWAP_URL = os.environ.get("EDGE_SWAP_URL", "http://127.0.0.1:8080")


def swap_host_port() -> tuple[str, int]:
    parsed = urlparse(SWAP_URL)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 8080)
    return host, port


def is_port_open(host: str, port: int, timeout_s: float = 1.0) -> bool:
    candidates = [(host, port)]
    if host != "127.0.0.1":
        candidates.append(("127.0.0.1", port))
    for target in candidates:
        try:
            with socket.create_connection(target, timeout=timeout_s):
                return True
        except OSError:
            pass
    return False


def check_unit_active(unit_name: str) -> str:
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-active", unit_name],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def check_gpu() -> dict[str, str]:
    if not shutil.which("nvidia-smi"):
        return {"available": "false"}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        temp_c, vram_used, vram_total, util = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "available": "true",
            "temp_c": temp_c,
            "vram_used_mib": vram_used,
            "vram_total_mib": vram_total,
            "util_pct": util,
        }
    except Exception:
        return {"available": "error"}


def build_health_payload() -> dict:
    host, port = swap_host_port()
    disk = shutil.disk_usage("/")
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": socket.gethostname(),
        "llama_swap": {
            "unit": check_unit_active("llama-swap.service"),
            "port": port,
            "port_open": is_port_open(host, port),
        },
        "disk_free_gib": round(disk.free / (1024 ** 3), 2),
        "gpu": check_gpu(),
    }


class HealthHandler(BaseHTTPRequestHandler):
    server_version = "edge-health"

    def log_message(self, fmt: str, *args) -> None:
        return

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/health":
            body = json.dumps(build_health_payload(), indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return

        body = json.dumps({"error": "not_found", "endpoints": ["/health"]}).encode("utf-8")
        self.send_response(404)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer((BIND_HOST, BIND_PORT), HealthHandler)
    print(f"edge-health listening on http://{BIND_HOST}:{BIND_PORT}/health")
    server.serve_forever()


if __name__ == "__main__":
    main()
