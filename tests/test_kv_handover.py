import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kv_handover_proxy import HandoverProxy, State, should_handover


class MockBackend:
    def __init__(self, root, name, fail_route=None, block_route=None):
        self.root, self.name, self.fail_route, self.block_route = Path(root), name, fail_route, block_route
        self.calls = []; self.cancel = threading.Event()
    def post(self, route, payload=None, timeout=1):
        self.calls.append((route, payload))
        if route == self.block_route: raise TimeoutError("mock timeout")
        if route == self.fail_route: raise OSError("mock backend failure")
        if route.endswith("action=save"):
            Path(payload["filename"]).write_bytes(b"mock kv state")
        return json.dumps({"backend": self.name, "route": route}).encode()


class HandoverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.cuda, self.vulkan = MockBackend(self.root, "cuda"), MockBackend(self.root, "vulkan")
    def tearDown(self): self.tmp.cleanup()
    def test_cost_threshold(self):
        self.assertTrue(should_handover(2, 3, 1, 1)); self.assertFalse(should_handover(1, 1, 1, 1))
    def test_handover_sequence_and_cleanup(self):
        proxy = HandoverProxy(self.cuda, self.vulkan, self.root, cost=(2, 2, 1, 1))
        result = json.loads(proxy.complete({"model": "test", "messages": []}))
        self.assertEqual(result["route"], "/v1/internal/decode")
        self.assertEqual(proxy.state, State.DONE)
        routes = [x[0] for x in self.cuda.calls + self.vulkan.calls]
        self.assertIn("/slots/0?action=save", routes); self.assertIn("/slots/0?action=restore", routes)
        self.assertEqual(list(self.root.iterdir()), [])
    def test_fallback_when_cost_not_worth_it(self):
        proxy = HandoverProxy(self.cuda, self.vulkan, self.root, cost=(1, 1, 1, 1))
        proxy.complete({}); self.assertEqual(proxy.state, State.FALLBACK)
        self.assertEqual([c[0] for c in self.vulkan.calls], ["/v1/chat/completions"])
    def test_failure_fallback_and_temp_cleanup(self):
        self.cuda.fail_route = "/slots/0?action=save"
        proxy = HandoverProxy(self.cuda, self.vulkan, self.root, cost=(3, 3, 1, 1))
        proxy.complete({}); self.assertEqual(proxy.state, State.FALLBACK)
        self.assertEqual(self.vulkan.calls[-1][0], "/v1/chat/completions")
        self.assertEqual(list(self.root.iterdir()), [])
    def test_timeout_fallback_and_cleanup(self):
        self.vulkan.block_route = "/v1/internal/decode"
        proxy = HandoverProxy(self.cuda, self.vulkan, self.root, cost=(3, 3, 1, 1))
        proxy.complete({}); self.assertEqual(proxy.state, State.FALLBACK)
        self.assertEqual(list(self.root.iterdir()), [])
    def test_cancel_falls_back_and_cleans(self):
        event = threading.Event(); event.set()
        proxy = HandoverProxy(self.cuda, self.vulkan, self.root, cost=(3, 3, 1, 1))
        proxy.complete({}, event); self.assertEqual(proxy.state, State.FALLBACK)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__": unittest.main()
