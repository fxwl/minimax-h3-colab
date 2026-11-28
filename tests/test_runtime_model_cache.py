"""CPU-only cache admission and scheduler isolation regression tests."""
import hashlib
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "toybox"))
from runtime_model_cache import RuntimeModelCache
from adaptive_pool import AdaptivePool


def graph(*names):
    return {str(i): {"class_type": "Loader", "inputs": {"model_name": name}}
            for i, name in enumerate(names)}


class DiskCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.comfy = self.root / "comfy"
        self.comfy.mkdir()
        self.drive = self.root / "drive"
        self.drive.mkdir()
        self.specs = []
        self.sources = []
        self.manifest = {}
        for name, size, byte in (("a.safetensors", 400, b"a"), ("b.safetensors", 400, b"b"),
                                 ("shared.safetensors", 100, b"s")):
            path = self.drive / name
            path.write_bytes(byte * size)
            self.specs.append(("test/repo", name, "diffusion_models"))
            self.sources.append(path)
            self.manifest[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        self.external = 0

    def disk(self, path):
        root = self.comfy / ".h3toybox-runtime-cache" / "weights"
        used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())
        return SimpleNamespace(total=1000, used=used+self.external, free=1000-used-self.external)

    def manager(self, enabled=True):
        manager = RuntimeModelCache(self.comfy, self.drive, enabled=enabled, disk_usage=self.disk,
                                    min_reserve=200, reserve_ratio=.15, cache_ratio=.60)
        manager.configure(self.specs, self.sources, self.manifest)
        return manager

    def target(self, name):
        return self.comfy / "models" / "diffusion_models" / name

    def test_lazy_attach_and_lru_switch(self):
        manager = self.manager()
        self.assertEqual(manager.status()["used"], 0)
        self.assertTrue(all(self.target(p.name).resolve() == p for p in self.sources))
        manager.prepare(graph("a.safetensors", "shared.safetensors"))
        self.assertEqual(manager.status()["used"], 500)
        self.assertNotEqual(self.target("a.safetensors").resolve(), self.sources[0])
        self.assertEqual(self.target("b.safetensors").resolve(), self.sources[1])
        shared = self.target("shared.safetensors").resolve()
        manager.prepare(graph("b.safetensors", "shared.safetensors"))
        self.assertEqual(manager.status()["used"], 500)
        self.assertEqual(manager.status()["evicted"], 400)
        self.assertEqual(self.target("a.safetensors").resolve(), self.sources[0])
        self.assertEqual(self.target("shared.safetensors").resolve(), shared)
        self.assertTrue(all(p.is_file() for p in self.sources))

    def test_low_disk_fallback_does_not_copy(self):
        self.external = 650
        manager = self.manager()
        manager.prepare(graph("a.safetensors", "shared.safetensors"))
        self.assertEqual(manager.status()["used"], 100)
        self.assertEqual(manager.status()["fallback"], 1)
        self.assertGreaterEqual(manager.status()["free"], 200)
        self.assertEqual(self.target("a.safetensors").resolve(), self.sources[0])

    def test_eviction_rechecks_actual_free_bytes(self):
        manager = self.manager()
        manager.prepare(graph("a.safetensors"))
        # Simulate disk consumption outside the cache, including a mapped file
        # whose blocks remain allocated after its directory entry is removed.
        self.external = 700
        manager.prepare(graph("b.safetensors"))
        self.assertEqual(manager.status()["used"], 0)
        self.assertEqual(self.target("b.safetensors").resolve(), self.sources[1])
        self.assertGreaterEqual(manager.status()["free"], 200)

    def test_copy_failure_removes_only_partial(self):
        manager = self.manager()
        original = manager._limits
        def limits():
            if manager.status()["phase"] == "copying":
                return SimpleNamespace(total=1000, used=850, free=150), 200, 600
            return original()
        # Avoid recursive status -> limits calls in the test hook.
        def pressure():
            if manager._status["phase"] == "copying":
                return SimpleNamespace(total=1000, used=850, free=150), 200, 600
            return original()
        with patch.object(manager, "_limits", side_effect=pressure):
            manager.prepare(graph("a.safetensors"))
        self.assertEqual(manager.status()["used"], 0)
        self.assertEqual(manager.status()["fallback"], 1)
        self.assertEqual(self.target("a.safetensors").resolve(), self.sources[0])
        self.assertFalse(list(manager.weights.rglob("*.h3partial")))

    def test_only_drive_releases_verified_legacy_copy(self):
        target = self.target("a.safetensors")
        target.parent.mkdir(parents=True)
        target.write_bytes(self.sources[0].read_bytes())
        manager = self.manager(enabled=False)
        self.assertTrue(target.is_symlink())
        self.assertEqual(target.resolve(), self.sources[0])
        manager.prepare(graph("a.safetensors"))
        self.assertEqual(manager.status()["used"], 0)
        self.assertEqual(target.read_bytes(), b"a"*400)

    def test_keep_conflicting_legacy_file(self):
        target = self.target("a.safetensors")
        target.parent.mkdir(parents=True)
        target.write_bytes(b"z"*400)
        with self.assertRaisesRegex(RuntimeError, "内容不一致"):
            self.manager()
        self.assertFalse(target.is_symlink())
        self.assertEqual(target.read_bytes(), b"z"*400)
        self.assertEqual(self.sources[0].read_bytes(), b"a"*400)

    def test_reopen_reuses_cache_and_missing_drive_is_not_evicted(self):
        manager = self.manager()
        manager.prepare(graph("a.safetensors"))
        local = self.target("a.safetensors").resolve()
        second = self.manager()
        self.assertEqual(second.status()["used"], 400)
        self.assertEqual(self.target("a.safetensors").resolve(), local)
        self.sources[0].unlink()
        self.external = 700
        second.prepare(graph("b.safetensors"))
        self.assertTrue(local.is_file())
        self.assertEqual(local.read_bytes(), b"a"*400)
        self.assertEqual(self.target("b.safetensors").resolve(), self.sources[1])

    def test_hash_mismatch_never_publishes_new_local_copy(self):
        manager = self.manager()
        self.sources[0].write_bytes(b"x"*400)
        with self.assertRaisesRegex(RuntimeError, "内容校验失败"):
            manager.prepare(graph("a.safetensors"))
        self.assertEqual(manager.status()["used"], 0)
        self.assertEqual(self.target("a.safetensors").resolve(), self.sources[0])


class CacheSchedulerTests(unittest.TestCase):
    def test_cache_prepare_runs_outside_scheduler_lock_and_waits_before_dispatch(self):
        started = threading.Event()
        release = threading.Event()
        prompts = []
        preparations = []
        class Cache:
            def prepare(self, wf):
                preparations.append(wf)
                started.set()
                if not release.wait(5):
                    raise RuntimeError("test timeout")
            def status(self):
                return {"phase": "copying"}
            def cancel(self):
                release.set()
            def required(self, wf):
                return set()
        def request(url, path, payload):
            if path == "/queue":
                return {"queue_running": [], "queue_pending": []}
            if path == "/prompt":
                prompts.append(payload["prompt_id"])
                return {"prompt_id": payload["prompt_id"]}
            if path.startswith("/history/"):
                return {}
            raise AssertionError(path)
        with tempfile.TemporaryDirectory() as temp:
            pool = AdaptivePool(request, "http://localhost:8188", "test",
                                temp, temp, temp, lambda _: None,
                                telemetry=lambda: None, model_cache=Cache())
            try:
                first = pool.submit(graph("a.safetensors"))
                pool.tick()
                self.assertTrue(started.wait(2))
                self.assertEqual(pool.status()["reason"], "preparing_models")
                self.assertEqual(prompts, [])
                self.assertTrue(pool.cancel_pending(first))
                second = pool.submit(graph("b.safetensors"))
                pool.tick()
                self.assertEqual(prompts, [])
                release.set()
                for _ in range(100):
                    pool.tick()
                    if prompts:
                        break
                    time.sleep(.01)
                self.assertEqual(len(prompts), 1)
                self.assertEqual(len(preparations), 2)
                self.assertIn(second, pool.active.values())
            finally:
                pool.close()

    def test_does_not_prepare_if_engine_queue_is_busy(self):
        class Cache:
            def prepare(self, wf):
                raise AssertionError("must not prepare while engine busy")
            def status(self):
                return {}
            def cancel(self):
                pass
        def request(url, path, payload):
            self.assertEqual(path, "/queue")
            return {"queue_running": [[0, "external"]], "queue_pending": []}
        with tempfile.TemporaryDirectory() as temp:
            pool = AdaptivePool(request, "http://localhost:8188", "test",
                                temp, temp, temp, lambda _: None,
                                telemetry=lambda: None, model_cache=Cache())
            try:
                pool.submit(graph("a.safetensors"))
                pool.tick()
                self.assertIsNone(pool.preparation)
                self.assertEqual(pool.status()["reason"], "waiting_engine")
            finally:
                pool.close()


if __name__ == "__main__":
    unittest.main()
