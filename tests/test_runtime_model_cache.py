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

    def test_before_evict_called_and_can_reclaim_mmap_space(self):
        events = []
        def free_mmaps():
            events.append("free")
            # Releasing resident mmap recovers external space so eviction is skipped.
            self.external = 0
        manager = RuntimeModelCache(self.comfy, self.drive, enabled=True, disk_usage=self.disk,
                                    min_reserve=200, reserve_ratio=.15, cache_ratio=.60,
                                    before_evict=free_mmaps)
        manager.configure(self.specs, self.sources, self.manifest)
        manager.prepare(graph("a.safetensors"))
        self.external = 450
        manager.prepare(graph("shared.safetensors"))
        self.assertEqual(events, ["free"])
        self.assertEqual(manager.status()["evicted"], 0)
        self.assertEqual(manager.status()["used"], 500)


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

    def test_priority_and_cold_wave_and_unmonitor_and_job_cancel(self):
        unmonitored = []
        cancel_seen = threading.Event()
        release_copy = threading.Event()
        calls = []

        class CancelableCache:
            supports_job_cancel = True
            before_evict = None
            def prepare(self, wf, cancel_event=None):
                calls.append(wf)
                if len(calls) == 1:
                    if cancel_event.wait(2):
                        cancel_seen.set()
                        from runtime_model_cache import PreparationCancelled
                        raise PreparationCancelled("cancelled")
                    release_copy.wait(2)
            def status(self):
                return {"phase": "idle"}
            def cancel(self):
                release_copy.set()
            def required(self, wf):
                return set()

        def request(url, path, payload):
            if path == "/queue":
                return {"queue_running": [], "queue_pending": []}
            if path == "/prompt":
                return {"prompt_id": payload["prompt_id"]}
            if path == "/free":
                return {}
            if path.startswith("/history/"):
                return {}
            raise AssertionError(path)

        with tempfile.TemporaryDirectory() as temp:
            pool = AdaptivePool(request, "http://localhost:8188", "test",
                                temp, temp, temp, lambda _: None,
                                telemetry=lambda: None, model_cache=CancelableCache(),
                                unmonitor_worker=unmonitored.append, idle_retire_seconds=60)
            try:
                self.assertEqual(pool.model_cache.before_evict, pool.free_primary)
                first = pool.submit(graph("a.safetensors"), profile="p1")
                pool.tick()
                self.assertTrue(pool.cancel_pending(first))
                self.assertTrue(cancel_seen.wait(2))
                for _ in range(50):
                    pool.tick()
                    if pool.preparation is None:
                        break
                    time.sleep(.01)
                self.assertIsNone(pool.preparation)
                # Priority job jumps ahead of queued normal job
                normal = pool.submit(graph("b.safetensors"), profile="p1")
                urgent = pool.submit(graph("c.safetensors"), profile=None, priority=True)
                self.assertEqual(pool.pending[0], urgent)
                self.assertEqual(pool.pending[1], normal)
                # Cold wave completes cleanly -> marks warm instead of blacklisting
                pool.wave = {"ids": ("x", "y"), "key": "p1", "ok": True, "cold": True,
                             "baseline": 10.0, "started": time.monotonic() - 100.0}
                pool.pending.clear()
                pool.tick()
                self.assertNotIn("p1", pool.blocked)
                self.assertIn("p1", pool.secondary_warm_profiles)
                # Retiring secondary invokes unmonitor_worker
                pool.ready = True
                pool.retire_secondary()
                self.assertEqual(unmonitored, ["http://127.0.0.1:8189"])
            finally:
                pool.close()

    def test_cross_profile_and_short_batch_overlap_and_exact_reasons(self):
        from adaptive_pool import overlap_reason
        sample = {"total": 98304, "used": 26000, "util": 45, "ram_total": 160000, "ram_used": 32000}
        p5 = {"gpu": 22000, "ram": 24000, "seconds": 12.0}
        p6 = {"gpu": 24000, "ram": 25000, "seconds": 15.0}
        self.assertIsNone(overlap_reason(p5, sample, [40, 45, 50], other_profile=p6))
        self.assertEqual(overlap_reason({"gpu": 55000, "ram": 24000, "seconds": 40}, sample, [40, 45, 50]), "serial_vram")
        self.assertEqual(overlap_reason(p5, sample, [90, 92, 95]), "serial_gpu_busy")
        self.assertEqual(overlap_reason(None, sample, [40, 45, 50]), "learning_serial")

        launched = []
        dispatched = []

        class SameWeightCache:
            def prepare(self, wf, cancel_event=None):
                pass
            def status(self):
                return {"phase": "idle"}
            def cancel(self):
                pass
            def required(self, wf):
                return {n["inputs"]["model_name"] for n in wf.values()}

        def request(url, path, payload):
            if path == "/queue":
                running_ids = [[0, pid] for u, pid in dispatched if u == url]
                return {"queue_running": running_ids, "queue_pending": []}
            if path == "/prompt":
                dispatched.append((url, payload["prompt_id"]))
                return {"prompt_id": payload["prompt_id"]}
            if path.startswith("/history/"):
                return {}
            raise AssertionError(path)

        with tempfile.TemporaryDirectory() as temp:
            pool = AdaptivePool(request, "http://localhost:8188", "test",
                                temp, temp, temp, lambda _: None,
                                telemetry=lambda: sample, model_cache=SameWeightCache())
            try:
                pool.profiles["p5"] = p5
                pool.profiles["p6"] = p6
                pool.launch_secondary = lambda: launched.append(True)
                # Queue 3 short jobs (12s + 15s + 12s): individual < 25s, but queued work 27s >= 25s
                j1 = pool.submit(graph("m.safetensors"), profile="p5")
                j2 = pool.submit(graph("m.safetensors"), profile="p6")
                j3 = pool.submit(graph("m.safetensors"), profile="p5")
                pool.tick()  # starts prepare
                for _ in range(50):
                    pool.tick()
                    if pool.active:
                        break
                    time.sleep(.01)
                self.assertIn(j1, pool.active.values())
                # Collect 3 telemetry samples -> triggers batch-aware launch_secondary despite 12s < 25s
                for _ in range(3):
                    pool.tick()
                self.assertEqual(len(launched), 1)
                # Once worker 2 is ready, p6 overlaps with p5 because both share weights & fit VRAM
                pool.ready = True
                pool.tick()
                self.assertEqual(pool.status()["reason"], "parallel")
                self.assertEqual(len(pool.active), 2)
                self.assertIn(j2, pool.active.values())
                self.assertIn(j3, pool.pending)
            finally:
                pool.close()


if __name__ == "__main__":
    unittest.main()
