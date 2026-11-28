import contextlib
import io
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "toybox"))
import colab_models as models


class DownloadPipelineTests(unittest.TestCase):
    def prefetch(self, root, names, ram, available, downloader, free_disk=None,
                 accelerate=True, show_progress=False):
        hf = types.ModuleType("huggingface_hub")
        hf.hf_hub_url = lambda repo, name: name
        hf.get_hf_file_metadata = lambda *args, **kwargs: types.SimpleNamespace(
            size=4096, commit_hash="test-revision")
        hf.hf_hub_download = downloader
        with patch.dict(sys.modules, {"huggingface_hub": hf}), \
             patch.object(models, "download_memory",
                          return_value=(ram * models.GIB, available * models.GIB)), \
             patch.object(models.shutil, "disk_usage",
                          return_value=types.SimpleNamespace(
                              free=free_disk if free_disk is not None else 100 * models.GIB)), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            paths = models.prefetch_cache(
                root / "drive",
                files=[("test/repo", name, "diffusion_models") for name in names],
                accelerate=accelerate, staging_root=root / "stage",
                show_progress=show_progress)
        return paths, output.getvalue()

    @staticmethod
    def write_weight(kwargs):
        target = Path(kwargs["local_dir"]) / kwargs["filename"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * 4096)
        return str(target)

    def test_live_memory_admission(self):
        gib = models.GIB
        for ram in (8, 12.7, 24, 64):
            self.assertEqual(models.download_cap(ram * gib, True), 6)
        self.assertEqual(models.download_cap(0, True), 1)
        self.assertFalse(models.can_start_download(12.7 * gib, 3 * gib, 1))
        self.assertTrue(models.can_start_download(12.7 * gib, 8 * gib, 4))
        self.assertTrue(models.can_start_download(12.7 * gib, 9.7 * gib, 5))
        self.assertFalse(models.can_start_download(12.7 * gib, 6 * gib, 5))
        self.assertFalse(models.can_start_download(12.7 * gib, 10 * gib, 6))
        self.assertEqual(models.download_cap(24 * gib, False), 1)

    def test_download_and_archive_overlap_with_one_download_slot(self):
        archive_started = threading.Event()
        next_download_started = threading.Event()
        original_change = models.DownloadProgress.change

        def change(progress, name, stage=None, **kwargs):
            original_change(progress, name, stage, **kwargs)
            if name == "a.safetensors" and stage == "archiving":
                archive_started.set()
                if not next_download_started.wait(8):
                    raise AssertionError("archive blocked the only download slot")

        def download(**kwargs):
            if kwargs["filename"] == "b.safetensors":
                if not archive_started.wait(8):
                    raise AssertionError("archive did not start")
                next_download_started.set()
            return self.write_weight(kwargs)

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(models.DownloadProgress, "change", change), \
             patch.object(models, "MAX_DOWNLOAD_WORKERS", 1):
            paths, _ = self.prefetch(Path(temp), ["a.safetensors", "b.safetensors"],
                                     8, 6, download)
            self.assertTrue(all(p.read_bytes() == b"x" * 4096 for p in paths))
            self.assertTrue(next_download_started.is_set())
            self.assertFalse(list((Path(temp) / "stage").rglob("*.safetensors")))

    def test_live_memory_allows_six_downloads_without_high_ram(self):
        for ram, available, count in [(12.7, 9.7, 6), (24, 20, 6)]:
            with self.subTest(ram=ram), tempfile.TemporaryDirectory() as temp, \
                 patch.object(models, "DOWNLOAD_ADMISSION_INTERVAL", .01):
                barrier = threading.Barrier(count, timeout=15)
                lock = threading.Lock()
                active = 0
                peak = 0

                def download(**kwargs):
                    nonlocal active, peak
                    with lock:
                        active += 1
                        peak = max(peak, active)
                    try:
                        barrier.wait()
                        return self.write_weight(kwargs)
                    finally:
                        with lock:
                            active -= 1

                names = [f"{i}.safetensors" for i in range(count)]
                paths, _ = self.prefetch(Path(temp), names, ram, available, download)
                self.assertEqual(peak, count)
                self.assertTrue(all(p.stat().st_size == 4096 for p in paths))
                manifest = json.loads((Path(temp) / "drive" /
                                       ".toybox-model-manifest.json").read_text())
                self.assertEqual(set(manifest), set(names))

    def test_low_disk_uses_drive_and_existing_weights_are_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            calls = []

            def download(**kwargs):
                calls.append(Path(kwargs["local_dir"]))
                return self.write_weight(kwargs)

            paths, _ = self.prefetch(root, ["a.safetensors"], 12.7, 10.7,
                                     download, free_disk=11 * models.GIB)
            self.assertEqual(calls, [root / "drive" / ".downloads" / "test--repo"])
            self.assertEqual(paths[0].read_bytes(), b"x" * 4096)
            calls.clear()
            self.prefetch(root, ["a.safetensors"], 12.7, 10.7, download)
            self.assertEqual(calls, [])

    def test_failed_archive_preserves_local_file(self):
        original_change = models.DownloadProgress.change

        def change(progress, name, stage=None, **kwargs):
            if stage == "archiving":
                raise OSError("simulated Drive error")
            return original_change(progress, name, stage, **kwargs)

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(models.DownloadProgress, "change", change):
            root = Path(temp)
            with self.assertRaisesRegex(OSError, "simulated Drive error"):
                self.prefetch(root, ["a.safetensors"], 8, 6,
                              lambda **kwargs: self.write_weight(kwargs))
            self.assertEqual(
                (root / "stage" / "test--repo" / "a.safetensors").read_bytes(),
                b"x" * 4096)
            self.assertFalse((root / "drive" / "a.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
