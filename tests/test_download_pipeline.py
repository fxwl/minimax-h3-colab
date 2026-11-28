import contextlib
import hashlib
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
                 accelerate=True, show_progress=False, cleanup=False, **extra):
        hf = types.ModuleType("huggingface_hub")
        hf.hf_hub_url = lambda repo, name: name
        hf.get_hf_file_metadata = lambda *args, **kwargs: types.SimpleNamespace(
            size=4096, commit_hash="test-revision", etag=hashlib.sha256(b"x"*4096).hexdigest())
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
                show_progress=show_progress, cleanup_duplicates=cleanup, **extra)
        return paths, output.getvalue()

    @staticmethod
    def write_weight(kwargs):
        target = Path(kwargs["local_dir"]) / kwargs["filename"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * 4096)
        return str(target)

    def test_default_xet_settings(self):
        import os
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
                "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
                "HF_XET_HIGH_PERFORMANCE": "0",
                "HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY": "1"}):
            def download(**kwargs):
                self.assertEqual(os.environ["HF_HUB_DISABLE_XET"], "0")
                for key in ("HF_XET_CHUNK_CACHE_SIZE_BYTES", "HF_XET_HIGH_PERFORMANCE",
                            "HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY"):
                    self.assertNotIn(key, os.environ)
                return self.write_weight(kwargs)
            self.prefetch(Path(temp), ["a.safetensors"], 12.7, 10, download)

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

    def test_only_one_active_file_download(self):
        import time
        for ram in (12.7, 64):
            with self.subTest(ram=ram), tempfile.TemporaryDirectory() as temp:
                lock = threading.Lock()
                active = 0
                peak = 0
                def download(**kwargs):
                    nonlocal active, peak
                    with lock:
                        active += 1
                        peak = max(peak, active)
                    try:
                        time.sleep(.05)
                        return self.write_weight(kwargs)
                    finally:
                        with lock:
                            active -= 1
                names = [f"{i}.safetensors" for i in range(6)]
                paths, _ = self.prefetch(Path(temp), names, ram, ram - 2, download)
                self.assertEqual(peak, 1)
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


    def test_recover_cloud_stage_and_delete_only_identical_copies(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "drive"
            old = cache / ".downloads" / "test--repo" / "a.safetensors"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"x"*4096)
            same = cache / "a (1).safetensors"
            same.write_bytes(b"x"*4096)
            different = cache / "a (2).safetensors"
            different.write_bytes(b"y"*4096)
            other = cache / "unrelated.safetensors"
            other.write_bytes(b"x"*4096)
            local = root / "stage" / "test--repo" / "a.safetensors"
            local.parent.mkdir(parents=True)
            local.write_bytes(b"x"*4096)
            def no_download(**kwargs):
                raise AssertionError("existing complete copy should be reused")
            paths, _ = self.prefetch(root, ["a.safetensors"], 12.7, 10,
                                     no_download, cleanup=True)
            self.assertEqual(paths[0].read_bytes(), b"x"*4096)
            self.assertFalse(old.exists())
            self.assertFalse(same.exists())
            self.assertFalse(local.exists())
            self.assertEqual(different.read_bytes(), b"y"*4096)
            self.assertTrue(other.is_file())

    def test_recover_complete_local_before_downloading(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = root / "stage" / "test--repo" / "a.safetensors"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"x"*4096)
            def no_download(**kwargs):
                raise AssertionError("must archive the existing local weight")
            paths, _ = self.prefetch(root, ["a.safetensors"], 12.7, 10,
                                     no_download, cleanup=True)
            self.assertEqual(paths[0].read_bytes(), b"x"*4096)
            self.assertFalse(old.exists())
            manifest = json.loads((root / "drive" / ".toybox-model-manifest.json").read_text())
            self.assertEqual(manifest["a.safetensors"]["sha256"], hashlib.sha256(b"x"*4096).hexdigest())

    def test_cleanup_verified_partial_only_and_link_local_comfy_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "drive"
            cache.mkdir()
            (cache / "a.safetensors").write_bytes(b"x"*4096)
            (cache / "a.safetensors.partial").write_bytes(b"x"*17)
            downloads = root / "stage" / "test--repo" / ".cache" / "huggingface" / "download"
            downloads.mkdir(parents=True)
            archived = downloads / "a.safetensors.hash.incomplete"
            archived.write_bytes(b"x"*17)
            unarchived = downloads / "b.safetensors.hash.incomplete"
            unarchived.write_bytes(b"x"*17)
            comfy = root / "models" / "diffusion_models" / "a.safetensors"
            comfy.parent.mkdir(parents=True)
            comfy.write_bytes(b"x"*4096)
            self.prefetch(root, ["a.safetensors"], 12.7, 10,
                          lambda **kwargs: self.fail("unexpected download"),
                          cleanup=True, local_models=root / "models")
            self.assertFalse(archived.exists())
            self.assertFalse((cache / "a.safetensors.partial").exists())
            self.assertTrue(unarchived.exists())
            self.assertTrue(comfy.is_symlink())
            self.assertEqual(comfy.read_bytes(), b"x"*4096)

    def test_manifest_failure_preserves_downloaded_local_file(self):
        original = models._save_manifest
        def save(cache, manifest):
            if "a.safetensors" in manifest:
                raise OSError("simulated manifest failure")
            return original(cache, manifest)
        with tempfile.TemporaryDirectory() as temp, patch.object(models, "_save_manifest", save):
            root = Path(temp)
            with self.assertRaisesRegex(OSError, "simulated manifest failure"):
                self.prefetch(root, ["a.safetensors"], 12.7, 10,
                              lambda **kwargs: self.write_weight(kwargs), cleanup=True)
            self.assertEqual((root / "stage" / "test--repo" / "a.safetensors").read_bytes(), b"x"*4096)
            self.assertEqual((root / "drive" / "a.safetensors").read_bytes(), b"x"*4096)

    def test_download_missing_false_recovers_existing_unmanifested_drive_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "drive"
            cache.mkdir()
            (cache / "a.safetensors").write_bytes(b"x" * 4096)
            def no_download(**kwargs):
                raise AssertionError("must not download when download_missing=False")
            paths, _ = self.prefetch(root, ["a.safetensors"], 12.7, 10,
                                     no_download, download_missing=False)
            self.assertEqual(paths[0].read_bytes(), b"x" * 4096)
            manifest = json.loads((cache / ".toybox-model-manifest.json").read_text())
            self.assertIn("a.safetensors", manifest)
            with self.assertRaisesRegex(RuntimeError, "云盘缺少已验证模型"):
                self.prefetch(root, ["missing.safetensors"], 12.7, 10,
                              no_download, download_missing=False)

    def test_ensure_prompt_guides_caches_and_reuses_from_drive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            guides_dir = root / "guides"
            drive_dir = root / "drive"
            hf = types.ModuleType("huggingface_hub")
            calls = []
            def fake_dl(repo_id, filename, local_dir, token=None):
                calls.append(filename)
                out = Path(local_dir) / filename
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("# guide " + filename, encoding="utf-8")
                return str(out)
            hf.hf_hub_download = fake_dl
            with patch.dict(sys.modules, {"huggingface_hub": hf}), \
                 contextlib.redirect_stdout(io.StringIO()):
                got = models.ensure_prompt_guides(guides_dir, cache_dir=drive_dir)
                self.assertEqual(len(got), 2)
                self.assertEqual(len(calls), 2)
                # Second install into fresh guides_dir reuses cached copies from drive_dir
                fresh = root / "guides2"
                got2 = models.ensure_prompt_guides(fresh, cache_dir=drive_dir)
                self.assertEqual(len(got2), 2)
                self.assertEqual(len(calls), 2)
                self.assertTrue(all(p.read_text(encoding="utf-8").startswith("# guide") for p in got2))


if __name__ == "__main__":
    unittest.main()
