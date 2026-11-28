"""Regression tests for Drive-FUSE-resilient JSON persistence."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "toybox"))
from json_store import load_json, save_json


class JsonStoreTests(unittest.TestCase):
    def test_recovers_trailing_extra_data_and_backs_up_corrupt_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "jobs.json"
            # Reproduces exact Drive FUSE corruption: Extra data: line 1 column 4 (char 3)
            path.write_text('[]\n[{"id": "orphan"}]', encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                loaded = load_json(path, [])
            self.assertEqual(loaded, [])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), [])
            backups = list(Path(temp).glob("jobs.json.corrupt.*"))
            self.assertEqual(len(backups), 1)
            self.assertIn("orphan", backups[0].read_text(encoding="utf-8"))

    def test_recovers_first_valid_list_before_trailing_garbage(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "jobs.json"
            path.write_text('[{"id": "ok"}]\ntrailing-garbage', encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                loaded = load_json(path, [])
            self.assertEqual(loaded, [{"id": "ok"}])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), [{"id": "ok"}])

    def test_falls_back_to_default_on_completely_truncated_json(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "jobs.json"
            path.write_text('[{"id": "broken', encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                loaded = load_json(path, [])
            self.assertEqual(loaded, [])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), [])

    def test_atomic_save_leaves_no_temp_files(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "jobs.json"
            save_json(path, [{"id": "j1"}])
            self.assertEqual(load_json(path, []), [{"id": "j1"}])
            self.assertFalse(list(Path(temp).glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
