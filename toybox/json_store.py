"""Crash-safe, Google-Drive-FUSE-resilient JSON persistence."""
import copy
import json
import os
import threading
import time
import uuid
from pathlib import Path

_IO_LOCK = threading.RLock()


def save_json(path, data):
    """Write JSON via a unique temp file + fsync + atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=1)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with _IO_LOCK:
        try:
            with tmp.open("w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _salvage_json(text, default):
    stripped = text.lstrip()
    if not stripped:
        return copy.deepcopy(default)
    try:
        value, _ = json.JSONDecoder().raw_decode(stripped)
        if default is None or isinstance(value, type(default)):
            return value
    except ValueError:
        pass
    return copy.deepcopy(default)


def load_json(path, default):
    """Read JSON; recover automatically if Drive FUSE left trailing garbage or truncation."""
    path = Path(path)
    with _IO_LOCK:
        if not path.exists():
            return copy.deepcopy(default)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return copy.deepcopy(default)
        try:
            value = json.loads(text)
            if default is not None and not isinstance(value, type(default)):
                raise ValueError(f"unexpected JSON root type: {type(value).__name__}")
            return value
        except ValueError as exc:
            recovered = _salvage_json(text, default)
            backup = path.with_name(f"{path.name}.corrupt.{int(time.time())}.{uuid.uuid4().hex[:6]}")
            try:
                os.replace(path, backup)
            except OSError:
                pass
            try:
                save_json(path, recovered)
            except OSError:
                pass
            print(f"[json_store] 已自动修复损坏的 {path.name}（原因：{exc}，原文件已备份为 {backup.name}）", flush=True)
            return recovered
