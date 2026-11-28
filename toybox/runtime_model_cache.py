"""Bounded, task-driven SSD cache. The Drive model repository is read-only here.

Only known model paths are managed. A workflow pins its requested weights until
the scheduler has drained both workers. Unlinking an old mmap may not reclaim
space immediately; admission always uses actual filesystem free bytes.
"""
import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path, PurePosixPath
from threading import Lock, Event

GIB = 2 ** 30
CACHE_NAME = ".h3toybox-runtime-cache"


def _relative(value):
    p = PurePosixPath(value)
    if p.is_absolute() or not p.parts or any(x in ("..", ".") for x in p.parts):
        raise ValueError("不安全的模型相对路径")
    return Path(*p.parts)


def _within(path, root):
    return path.resolve().is_relative_to(root.resolve())


def _regular(path, root):
    return not path.is_symlink() and path.is_file() and _within(path, root)


def _valid(path, size):
    try:
        return path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_link(target, source):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name("." + target.name + ".h3link-" + uuid.uuid4().hex)
    try:
        tmp.symlink_to(source)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _digest(value):
    value = str(value or "").lower()
    return value if len(value) == 64 and all(c in "0123456789abcdef" for c in value) else None


class PreparationCancelled(RuntimeError):
    """Raised when the single pending job being prepared is cancelled."""


class RuntimeModelCache:
    """Single coordinator: call prepare only between waves, never during inference."""

    supports_job_cancel = True

    def __init__(self, comfy_dir, drive_dir, enabled=True, disk_usage=shutil.disk_usage,
                 min_reserve=20*GIB, reserve_ratio=.15, cache_ratio=.60, before_evict=None):
        self.comfy = Path(comfy_dir).resolve()
        self.models = self.comfy / "models"
        self.drive = Path(drive_dir).resolve()
        self.root = self.comfy / CACHE_NAME
        self.weights = self.root / "weights"
        self.index = self.root / "index.json"
        if (self.models.is_symlink() or _within(self.models, self.drive)
                or _within(self.root, self.drive) or self.root.is_symlink() or self.weights.is_symlink()):
            raise RuntimeError("本地缓存目录不能位于云盘或使用符号链接")
        self.weights.mkdir(parents=True, exist_ok=True)
        self.enabled = bool(enabled)
        self.disk_usage = disk_usage
        self.min_reserve = min_reserve
        self.reserve_ratio = reserve_ratio
        self.cache_ratio = cache_ratio
        self.before_evict = before_evict
        self.entries = {}
        self._lock = Lock()
        self.stopping = Event()
        self._status = {"enabled": self.enabled, "phase": "idle", "name": "", "copied": 0,
                        "size": 0, "evicted": 0, "fallback": 0}
        self._load()

    def cancel(self):
        self.stopping.set()

    def _load(self):
        try:
            data = json.loads(self.index.read_text(encoding="utf-8"))
            if data.get("drive") != str(self.drive):
                # Do not reuse cache from a differently configured model store.
                return
            for key, entry in data.get("entries", {}).items():
                rel = _relative(key)
                source = Path(entry["source"])
                if (_within(source, self.drive) and source.parent.resolve() == self.drive
                        and source.name == rel.name and isinstance(entry["size"], int)
                        and entry["size"] > 0):
                    self.entries[key] = entry
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def _save(self):
        partial = self.index.with_suffix(".json.partial")
        with partial.open("w", encoding="utf-8") as f:
            json.dump({"drive": str(self.drive), "entries": self.entries}, f, ensure_ascii=False)
        os.replace(partial, self.index)

    def _paths(self, key):
        rel = _relative(key)
        target, local = self.models / rel, self.weights / rel
        if not _within(target.parent, self.models) or not _within(local.parent, self.weights):
            raise RuntimeError("模型目录链接越界，未修改任何文件")
        return target, local

    def _source(self, key):
        entry = self.entries[key]
        source = Path(entry["source"])
        if not _regular(source, self.drive) or not _valid(source, entry["size"]):
            raise RuntimeError(f"云盘模型不可用：{source.name}。保留本地文件，请检查云盘挂载。")
        return source

    def _local_ok(self, key):
        entry = self.entries[key]
        _, local = self._paths(key)
        if not _regular(local, self.weights) or not _valid(local, entry["size"]):
            return False
        stat = local.stat()
        return entry.get("verified") == [stat.st_size, stat.st_mtime_ns, entry.get("sha256")]

    def _mark_verified(self, key):
        _, local = self._paths(key)
        stat = local.stat()
        self.entries[key]["verified"] = [stat.st_size, stat.st_mtime_ns, self.entries[key].get("sha256")]

    def _matches(self, path, key):
        expected = self.entries[key].get("sha256")
        source = self._source(key)
        return _valid(path, self.entries[key]["size"]) and _sha256(path) == (expected or _sha256(source))

    def _link(self, key, to_local=False, allow_regular=False):
        target, local = self._paths(key)
        source = self._source(key)
        destination = local if to_local else source
        if to_local and not self._local_ok(key):
            raise RuntimeError("本地缓存未通过校验")
        if target.is_symlink():
            # Only replace links managed by this model repository.
            if target.resolve() not in (source.resolve(), local.resolve()):
                raise RuntimeError(f"发现自定义模型链接，未覆盖：{target}")
            if target.resolve() == destination.resolve():
                return
        elif target.exists() and not allow_regular:
            raise RuntimeError(f"发现未托管的本地模型，未覆盖：{target}")
        _atomic_link(target, destination)

    def _used(self):
        # Count actual bytes, including retained inactive weights and partials.
        size = 0
        for path in self.weights.rglob("*"):
            if _regular(path, self.weights):
                size += path.stat().st_size
        return size

    def _limits(self):
        disk = self.disk_usage(self.root)
        reserve = max(self.min_reserve, int(disk.total*self.reserve_ratio))
        budget = max(0, min(int(disk.total*self.cache_ratio), disk.total-reserve))
        return disk, reserve, budget

    def _report(self, **values):
        with self._lock:
            self._status.update(values)

    def status(self):
        with self._lock:
            result = dict(self._status)
        try:
            disk, reserve, budget = self._limits()
            result.update(free=disk.free, reserve=reserve, budget=budget)
        except OSError:
            pass
        return result

    def _refresh(self, **values):
        disk, reserve, budget = self._limits()
        self._report(used=self._used(), budget=budget, free=disk.free, reserve=reserve, **values)

    def _evict(self, key):
        # Confirm the permanent source still exists before deleting a cache.
        self._source(key)
        target, local = self._paths(key)
        if target.is_symlink() and target.resolve() == local.resolve():
            self._link(key)
        if _regular(local, self.weights):
            size = local.stat().st_size
            local.unlink()
            self.entries[key].pop("verified", None)
            self._save()
            self._report(evicted=self.status()["evicted"] + size)
            print(f"本地缓存已回收：{local.name} ({size/GIB:.2f} GiB)", flush=True)
            return True
        return False

    def configure(self, files, sources, manifest):
        """Step 2: attach all eligible weights without copying new weight files.

        Adopt only byte-identical legacy local copies. An interrupted configure
        can be rerun; it never writes or deletes a Drive weight.
        """
        files, sources = list(files), list(sources)
        if len(files) != len(sources):
            raise ValueError("模型列表与云盘文件列表不匹配")
        active = set()
        for (_, name, folder), source in zip(files, sources):
            key = (PurePosixPath(folder) / Path(name).name).as_posix()
            source = Path(source).resolve()
            if source.parent != self.drive or source.name != Path(name).name or not source.is_file():
                raise RuntimeError(f"模型不在指定云盘仓库：{source}")
            size = source.stat().st_size
            digest = _digest(manifest.get(source.name, {}).get("sha256"))
            old = self.entries.get(key, {})
            entry = {"source": str(source), "size": size, "sha256": digest,
                     "last_used": old.get("last_used", 0)}
            if all(old.get(k) == entry[k] for k in ("source", "size", "sha256")):
                entry["verified"] = old.get("verified")
            self.entries[key] = entry
            active.add(key)
        self._save()
        for key in list(self.entries):
            target, local = self._paths(key)
            try:
                source = self._source(key)
            except RuntimeError:
                if key in active:
                    raise
                print(f"旧云盘模型不可用，保留本地文件：{key}", flush=True)
                continue
            if key not in active:
                self._evict(key)
                continue
            # Leftover partials are disposable only if the cloud copy exists.
            partial = local.with_suffix(local.suffix + ".h3partial")
            if _regular(partial, self.weights):
                partial.unlink()
            if target.exists() and not target.is_symlink():
                if not _regular(target, self.models) or not self._matches(target, key):
                    raise RuntimeError(f"本地模型与云盘内容不一致，未覆盖：{target}")
                if self.enabled and not local.exists() and not local.is_symlink():
                    local.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(target, local)
                    self._mark_verified(key)
                    self._save()
                else:
                    # Only a verified duplicate is replaced, atomically.
                    self._link(key, allow_regular=True)
            if _regular(local, self.weights) and not self._local_ok(key):
                if self._matches(local, key):
                    self._mark_verified(key)
                    self._save()
                else:
                    # The local directory contains disposable cache, not originals.
                    self._evict(key)
            if self.enabled and self._local_ok(key):
                self._link(key, to_local=True)
            else:
                self._link(key)
                if _regular(local, self.weights):
                    self._evict(key)
        self._trim(set(), 0)
        self._refresh(phase="idle")
        self._save()

    def required(self, workflow):
        by_name = {}
        for key in self.entries:
            by_name.setdefault(Path(key).name, []).append(key)
        required = set()

        def inspect(value):
            if isinstance(value, str):
                matches = by_name.get(value.replace("\\", "/").rsplit("/", 1)[-1], [])
                if len(matches) == 1:
                    required.add(matches[0])
            elif isinstance(value, dict):
                for v in value.values():
                    inspect(v)
            elif isinstance(value, (list, tuple)):
                for v in value:
                    inspect(v)
        for node in workflow.values():
            if isinstance(node, dict):
                inspect(node.get("inputs", {}))
        return required

    def _fits(self, size):
        disk, reserve, budget = self._limits()
        return self._used() + size <= budget and disk.free >= reserve + size

    def _trim(self, pinned, size, on_before_evict=None):
        # Least recently used first, excluding weights needed by this job.
        for key in sorted(self.entries, key=lambda k: self.entries[k].get("last_used", 0)):
            if self._fits(size):
                break
            if key not in pinned and self._local_ok(key):
                if on_before_evict is not None:
                    on_before_evict()
                    on_before_evict = None
                    if self._fits(size):
                        break
                try:
                    self._evict(key)
                except RuntimeError:
                    # A missing cloud file is never grounds to delete its local copy.
                    continue
        return self._fits(size)

    def _copy(self, key, cancel_event=None):
        source = self._source(key)
        _, local = self._paths(key)
        size = self.entries[key]["size"]
        local.parent.mkdir(parents=True, exist_ok=True)
        partial = local.with_suffix(local.suffix + ".h3partial")
        if partial.is_symlink() or (partial.exists() and not _regular(partial, self.weights)):
            raise RuntimeError(f"异常缓存暂存路径：{partial}")
        if partial.exists():
            partial.unlink()
        if not self._fits(size):
            return False
        self._report(phase="copying", name=local.name, copied=0, size=size)
        h = hashlib.sha256()
        copied = 0
        last_report = time.monotonic()
        try:
            with source.open("rb") as inp, partial.open("xb") as out:
                for chunk in iter(lambda: inp.read(8*1024*1024), b""):
                    if self.stopping.is_set():
                        raise RuntimeError("模型缓存准备已停止")
                    if cancel_event is not None and cancel_event.is_set():
                        raise PreparationCancelled("当前任务已取消，中止模型缓存复制")
                    disk, reserve, budget = self._limits()
                    if disk.free - len(chunk) < reserve or self._used() + len(chunk) > budget:
                        raise OSError("磁盘安全余量不足")
                    out.write(chunk)
                    h.update(chunk)
                    copied += len(chunk)
                    self._report(copied=copied)
                    if time.monotonic()-last_report >= 1:
                        self._refresh(copied=copied)
                        last_report = time.monotonic()
                out.flush()
                os.fsync(out.fileno())
            if copied != size or not _valid(partial, size):
                raise OSError("本地缓存复制不完整")
            expected = self.entries[key].get("sha256")
            if expected and h.hexdigest() != expected:
                raise RuntimeError(f"云盘模型内容校验失败：{source.name}；不使用错误权重")
            os.replace(partial, local)
            self._mark_verified(key)
            self._save()
            self._link(key, to_local=True)
            return True
        except OSError as exc:
            print(f"本地缓存不足或复制失败，直接读取云盘：{source.name}：{exc}", flush=True)
            return False
        finally:
            partial.unlink(missing_ok=True)

    def prepare(self, workflow, cancel_event=None):
        """Called once before dispatch, while both engines are idle."""
        required = self.required(workflow)
        self._report(phase="preparing", name="", copied=0, size=0, fallback=0)
        unloaded = False

        def release_mmaps():
            nonlocal unloaded
            if not unloaded and self.before_evict is not None:
                unloaded = True
                try:
                    self.before_evict()
                except Exception:
                    pass

        try:
            # Keep currently needed cached weights unless actual free space
            # is already below the reserve; then prefer Drive even for them.
            self._trim(required, 0, on_before_evict=release_mmaps)
            if not self._fits(0):
                self._trim(set(), 0, on_before_evict=release_mmaps)
            for key in sorted(required, key=lambda k: (not self._local_ok(k), -self.entries[k]["size"], k)):
                if self.stopping.is_set():
                    raise RuntimeError("模型缓存准备已停止")
                if cancel_event is not None and cancel_event.is_set():
                    raise PreparationCancelled("当前任务已取消，中止模型缓存准备")
                self._source(key)
                if self.enabled and self._local_ok(key):
                    self._link(key, to_local=True)
                else:
                    self._link(key)
                    cached = (self.enabled and self._trim(required, self.entries[key]["size"],
                                                          on_before_evict=release_mmaps)
                              and self._copy(key, cancel_event=cancel_event))
                    if not cached:
                        self._report(fallback=self.status()["fallback"] + 1)
                self.entries[key]["last_used"] = time.time()
            self._save()
            self._refresh(phase="ready", name="", copied=0, size=0)
        except PreparationCancelled:
            self._refresh(phase="idle", name="", copied=0, size=0)
            raise
        except Exception:
            self._refresh(phase="error")
            raise
