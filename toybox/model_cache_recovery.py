"""Recover and deduplicate known Toybox model paths, without touching other Drive files."""
import hashlib
import os
import re
from pathlib import Path


def sha256_etag(value):
    value = str(value or "").strip('"').lower()
    return value if re.fullmatch(r"[0-9a-f]{64}", value) else None


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def owned_file(path, root):
    """Never follow symlinks or leave the explicitly scoped model directory."""
    try:
        return (not path.is_symlink() and path.is_file()
                and path.resolve().is_relative_to(root.resolve()))
    except OSError:
        return False


def model_candidates(cache, local_stage, local_models, legacy_local, repo, name, folder):
    """Exact old download paths plus numbered copies in the model cache only."""
    base = Path(name).name
    repo_dir = repo.replace("/", "--")
    candidates = [(cache / ".downloads" / repo_dir / name, cache, "drive_stage"),
                  (cache / folder / base, cache, "drive_legacy"),
                  (cache / (base + ".partial"), cache, "drive_partial")]
    stem, suffix = Path(base).stem, Path(base).suffix
    pattern = re.compile(r"(?:" + re.escape(stem) + r" \(\d+\)" + re.escape(suffix)
                         + r"|" + re.escape(base) + r" \(\d+\)|Copy of " + re.escape(base)
                         + r")$")
    if cache.is_dir():
        for path in cache.iterdir():
            if pattern.fullmatch(path.name):
                candidates.append((path, cache, "drive_duplicate"))
    if local_stage is not None:
        candidates.append((local_stage / repo_dir / name, local_stage, "local_stage"))
    if legacy_local is not None:
        candidates.append((legacy_local / name, legacy_local, "local_legacy"))
    if local_models is not None:
        candidates.append((local_models / folder / base, local_models, "local_model"))
    canonical = cache / base
    seen = set()
    for path, root, kind in candidates:
        if path == canonical or path in seen:
            continue
        seen.add(path)
        if owned_file(path, root):
            yield path, root, kind


def partial_candidates(cache, local_stage, legacy_local, repo, name):
    """Hugging Face local_dir incomplete files for this exact model only."""
    repo_dir = repo.replace("/", "--")
    stages = [(cache / ".downloads" / repo_dir, cache)]
    if local_stage is not None:
        stages.append((local_stage / repo_dir, local_stage))
    if legacy_local is not None:
        stages.append((legacy_local, legacy_local))
    base = Path(name).name
    for stage, root in stages:
        directory = stage / ".cache" / "huggingface" / "download" / Path(name).parent
        for p in directory.glob(base + ".*.incomplete"):
            if owned_file(p, root):
                yield p
        p = directory / (base + ".incomplete")
        if owned_file(p, root):
            yield p


def promote_cloud_copy(canonical, size, expected, candidates):
    """Restore an orphaned full cloud copy only after checking its remote digest."""
    if canonical.exists() or canonical.is_symlink() or not expected:
        return False
    for path, root, kind in candidates:
        if not kind.startswith("drive_") or path.stat().st_size != size:
            continue
        print(f"验证云盘遗留文件：{path.name}", flush=True)
        if sha256_file(path) != expected:
            print(f"保留未通过校验的文件：{path.name}", flush=True)
            continue
        # Both paths are on the mounted Drive. No second full copy is created.
        if canonical.exists() or canonical.is_symlink():
            return False
        path.replace(canonical)
        print(f"已恢复归档：{canonical.name}", flush=True)
        return True
    return False


def remove_duplicate(path, canonical, kind):
    size = path.stat().st_size
    path.unlink()
    if kind == "local_model":
        # Preserve the known ComfyUI model path without storing a second weight.
        path.symlink_to(canonical.resolve())
    print(f"已清理重复副本：{path}（{size / 2**30:.2f} GiB）", flush=True)
    return size


def deduplicate(canonical, size, expected, candidates, incomplete, trusted=False):
    """Compare full bytes before deleting complete duplicates.

    Incomplete transfers are disposable only when the canonical model is
    verified against a remote digest or was just successfully archived.
    Never remove a same-sized but different complete model.
    """
    if not canonical.is_file() or canonical.is_symlink() or canonical.stat().st_size != size:
        return 0
    candidates = list(candidates)
    incomplete = list(dict.fromkeys(incomplete))
    full = [(p, r, k) for p, r, k in candidates if p.stat().st_size == size]
    partial = [(p, r, k) for p, r, k in candidates if k == "drive_partial" and p.stat().st_size < size]
    if not full and not partial and not incomplete:
        return 0
    actual = None
    if full or (expected and (partial or incomplete)):
        print(f"核对重复文件的 SHA-256：{canonical.name}", flush=True)
        actual = sha256_file(canonical)
        if expected and actual != expected:
            raise RuntimeError(f"云盘正式模型校验失败，保留全部副本：{canonical}")
    verified = trusted or bool(expected and actual == expected)
    freed = 0
    for path, root, kind in full:
        if not owned_file(path, root):
            continue
        if sha256_file(path) == actual:
            freed += remove_duplicate(path, canonical, kind)
        else:
            print(f"内容不同，保留副本：{path}", flush=True)
    if verified:
        for path, root, _ in partial:
            if owned_file(path, root):
                freed += remove_duplicate(path, canonical, "partial")
        for path in incomplete:
            if path.is_file() and not path.is_symlink():
                freed += remove_duplicate(path, canonical, "partial")
    return freed
