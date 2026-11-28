"""Colab model preparation: one persistent cache, bounded local disk staging."""
import os
import hashlib
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import threading
from download_progress import DownloadProgress
from model_cache_recovery import (sha256_etag, sha256_file, model_candidates,
                                  partial_candidates, promote_cloud_copy, deduplicate,
                                  remove_duplicate)
from pathlib import Path

from quality_profile import production_files, PRODUCTION_MODES, OFFICIAL_REPO

GIB = 2 ** 30
ASSETS = "dseditor/minimax-h3-studio-assets"
IMAGE_FILES = [
    ("OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM",
     "Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors", "diffusion_models"),
    ("PrunaAI/P-H3-Image-Comfy", "loras/p-h3-image_lora_bf16.safetensors", "loras"),
    ("PrunaAI/P-H3-Image-Comfy", "text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors", "text_encoders"),
    ("PrunaAI/P-H3-Image-Comfy", "vae/p-h3-image_vae_int8_convrot.safetensors", "vae"),
]
REWRITER = (ASSETS, "text_encoders/minimax_h3_rewriter_ref2va_qwen3.5_9b_w4a8.safetensors", "text_encoders")
PROMPT_GUIDES = (
    ("MiniMaxAI/MiniMax-H3", "docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md",
     "VIDEO_PROMPT_WRITING_GUIDE_ref_en.md",
     "https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3/d21241f0a4b3acbb34c97dae47fa417b7065e438/.claude/skills/h3-prompt-writing/references/ref-en.txt"),
    ("MiniMaxAI/MiniMax-H3", "docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md",
     "VIDEO_PROMPT_WRITING_GUIDE_base_en.md",
     "https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3/d21241f0a4b3acbb34c97dae47fa417b7065e438/.claude/skills/h3-prompt-writing/references/base-en.txt"),
)

# Same low-VRAM PRISM + SelfLift workflow as upstream Toybox.
CLASSIC_FILES = [IMAGE_FILES[0],
    (OFFICIAL_REPO, "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "text_encoders"),
    (OFFICIAL_REPO, "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"),
    (OFFICIAL_REPO, "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"),
    (OFFICIAL_REPO, "loras/pika_h3_flex_ref2va_v1_bf16.safetensors", "loras"),
] + [(ASSETS, name, str(Path(name).parent)) for name in (
    "loras/minimax_h3_turbo_v4_step600_ema_DasiwaREF2VAHybridV1_0_curveproj1025_compat_v001.safetensors",
    "loras/MysticXXX_MMH3-V2.safetensors",
    "loras/H3_Combat_V2.safetensors",
    "loras/Motion_Repair.safetensors",
    "loras/H3_SPEED_slider.safetensors",
    "semantic_bridge/t8_compat/BUNNY_H3_ActionLogic_Bridge_V1_T8_Compat.safetensors",
    "latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16_V2.safetensors",
)]


def file_list(blackwell, include_image=True, include_rewriter=True, modes=None):
    modes = tuple(PRODUCTION_MODES if modes is None else modes)
    files = production_files(blackwell, [m for m in modes if m != "classic"])
    if "classic" in modes:
        files += CLASSIC_FILES
    if include_image:
        files += IMAGE_FILES
    if include_rewriter:
        files.append(REWRITER)
    return list(dict.fromkeys(files))


def valid(path, size):
    return path is not None and path.is_file() and path.stat().st_size == size


def atomic_copy(source, target):
    """Write a partial file first; never expose an incomplete checkpoint."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    try:
        shutil.copyfile(source, partial)
        if partial.stat().st_size != source.stat().st_size:
            raise OSError("模型复制不完整")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def link_cached(cache_file, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        target.unlink()
    if target.exists():
        raise RuntimeError(f"目标已存在，不覆盖：{target}")
    target.symlink_to(cache_file.resolve())


def prepare_models(comfy_dir, cache_dir, blackwell, include_image=True, include_rewriter=True, modes=None, drive_only=False):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url, hf_hub_download

    comfy_dir = Path(comfy_dir)
    cache = Path(cache_dir) if cache_dir is not None else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    files = file_list(blackwell, include_image, include_rewriter, modes)
    if drive_only and not cache:
        raise ValueError("仅云盘存储需要先启用云盘缓存。")
    plan = []
    for repo, name, folder in files:
        target = comfy_dir / "models" / folder / Path(name).name
        cached = cache / Path(name).name if cache else None
        print(f"检查模型：{Path(name).name}", flush=True)
        meta = get_hf_file_metadata(hf_hub_url(repo, name), token=token)
        size = meta.size
        if not size:
            raise RuntimeError(f"无法确认模型文件大小：{repo}/{name}")
        if target.exists() and not valid(target, size):
            raise RuntimeError(f"本地模型大小不符，请检查后手动移除损坏文件：{target}")
        if cached is not None and cached.exists() and not valid(cached, size):
            raise RuntimeError(f"云盘模型大小不符，请检查后手动移除损坏文件：{cached}")
        plan.append((repo, name, target, cached, size, meta.commit_hash))

    reserve = 12 * GIB
    local_free = shutil.disk_usage(comfy_dir).free
    download_bytes = sum(size for _, _, t, c, size, _ in plan if not valid(t, size) and not valid(c, size))
    disk_missing = sum(size for _, _, t, _, size, _ in plan if not valid(t, size))
    drive_missing = sum(size for _, _, _, c, size, _ in plan if c is not None and not valid(c, size))
    print(f"模型共 {sum(p[4] for p in plan)/GIB:.1f} GiB；网络下载 {download_bytes/GIB:.1f} GiB；云盘新增 {drive_missing/GIB:.1f} GiB")
    if cache:
        print(f"云盘目录：{cache}；请确认 Google Drive 账户剩余空间充足。")
        reported = shutil.disk_usage(cache).free
        if reported < drive_missing:
            raise RuntimeError(f"云盘报告剩余 {reported/GIB:.1f} GiB，但本次需新增 {drive_missing/GIB:.1f} GiB，请检查云盘空间。")
    elif local_free < disk_missing + reserve:
        raise RuntimeError("本地磁盘不足，请开启云盘缓存或换用磁盘更大的运行环境。")

    # Download each checkpoint once. Keep room for the largest remaining download.
    # Cached files can be referenced from Drive without duplicating the whole model set.
    t0 = time.time()
    for i, (repo, name, target, cached, size, revision) in enumerate(plan):
        target.parent.mkdir(parents=True, exist_ok=True)
        if valid(target, size):
            # Never delete pre-existing user files or cached weights automatically.
            if cached is not None and not valid(cached, size):
                atomic_copy(target, cached)
            print(f"已就绪：{target.name} ({size/GIB:.1f} GiB)")
            continue
        if target.is_symlink():
            target.unlink()
        remaining = max((p[4] for p in plan[i+1:]
                         if not valid(p[2], p[4]) and not valid(p[3], p[4])), default=0)
        if valid(cached, size):
            if not drive_only and shutil.disk_usage(comfy_dir).free >= size + remaining + reserve:
                print(f"从云盘复制到本地：{target.name}", flush=True)
                atomic_copy(cached, target)
            else:
                print(f"本地空间有限，直接使用云盘模型：{target.name}", flush=True)
                link_cached(cached, target)
            continue
        if cache and (drive_only or shutil.disk_usage(comfy_dir).free < size + reserve):
            # Stage directly on Drive, not on /content. The Hub uses local_dir for
            # partial downloads so a stopped notebook can resume this file.
            staging = cache / ".downloads" / repo.replace("/", "--")
            staging.mkdir(parents=True, exist_ok=True)
            print(f"直接下载到云盘（不占本地大文件空间）：{target.name} ({size/GIB:.1f} GiB)", flush=True)
            got = Path(hf_hub_download(repo_id=repo, filename=name, revision=revision,
                                       local_dir=str(staging), token=token))
            if not valid(got, size):
                raise RuntimeError(f"下载不完整：{name}")
            if cached.exists():
                if not valid(cached, size):
                    raise RuntimeError(f"云盘已有文件大小不符：{cached}")
            else:
                got.replace(cached)
            link_cached(cached, target)
            continue
        if shutil.disk_usage(comfy_dir).free < size + reserve:
            raise RuntimeError(f"本地临时空间不足以下载单个模型：{target.name}；请开启云盘缓存。")
        print(f"下载：{target.name} ({size/GIB:.1f} GiB)", flush=True)
        # A separate temporary directory per file avoids leftover multi-model local cache.
        with tempfile.TemporaryDirectory(prefix="h3_download_", dir="/content") as tmp:
            got = Path(hf_hub_download(repo_id=repo, filename=name, revision=revision,
                                       local_dir=tmp, token=token))
            if not valid(got, size):
                raise RuntimeError(f"下载不完整：{name}")
            if cached is not None:
                atomic_copy(got, cached)
                print(f"已保存到云盘：{cached.name}", flush=True)
                # The download already occupies its disk space; move it rather than copy.
                if not drive_only and shutil.disk_usage(comfy_dir).free >= remaining + reserve:
                    shutil.move(str(got), str(target))
                else:
                    link_cached(cached, target)
            else:
                shutil.move(str(got), str(target))
    if not all(valid(p[2], p[4]) for p in plan):
        raise RuntimeError("模型准备不完整，不能启动。")
    print(f"模型准备完成：{(time.time()-t0)/60:.1f} 分钟")
    return [p[2] for p in plan]


# Pre-download is deliberately independent of torch, CUDA and ComfyUI.
# Include both architecture variants plus the original low-VRAM recipe.
def all_cache_files(include_image=True, include_rewriter=True):
    return list(dict.fromkeys(
        file_list(True, include_image, include_rewriter, (*PRODUCTION_MODES, "classic"))
        + file_list(False, include_image, include_rewriter, PRODUCTION_MODES)
    ))


def _manifest(cache):
    import json
    path = cache / ".toybox-model-manifest.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def _save_manifest(cache, manifest):
    import json
    path = cache / ".toybox-model-manifest.json"
    partial = path.with_suffix(".json.partial")
    with partial.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, indent=2, ensure_ascii=False))
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(path)


def _record_matches(record, repo, name, cached):
    return (isinstance(record, dict) and record.get("repo") == repo
            and record.get("name") == name
            and isinstance(record.get("size"), int) and record["size"] > 0
            and valid(cached, record["size"]))


def download_memory():
    """Return physical/cgroup memory budget and currently available bytes."""
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable"):
                values[key] = int(value.split()[0]) * 1024
        total, available = values["MemTotal"], values["MemAvailable"]
    except (OSError, ValueError, KeyError):
        return 0, 0
    # In a container, the host memory figures may exceed the kernel's limit.
    try:
        root = Path("/sys/fs/cgroup")
        limit = int((root / "memory.max").read_text().strip())
        current = int((root / "memory.current").read_text().strip())
        stats = dict(line.split() for line in (root / "memory.stat").read_text().splitlines())
        if 0 < limit < (1 << 60):
            total = min(total, limit)
            reclaimable = int(stats.get("inactive_file", 0))
            available = min(available, max(0, limit-current+reclaimable))
    except (OSError, ValueError):
        pass
    return total, available


# One active hf_hub_download, as in the upstream Toybox notebook.
# Xet parallelizes the blocks of this file internally.
MAX_DOWNLOAD_WORKERS = 1


def prefetch_cache(cache_dir, files=None, include_image=True, include_rewriter=True,
                   local_models=None, download_missing=True, accelerate=False,
                   staging_root=None, show_progress=False,
                   cleanup_duplicates=False, legacy_local_dir=None):
    """Write checkpoints directly to the mounted Drive, with resumable staging.

    No GPU check or ComfyUI dependency. Separate download and archive pools
    overlap one native Xet download with one serialized Drive writer.
    Existing complete Drive files are never deleted. The manifest records byte
    lengths and remote identity; it does not claim full SHA256 verification.
    """
    # The BF16 encoder exceeds the Hub's ordinary HTTP download size limit.
    # Keep Xet enabled and use its default transfer/reconstruction settings,
    # just like upstream. Preserve the cache and staging paths from older releases.
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    staging = cache / ".downloads"
    local_cache_stage = Path(staging_root or "/content/h3_model_staging")
    local_stage = local_cache_stage if accelerate else None
    local_models = Path(local_models) if local_models else None
    legacy_local = Path(legacy_local_dir) if legacy_local_dir else None
    if local_stage is not None:
        local_stage.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_DISABLE_XET"] = "0"
    # Remove the tuning values injected by earlier versions before importing HF.
    # Keep cache location, authentication and timeout settings unchanged.
    for key in ("HF_XET_CHUNK_CACHE_SIZE_BYTES", "HF_XET_HIGH_PERFORMANCE",
                "HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY"):
        os.environ.pop(key, None)
    os.environ["HF_XET_CACHE"] = str((local_stage or staging) / ".xet-cache")
    total_ram, available_ram = download_memory()
    workers = MAX_DOWNLOAD_WORKERS
    if show_progress:
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
    print(f"原生 Xet：单文件下载（内部数据块并行），独立云盘归档 1 路；"
          f"可用内存 {available_ram/GIB:.1f}/{total_ram/GIB:.1f} GiB；"
          f"本地剩余 {shutil.disk_usage(local_stage or cache).free/GIB:.1f} GiB", flush=True)
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    from huggingface_hub import get_hf_file_metadata, hf_hub_url, hf_hub_download
    manifest = _manifest(cache)
    files = all_cache_files(include_image, include_rewriter) if files is None else list(dict.fromkeys(files))
    token = os.environ.get("HF_TOKEN") or None
    plan = []
    seen = {}
    checksums = {}
    recovered = 0
    cleaned_bytes = 0
    for repo, name, folder in files:
        basename = Path(name).name
        if basename in seen and seen[basename] != (repo, name):
            raise RuntimeError(f"模型文件名冲突，未覆盖已有权重：{basename}")
        seen[basename] = (repo, name)
        cached = cache / basename
        old = manifest.get(basename)
        if _record_matches(old, repo, name, cached):
            checksums[basename] = sha256_etag(old.get("sha256"))
            plan.append((repo, name, folder, cached, old["size"], old.get("revision")))
            continue
        candidates = list(model_candidates(cache, local_cache_stage, local_models, legacy_local,
                                           repo, name, folder))
        has_cloud_copy = cached.exists() or any(kind.startswith("drive_") for _, _, kind in candidates)
        if not download_missing and not has_cloud_copy:
            raise RuntimeError(f"云盘缺少已验证模型 {basename}，请先运行模型预下载。")
        print(f"检查模型：{basename}", flush=True)
        try:
            meta = get_hf_file_metadata(hf_hub_url(repo, name), token=token)
        except Exception as exc:
            raise RuntimeError(f"模型元数据检查失败：{repo}/{name}；{type(exc).__name__}。请检查远端文件路径、HF_TOKEN 和网络。") from exc
        if not meta.size or not meta.commit_hash:
            raise RuntimeError(f"无法确认模型大小或版本：{repo}/{name}")
        expected = sha256_etag(getattr(meta, "etag", None))
        checksums[basename] = expected
        if cached.exists() and not valid(cached, meta.size):
            raise RuntimeError(f"云盘已有同名文件但大小不符，已保留原文件：{cached}")
        if not valid(cached, meta.size):
            if promote_cloud_copy(cached, meta.size, expected, candidates):
                recovered += 1
        elif expected and not _record_matches(old, repo, name, cached):
            # A legacy flat file without a reliable manifest is adopted only
            # after checking it against the remote content digest.
            print(f"恢复旧归档记录，校验：{basename}", flush=True)
            if sha256_file(cached) != expected:
                raise RuntimeError(f"云盘同名模型 SHA-256 不符，未删除任何副本：{cached}")
        if not download_missing and not valid(cached, meta.size):
            raise RuntimeError(f"云盘缺少已验证模型 {basename}，请先运行模型预下载。")
        plan.append((repo, name, folder, cached, meta.size, meta.commit_hash))

    # Reconcile the manifest before displaying initial progress or downloading.
    # Only clean model paths explicitly owned by this downloader.
    def cleanup_item(item, trusted=False):
        repo, name, folder, cached, size, _ = item
        if not cleanup_duplicates:
            return 0
        return deduplicate(cached, size, checksums.get(cached.name),
                           model_candidates(cache, local_cache_stage, local_models, legacy_local,
                                            repo, name, folder),
                           partial_candidates(cache, local_cache_stage, legacy_local, repo, name),
                           trusted=trusted)

    for item in plan:
        repo, name, _, cached, size, revision = item
        if valid(cached, size):
            manifest[cached.name] = {"repo": repo, "name": name, "size": size,
                                     "revision": revision, "sha256": checksums.get(cached.name)}
    _save_manifest(cache, manifest)
    for item in plan:
        if valid(item[3], item[4]):
            cleaned_bytes += cleanup_item(item)
    print(f"启动恢复：已归档 {sum(valid(p[3], p[4]) for p in plan)}/{len(plan)} 个；"
          f"恢复遗留云盘模型 {recovered} 个；去重释放 {cleaned_bytes/GIB:.2f} GiB", flush=True)

    total = sum(p[4] for p in plan)
    missing = sum(p[4] for p in plan if not valid(p[3], p[4]))
    print(f"本次模型 {len(plan)} 个，共 {total/GIB:.1f} GiB；云盘需新增约 {missing/GIB:.1f} GiB", flush=True)
    print(f"模型仓库：{cache}；请确认谷歌云盘配额充足。", flush=True)
    # Drive mounts may report a filesystem quota rather than Google's actual
    # shared account quota. Partially downloaded files can already occupy it.
    print(f"云盘报告剩余空间：{shutil.disk_usage(cache).free/GIB:.1f} GiB（仅供参考）", flush=True)
    progress = DownloadProgress(plan, enabled=show_progress)
    drive_lock = threading.Lock()
    reserve = 12 * GIB

    def record(item):
        repo, name, _, cached, size, revision = item
        if not valid(cached, size):
            raise RuntimeError(f"云盘模型未完成：{cached.name}")
        manifest[cached.name] = {"repo": repo, "name": name, "size": size,
                                 "revision": revision, "sha256": checksums.get(cached.name)}
        _save_manifest(cache, manifest)
        progress.change(cached.name, "complete", done=size, archive=size)

    def archive(source, cached, size):
        progress.change(cached.name, "waiting_archive", done=size)
        with drive_lock:
            progress.change(cached.name, "archiving", archive=0)
            started = time.monotonic()
            if not valid(cached, size):
                if cached.exists():
                    raise RuntimeError(f"云盘同名模型大小不符：{cached}")
                print(f"归档到云盘：{cached.name}", flush=True)
                partial = cached.with_name(cached.name + ".partial")
                copied = 0
                digest = hashlib.sha256()
                # Do not delete an intact local download if archiving fails.
                with source.open("rb") as inp, partial.open("wb") as out:
                    while True:
                        chunk = inp.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        digest.update(chunk)
                        copied += len(chunk)
                        progress.change(cached.name, archive=copied)
                    out.flush()
                    os.fsync(out.fileno())
                if copied != size or not valid(partial, size):
                    raise RuntimeError(f"云盘归档校验失败：{cached.name}")
                actual = digest.hexdigest()
                expected = checksums.get(cached.name)
                if expected and actual != expected:
                    raise RuntimeError(f"模型 SHA-256 校验失败，保留本地和云盘暂存：{cached.name}")
                checksums[cached.name] = actual
                partial.replace(cached)
            else:
                # A second writer may have published this path. Never discard
                # the local file merely because its length matches.
                actual = sha256_file(cached)
                expected = checksums.get(cached.name)
                if (expected and actual != expected) or sha256_file(source) != actual:
                    raise RuntimeError(f"云盘已有不同内容的同名模型，保留本地副本：{cached.name}")
                checksums[cached.name] = actual
            if not valid(cached, size):
                raise RuntimeError(f"云盘归档校验失败：{cached.name}")
            progress.change(cached.name, "verifying", archive=size)
            # The coordinator records the archive before removing local files.
            rate = size / max(.01, time.monotonic()-started) / 1e6
            print(f"云盘归档完成：{cached.name}，平均复制 {rate:.1f} MB/s", flush=True)

    def existing_drive_stage(repo_stage, name):
        # Never use the apparent size of an incomplete Xet file as progress.
        target = repo_stage / name
        metadata_dir = repo_stage / ".cache/huggingface/download" / Path(name).parent
        if target.exists():
            return True
        try:
            return any(metadata_dir.glob(Path(name).name + "*.incomplete"))
        except OSError:
            return True

    def transfer(item, location):
        repo, name, _, cached, size, revision = item
        use_local = location == "local"
        repo_stage = (local_stage if use_local else staging) / repo.replace("/", "--")
        repo_stage.mkdir(parents=True, exist_ok=True)

        def download():
            progress.change(cached.name, "downloading", done=0)
            print(f"{'高速下载到本地' if use_local else '继续或直接下载到云盘'}：{cached.name} ({size/GIB:.1f} GiB)", flush=True)
            if size >= 50_000_000_000:
                try:
                    import hf_xet
                    from huggingface_hub import constants
                    if constants.HF_HUB_DISABLE_XET:
                        raise RuntimeError("Xet 已被禁用，请重新运行最新版 Notebook。")
                except ImportError as exc:
                    raise RuntimeError("大于 50GB 的模型需要 hf_xet。") from exc
            kwargs = {}
            if show_progress:
                kwargs["tqdm_class"] = progress.bar_class(cached.name)
            started = time.monotonic()
            got = Path(hf_hub_download(repo_id=repo, filename=name, revision=revision,
                                       local_dir=str(repo_stage), token=token,
                                       cache_dir=str((local_stage if use_local else staging) / ".hub-cache"),
                                       **kwargs))
            if not valid(got, size):
                raise RuntimeError(f"下载不完整：{name}；重新运行可继续。")
            progress.change(cached.name, done=size)
            print(f"下载就绪：{cached.name}，平均 {size/max(.01,time.monotonic()-started)/1e6:.1f} MB/s（含缓存）", flush=True)
            return got

        try:
            if use_local:
                # Release this download slot as soon as the file is ready.
                # The coordinator transfers ownership to the independent archive pool.
                got = download()
                progress.change(cached.name, "waiting_archive", done=size)
                return got
            progress.change(cached.name, "waiting_drive")
            # Direct downloads and copies share a single writer lane.
            with drive_lock:
                got = download()
                if cached.exists():
                    if not valid(cached, size) or sha256_file(got) != sha256_file(cached):
                        raise RuntimeError(f"同名模型发生冲突，保留暂存文件：{cached}")
                else:
                    got.replace(cached)
                progress.change(cached.name, "verifying", archive=size)
                return None
        except Exception as exc:
            progress.change(cached.name, "error")
            raise RuntimeError(f"模型处理失败：{repo}/{name}；{type(exc).__name__}。已完成文件保留，请查看原始异常后重试。") from exc

    queue = []
    for item in plan:
        if valid(item[3], item[4]):
            record(item)
            progress.change(item[3].name, "cached")
        else:
            queue.append(item)
    downloading = {}
    archiving = {}
    first_error = None
    archive_backlog = 4
    progress.start_reporter()
    try:
        with ThreadPoolExecutor(max_workers=workers) as downloads, ThreadPoolExecutor(max_workers=1) as archives:
            def enqueue_archive(item, source, remove_local):
                progress.change(item[3].name, "waiting_archive", done=item[4])
                future = archives.submit(archive, source, item[3], item[4])
                archiving[future] = (item, source, remove_local)

            while queue or downloading or archiving:
                # The main coordinator is the only manifest writer.
                for future in list(archiving):
                    if future.done():
                        item, source, remove_local = archiving.pop(future)
                        try:
                            future.result()
                            record(item)
                            # An archive has now been written, fsynced, size-checked
                            # and recorded. Never delete the source before record().
                            if remove_local and source.is_file() and not source.is_symlink():
                                # Freshly copied, fsynced and recorded staging file.
                                # This is not a second checksum read of the mounted
                                # destination; final cloud synchronization is in Colab.
                                cleaned_bytes += source.stat().st_size
                                source.unlink()
                            cleaned_bytes += cleanup_item(item, trusted=True)
                        except Exception as exc:
                            first_error = first_error or exc
                            progress.change(item[3].name, "error")
                for future in list(downloading):
                    if future.done():
                        item, location, _ = downloading.pop(future)
                        try:
                            source = future.result()
                            if location == "local":
                                enqueue_archive(item, source, True)
                            else:
                                record(item)
                                cleaned_bytes += cleanup_item(item, trusted=True)
                        except Exception as exc:
                            first_error = first_error or exc
                            progress.change(item[3].name, "error")
                if first_error is not None:
                    queue.clear()

                total_ram, available_ram = download_memory()
                free_disk = shutil.disk_usage(local_stage or cache).free
                # The full size of in-progress local downloads is reserved.
                # Completed files waiting for archive already occupy disk and
                # are reflected in disk_usage, so do not reserve them again.
                reserved = sum(amount for _, _, amount in downloading.values())
                direct_busy = any(location == "drive" for _, location, _ in downloading.values())

                # Reuse finalized local files left by interrupted older versions,
                # without invoking HF again or moving their download destination.
                def ready_local(item):
                    repo, name, folder, cached, size, _ = item
                    for path, _, kind in model_candidates(cache, local_cache_stage, local_models,
                                                          legacy_local, repo, name, folder):
                        if kind.startswith("local_") and valid(path, size):
                            return path, kind
                    return None

                if queue and len(archiving) < archive_backlog:
                    for idx, item in enumerate(queue):
                        candidate = ready_local(item)
                        if candidate:
                            path, kind = candidate
                            queue.pop(idx)
                            enqueue_archive(item, path, kind == "local_stage")
                            break

                # Never overlap HF file transfers. A completed local file can
                # be archived while the next file downloads.
                if queue and not downloading:
                    selected = None
                    direct_fallback = None
                    for idx, item in enumerate(queue):
                        repo, name, folder, cached, size, _ = item
                        if ready_local(item):
                            continue
                        drive_stage = staging / repo.replace("/", "--")
                        if existing_drive_stage(drive_stage, name):
                            # Resume an old Drive download in place when the
                            # writer lane is free; otherwise look for local work.
                            if not direct_busy and not archiving:
                                selected = (idx, "drive", 0)
                                break
                            continue
                        if local_stage is not None and len(archiving) < archive_backlog:
                            staged = local_stage / repo.replace("/", "--") / name
                            need = 0 if valid(staged, size) else size
                            if free_disk >= reserve + reserved + need:
                                selected = (idx, "local", need)
                                break
                        # Do not send a huge file to Drive just because the
                        # SSD is temporarily occupied by in-flight jobs.
                        if not direct_busy and not archiving and not downloading and direct_fallback is None:
                            direct_fallback = (idx, "drive", 0)
                    if selected is None:
                        selected = direct_fallback
                    if selected is not None:
                        idx, location, amount = selected
                        item = queue.pop(idx)
                        future = downloads.submit(transfer, item, location)
                        downloading[future] = (item, location, amount)

                progress.resources(download_limit=workers,
                                   downloading=len(downloading),
                                   archive_jobs=len(archiving),
                                   total_ram=total_ram,
                                   available_ram=available_ram,
                                   free_disk=free_disk,
                                   reserved_disk=sum(amount for _, _, amount in downloading.values()),
                                   direct_drive=direct_busy,
                                   cleaned_bytes=cleaned_bytes)

                active = tuple(downloading) + tuple(archiving)
                if active:
                    wait(active, timeout=1, return_when=FIRST_COMPLETED)
                elif queue:
                    raise RuntimeError("下载调度无法继续，请检查磁盘及云盘状态。")
        if first_error is not None:
            raise first_error
    finally:
        progress.close()
    print(f"去重累计释放：{cleaned_bytes/GIB:.2f} GiB", flush=True)
    print("✅ 云盘模型归档与清单全部就绪；关闭运行环境前请确认云盘同步完成。", flush=True)
    return [p[3] for p in plan]


def ensure_prompt_guides(guides_dir, cache_dir=None):
    """Ensure the official MiniMax H3 prompt-writing guides exist for video prompt rewriting."""
    import urllib.request

    guides_path = Path(guides_dir)
    guides_path.mkdir(parents=True, exist_ok=True)
    drive_guides = Path(cache_dir) / "guides" if cache_dir else None
    token = os.environ.get("HF_TOKEN") or None
    ready = []
    for repo, hf_name, filename, fallback_url in PROMPT_GUIDES:
        target = guides_path / filename
        if target.is_file() and target.stat().st_size > 0:
            ready.append(target)
            continue
        cached = drive_guides / filename if drive_guides else None
        if cached is not None and cached.is_file() and cached.stat().st_size > 0:
            atomic_copy(cached, target)
            ready.append(target)
            continue
        downloaded = None
        try:
            from huggingface_hub import hf_hub_download
            with tempfile.TemporaryDirectory(prefix="h3_guide_") as tmp:
                got = Path(hf_hub_download(repo_id=repo, filename=hf_name, local_dir=tmp, token=token))
                if got.is_file() and got.stat().st_size > 0:
                    downloaded = got.read_bytes()
        except Exception:
            downloaded = None
        if not downloaded:
            try:
                with urllib.request.urlopen(fallback_url, timeout=30) as resp:
                    downloaded = resp.read()
            except Exception as exc:
                raise RuntimeError(f"无法下载官方提示词指南：{filename}；{type(exc).__name__}") from exc
        if not downloaded:
            raise RuntimeError(f"官方提示词指南内容为空：{filename}")
        partial = target.with_name(target.name + ".partial")
        try:
            partial.write_bytes(downloaded)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
        if cached is not None:
            try:
                atomic_copy(target, cached)
            except OSError:
                pass
        print(f"已准备官方提示词指南：{filename}", flush=True)
        ready.append(target)
    return ready


def prepare_runtime_models(comfy_dir, cache_dir, blackwell, modes,
                           include_image=True, include_rewriter=True,
                           prefer_local=False, download_missing=True,
                           guides_dir=None):
    """Attach weights without pre-copying a complete production profile.

    Smart local acceleration is now task-driven: initialize only the model
    links and cache index here. The idle inference scheduler prepares requested
    weights and reclaims the bounded local cache when necessary.
    """
    from runtime_model_cache import RuntimeModelCache

    comfy_dir, cache = Path(comfy_dir), Path(cache_dir)
    modes = tuple(modes)
    if not modes:
        raise ValueError("没有可用的生产模式")
    files = file_list(blackwell, include_image, include_rewriter, modes)
    cached = prefetch_cache(cache, files=files, local_models=comfy_dir / "models",
                           download_missing=download_missing)
    manager = RuntimeModelCache(comfy_dir, cache, enabled=prefer_local)
    manager.configure(files, cached, _manifest(cache))
    if guides_dir:
        ensure_prompt_guides(guides_dir, cache_dir=cache)
    status = manager.status()
    print(f"模型已挂载：{len(files)} 个；本地缓存 {status['used']/GIB:.1f}/"
          f"{status['budget']/GIB:.1f} GiB，磁盘保留 {status['reserve']/GIB:.1f} GiB。", flush=True)
    if prefer_local:
        print("智能按需缓存：启动时不预复制权重，任务执行前才缓存所需模型。", flush=True)
    else:
        print("仅云盘模式：直接引用云盘权重，不创建本地模型副本。", flush=True)
    return [comfy_dir / "models" / folder / Path(name).name for _, name, folder in files]
