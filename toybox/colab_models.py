"""Colab model preparation: one persistent cache, bounded local disk staging."""
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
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
    partial.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    partial.replace(path)


def _record_matches(record, repo, name, cached):
    return (isinstance(record, dict) and record.get("repo") == repo
            and record.get("name") == name
            and isinstance(record.get("size"), int) and record["size"] > 0
            and valid(cached, record["size"]))


def prefetch_cache(cache_dir, files=None, include_image=True, include_rewriter=True,
                   local_models=None, download_missing=True, accelerate=False,
                   staging_root=None):
    """Write checkpoints directly to the mounted Drive, with resumable staging.

    No GPU check or ComfyUI dependency. Optional bounded local staging overlaps
    one download with one Drive copy; otherwise download directly to Drive.
    Existing complete Drive files are never deleted. The manifest records byte
    lengths and remote identity; it does not claim full SHA256 verification.
    """
    # The BF16 encoder exceeds the Hub's ordinary HTTP download size limit.
    # Keep Xet enabled, put its cache on Drive, and use sequential reconstruction
    # for the mounted filesystem. Notebook entrypoints set these before importing HF.
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    staging = cache / ".downloads"
    local_stage = Path(staging_root or "/content/h3_model_staging") if accelerate else None
    if local_stage is not None:
        local_stage.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_DISABLE_XET"] = "0"
    os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
    os.environ["HF_XET_CACHE"] = str((local_stage or staging) / ".xet-cache")
    if accelerate:
        # Older Xet high-performance settings can need 64 GiB RAM.
        # Recent versions size their buffers adaptively; use conservatively.
        try:
            from importlib.metadata import version
            import re
            version_parts = tuple(int(x) for x in re.findall(r"\d+", version("hf_xet"))[:3])
            ram = int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines()
                           if x.startswith("MemAvailable:"))) / 2**20
            high_performance = ram >= (24 if version_parts >= (1, 7, 0) else 64)
        except (OSError, ValueError, ImportError, StopIteration):
            high_performance = False
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1" if high_performance else "0"
        print(f"高速模式：本地剩余 {shutil.disk_usage(local_stage).free/GIB:.1f} GiB；Xet 高性能设置 {'开启' if high_performance else '自动默认'}", flush=True)
    else:
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "0"
    os.environ["HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY"] = "1"
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    from huggingface_hub import get_hf_file_metadata, hf_hub_url, hf_hub_download
    manifest = _manifest(cache)
    files = all_cache_files(include_image, include_rewriter) if files is None else list(dict.fromkeys(files))
    token = os.environ.get("HF_TOKEN") or None
    plan = []
    seen = {}
    for repo, name, folder in files:
        basename = Path(name).name
        if basename in seen and seen[basename] != (repo, name):
            raise RuntimeError(f"模型文件名冲突，未覆盖已有权重：{basename}")
        seen[basename] = (repo, name)
        cached = cache / basename
        old = manifest.get(basename)
        if _record_matches(old, repo, name, cached):
            plan.append((repo, name, folder, cached, old["size"], old.get("revision")))
            continue
        if not download_missing:
            raise RuntimeError(f"云盘缺少已验证模型 {basename}，请先运行模型预下载。")
        print(f"检查模型：{basename}", flush=True)
        try:
            meta = get_hf_file_metadata(hf_hub_url(repo, name), token=token)
        except Exception as exc:
            raise RuntimeError(f"模型元数据检查失败：{repo}/{name}；{type(exc).__name__}。请检查远端文件路径、HF_TOKEN 和网络。") from exc
        if not meta.size or not meta.commit_hash:
            raise RuntimeError(f"无法确认模型大小或版本：{repo}/{name}")
        if cached.exists() and not valid(cached, meta.size):
            raise RuntimeError(f"云盘已有同名文件但大小不符，请检查后手动处理：{cached}")
        plan.append((repo, name, folder, cached, meta.size, meta.commit_hash))

    total = sum(p[4] for p in plan)
    missing = sum(p[4] for p in plan if not valid(p[3], p[4]))
    print(f"本次模型 {len(plan)} 个，共 {total/GIB:.1f} GiB；云盘需新增约 {missing/GIB:.1f} GiB", flush=True)
    print(f"模型仓库：{cache}；请确认谷歌云盘配额充足。", flush=True)
    # Drive mounts may report a filesystem quota rather than Google's actual
    # shared account quota. Partially downloaded files can already occupy it.
    print(f"云盘报告剩余空间：{shutil.disk_usage(cache).free/GIB:.1f} GiB（仅供参考）", flush=True)
    def record(item):
        repo, name, _, cached, size, revision = item
        if not valid(cached, size):
            raise RuntimeError(f"云盘模型未完成：{cached.name}")
        manifest[cached.name] = {"repo": repo, "name": name, "size": size, "revision": revision}
        _save_manifest(cache, manifest)

    def archive(source, cached, size, remove_local):
        started = time.monotonic()
        if not valid(cached, size):
            if cached.exists():
                raise RuntimeError(f"云盘同名模型大小不符：{cached}")
            print(f"正在归档到云盘：{cached.name} ({size/GIB:.1f} GiB)", flush=True)
            atomic_copy(source, cached)
        if not valid(cached, size):
            raise RuntimeError(f"云盘归档校验失败：{cached.name}")
        if remove_local:
            source.unlink()
        rate = size / max(.01, time.monotonic()-started) / 1e6
        print(f"云盘归档完成：{cached.name}，平均复制 {rate:.1f} MB/s", flush=True)

    def existing_drive_stage(repo_stage, name):
        # Preserve existing in-progress downloads instead of changing their
        # destination mid-file. HF stores partial files below .cache.
        target = repo_stage / name
        metadata_dir = repo_stage / ".cache/huggingface/download" / Path(name).parent
        if target.exists():
            return True
        try:
            return any(metadata_dir.glob(Path(name).name + "*.incomplete"))
        except OSError:
            return True

    reserve = 12 * GIB
    pending = None
    pending_item = None
    def finish_upload():
        nonlocal pending, pending_item
        if pending is not None:
            pending.result()
            record(pending_item)
            pending, pending_item = None

    # Exactly one archive in flight. A second model may download while the
    # previous one is copied, but only if disk has room for its entire size.
    # Local files are removed only after a verified Drive copy.
    with ThreadPoolExecutor(max_workers=1) as uploader:
        for i, item in enumerate(plan, 1):
            repo, name, folder, cached, size, revision = item
            if pending is not None and pending.done():
                finish_upload()
            if valid(cached, size):
                print(f"[{i}/{len(plan)}] 已缓存：{cached.name}", flush=True)
                record(item)
                continue

            candidate = Path(local_models) / folder / cached.name if local_models else None
            if valid(candidate, size):
                finish_upload()
                print(f"[{i}/{len(plan)}] 复用本地模型：{cached.name}", flush=True)
                pending = uploader.submit(archive, candidate, cached, size, False)
                pending_item = item
                continue
            if not download_missing:
                raise RuntimeError(f"云盘缺少模型：{cached.name}")

            repo_stage = staging / repo.replace("/", "--")
            local_repo = local_stage / repo.replace("/", "--") if local_stage is not None else None
            use_local = False
            if local_repo is not None and not existing_drive_stage(repo_stage, name):
                staged = local_repo / name
                if not valid(staged, size) and shutil.disk_usage(local_stage).free < size + reserve:
                    finish_upload()
                use_local = valid(staged, size) or shutil.disk_usage(local_stage).free >= size + reserve
            if use_local:
                repo_stage = local_repo
                print(f"[{i}/{len(plan)}] 高速下载到本地：{cached.name} ({size/GIB:.1f} GiB)", flush=True)
            else:
                finish_upload()
                print(f"[{i}/{len(plan)}] 继续或直接下载到云盘：{cached.name} ({size/GIB:.1f} GiB)", flush=True)
            repo_stage.mkdir(parents=True, exist_ok=True)

            if size >= 50_000_000_000:
                try:
                    import hf_xet
                    from huggingface_hub import constants
                    if constants.HF_HUB_DISABLE_XET:
                        raise RuntimeError("Xet 已被禁用，请重新运行最新版 Notebook。")
                except ImportError as exc:
                    raise RuntimeError("大于 50GB 的模型需要 hf_xet，请运行最新版 Notebook 安装依赖。") from exc
            started = time.monotonic()
            try:
                got = Path(hf_hub_download(repo_id=repo, filename=name, revision=revision,
                                           local_dir=str(repo_stage), token=token,
                                           cache_dir=str((local_stage if use_local else staging) / ".hub-cache")))
            except Exception as exc:
                raise RuntimeError(f"下载失败：{repo}/{name}（{size/GIB:.1f} GiB）；{type(exc).__name__}。已完成文件保留，检查原始错误后重试。") from exc
            if not valid(got, size):
                raise RuntimeError(f"下载不完整：{name}；重新运行可继续。")
            print(f"下载就绪：{cached.name}，本次平均 {size/max(.01,time.monotonic()-started)/1e6:.1f} MB/s（含缓存）", flush=True)
            if use_local:
                finish_upload()
                pending = uploader.submit(archive, got, cached, size, True)
                pending_item = item
            else:
                if cached.exists():
                    if not valid(cached, size):
                        raise RuntimeError(f"同名模型发生冲突：{cached}")
                else:
                    got.replace(cached)
                record(item)
        finish_upload()
    print("✅ 云盘模型全部就绪。可以关闭本次运行环境；下次启动无需重新下载已缓存模型。", flush=True)
    return [p[3] for p in plan]


def prepare_runtime_models(comfy_dir, cache_dir, blackwell, modes,
                           include_image=True, include_rewriter=True,
                           prefer_local=False, download_missing=True):
    """Prepare compatible filenames without downloading or copying unused profiles.

    All selected, compatible models are visible to ComfyUI. The submitted
    workflow determines which weights are actually loaded into RAM/VRAM.
    Optional local acceleration copies only the default mode and shared image/
    rewrite assets, bounded by available disk; others remain Drive links.
    """
    comfy_dir, cache = Path(comfy_dir), Path(cache_dir)
    modes = tuple(modes)
    if not modes:
        raise ValueError("没有可用的生产模式")
    files = file_list(blackwell, include_image, include_rewriter, modes)
    cached = prefetch_cache(cache, files=files, local_models=comfy_dir / "models",
                           download_missing=download_missing)
    local_priority = set(file_list(blackwell, include_image, include_rewriter, modes[:1]))
    reserve = 12 * GIB
    targets = []
    for (repo, name, folder), source in zip(files, cached):
        target = comfy_dir / "models" / folder / Path(name).name
        target.parent.mkdir(parents=True, exist_ok=True)
        size = source.stat().st_size
        if target.exists() and not target.is_symlink():
            if not valid(target, size):
                raise RuntimeError(f"本地存在大小不匹配的模型，未自动删除：{target}")
            targets.append(target)
            continue
        if target.is_symlink():
            if target.resolve() == source.resolve() and not prefer_local:
                targets.append(target)
                continue
            target.unlink()
        if (prefer_local and (repo, name, folder) in local_priority
                and shutil.disk_usage(comfy_dir).free >= size + reserve):
            print(f"加速缓存：{source.name}", flush=True)
            try:
                atomic_copy(source, target)
            except OSError as exc:
                print(f"本地复制失败，改用云盘：{exc}", flush=True)
                link_cached(source, target)
        else:
            link_cached(source, target)
        targets.append(target)
    return targets
