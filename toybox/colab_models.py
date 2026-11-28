"""Colab model preparation: one persistent cache, bounded local disk staging."""
import os
import shutil
import tempfile
import time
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
