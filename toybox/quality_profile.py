"""Quality-first video profile. All parameters are explicit and independent of classic Toybox."""
QUALITY_MODEL = "s3_10ErosMax_SingularityV2_TriPRISM_dmad085_pdmd0333_realism15_bf16.safetensors"
QUALITY_CLIP = "qwen3vl_32b_minimax_h3_bf16.safetensors"
QUALITY_VAE = "minimax_h3_video_vae_fp16.safetensors"
QUALITY_STEPS = 8
BALANCED_MODEL = "s3_10ErosMax_SingularityV2_TriPRISM_dmad085_pdmd0333_realism15_int8_convrot.safetensors"
FAST_MODEL = "fasth3_omniref_qad_nvfp4_comfy.safetensors"
FAST_FP8_MODEL = "fasth3_omniref_fp8_comfy.safetensors"
CLIP_NVFP4 = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
CLIP_INT8 = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
TRIPRISM_REPO = "OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism"
OFFICIAL_REPO = "Comfy-Org/MiniMax-H3"
PRODUCTION_MODES = ("quality", "balanced", "speed")


def supported_modes(vram_gib, ram_gib):
    """Conservative download eligibility, not a guarantee of successful inference.

    Keep the upstream L4 workflow on small GPUs instead of spending disk on
    unvalidated full-resolution production models. Hardware can change on every
    Colab restart; this policy is evaluated again in cell 2.
    """
    if vram_gib < 32 or ram_gib < 40:
        return ("classic",)
    if vram_gib >= 75 and ram_gib >= 48:
        return PRODUCTION_MODES
    if vram_gib >= 40 and ram_gib >= 48:
        return ("balanced", "speed")
    return ("balanced",)


def production_spec(mode, blackwell=True):
    if mode not in PRODUCTION_MODES:
        raise ValueError("未知的生产模式")
    compact_clip = CLIP_NVFP4 if blackwell else CLIP_INT8
    if mode == "quality":
        model, clip, repo, crf = QUALITY_MODEL, QUALITY_CLIP, TRIPRISM_REPO, 12
    elif mode == "balanced":
        model, clip, repo, crf = BALANCED_MODEL, compact_clip, TRIPRISM_REPO, 14
    else:
        model, clip, repo, crf = (FAST_MODEL, compact_clip,
                                  "FastVideo/FastH3-Omni-NVFP4-QAD-Comfy", 16) if blackwell else (
                                  FAST_FP8_MODEL, compact_clip, "FastVideo/FastH3-Omni-FP8-Comfy", 16)
    return {"model": model, "clip": clip, "vae": QUALITY_VAE, "repo": repo,
            "steps": QUALITY_STEPS, "crf": crf}


def production_files(blackwell=True, modes=None):
    files = [(OFFICIAL_REPO, "vae/minimax_h3_audio_vae_fp32.safetensors", "vae")]
    for mode in (PRODUCTION_MODES if modes is None else modes):
        spec = production_spec(mode, blackwell)
        files += [(spec["repo"], spec["model"], "diffusion_models"),
                  (OFFICIAL_REPO, "text_encoders/" + spec["clip"], "text_encoders"),
                  (OFFICIAL_REPO, "vae/" + spec["vae"], "vae")]
    return list(dict.fromkeys(files))



def _bypass(graph, node, port):
    if node not in graph:
        return
    upstream = graph[node]["inputs"][port]
    for other in graph.values():
        for key, value in other["inputs"].items():
            if value == [node, 0]:
                other["inputs"][key] = upstream
    del graph[node]


def apply_quality_workflow(graph, mode="quality", blackwell=True):
    """Rewire the classic graph to native full-resolution sampling.

    The TriPRISM checkpoint already contains DMAD/PDMD and realism adapters.
    Do not compound them with the old LoRA stack, sparse attention or the
    unvalidated semantic bridge. Keep conditioning, source-tail motion context
    and synchronized video/audio decoding. The 8-step Euler/simple 12/3 recipe
    is a conservative starting point inherited from the H3 family, NOT a
    validated benchmark or a claim of an upstream TriPRISM recipe.
    """
    spec = production_spec(mode, blackwell)
    graph["192"]["inputs"].update(unet_name=spec["model"], weight_dtype="default")
    graph["38"]["inputs"]["clip_name"] = spec["clip"]
    graph["36"]["inputs"]["vae_name"] = spec["vae"]

    for node in ("53", "400", "404", "342", "344", "343", "331", "332"):
        _bypass(graph, node, "model")
    _bypass(graph, "402", "conditioning")
    graph.pop("403", None)

    old = graph["397"]["inputs"]
    seed = old["seed"]
    graph["261"]["inputs"].update(steps=spec["steps"], scheduler="simple")
    graph["255"]["inputs"]["sampler_name"] = "euler"
    graph["333"]["inputs"].update(shift_video=12.0, shift_audio=3.0)
    graph["quality_noise"] = {
        "class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    graph["quality_guider"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": old["model"], "conditioning": old["positive"]}}
    graph["397"] = {
        "class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["quality_noise", 0], "guider": ["quality_guider", 0],
            "sampler": old["sampler"], "sigmas": old["sigmas"],
            "latent_image": old["latent_image"]}}
    graph.pop("328", None)
    # Decode at original requested canvas size; no latent upscaler or low-res pass.
    # Latest ComfyUI supports explicit H.264 encoding CRF via these dynamic fields.
    graph["sv"]["inputs"].update({
        "format": "mp4", "format.codec": "h264",
        "format.codec.encoding": "re-encode", "format.codec.encoding.crf": float(spec["crf"])})
    return seed
