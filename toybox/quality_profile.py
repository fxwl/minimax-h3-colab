"""Quality-first video profile. All parameters are explicit and independent of classic Toybox."""
QUALITY_MODEL = "Sulphur3_10ErosMax_SingularityV2_TriPRISM_dmad_pdmd_realism_bf16.safetensors"
QUALITY_CLIP = "qwen3vl_32b_minimax_h3_bf16.safetensors"
QUALITY_VAE = "minimax_h3_video_vae_fp16.safetensors"
QUALITY_STEPS = 8


def _bypass(graph, node, port):
    if node not in graph:
        return
    upstream = graph[node]["inputs"][port]
    for other in graph.values():
        for key, value in other["inputs"].items():
            if value == [node, 0]:
                other["inputs"][key] = upstream
    del graph[node]


def apply_quality_workflow(graph):
    """Rewire the classic graph to native full-resolution sampling.

    The TriPRISM checkpoint already contains DMAD/PDMD and realism adapters.
    Do not compound them with the old LoRA stack, sparse attention or the
    unvalidated semantic bridge. Keep conditioning, source-tail motion context
    and synchronized video/audio decoding. The 8-step Euler/simple 12/3 recipe
    is a conservative starting point inherited from the H3 family, NOT a
    validated benchmark or a claim of an upstream TriPRISM recipe.
    """
    graph["192"]["inputs"].update(unet_name=QUALITY_MODEL, weight_dtype="default")
    graph["38"]["inputs"]["clip_name"] = QUALITY_CLIP
    graph["36"]["inputs"]["vae_name"] = QUALITY_VAE

    for node in ("53", "400", "404", "342", "344", "343", "331", "332"):
        _bypass(graph, node, "model")
    _bypass(graph, "402", "conditioning")
    graph.pop("403", None)

    old = graph["397"]["inputs"]
    seed = old["seed"]
    graph["261"]["inputs"].update(steps=QUALITY_STEPS, scheduler="simple")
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
        "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 12.0})
    return seed
