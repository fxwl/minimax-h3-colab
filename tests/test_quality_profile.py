"""CPU-only graph regression tests; no ComfyUI installation or model download."""
import ast
import copy
import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "toybox"))
from quality_profile import QUALITY_MODEL, QUALITY_CLIP, QUALITY_VAE, QUALITY_STEPS


def server_graph_builder():
    source = ast.parse((ROOT / "toybox/server.py").read_text(encoding="utf-8"))
    # Import only the pure workflow-building code, not the HTTP server or multimedia dependencies.
    wanted = [n for n in source.body if isinstance(n, ast.FunctionDef)
              and n.name in ("build_generate", "bypass")]
    names = {"N_COND", "N_SAMPLER", "N_SCHED", "N_SHIFT", "N_BRIDGE", "N_VAE",
             "N_AVAE", "N_CLIP", "N_LEN", "N_SECONDS", "N_DECODE", "N_ADECODE", "PREVIEW_ONLY"}
    for n in source.body:
        if isinstance(n, ast.Assign):
            targets = {x.id for t in n.targets for x in ast.walk(t) if isinstance(x, ast.Name)}
            if targets & names:
                wanted.append(n)
    scope = {"json": json, "random": random, "FPS": 24, "TEMPLATE_PATH": ROOT / "toybox/WF.json"}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "server_graph", "exec"), scope)
    return scope["build_generate"]


class QualityGraphTest(unittest.TestCase):
    def setUp(self):
        self.build = server_graph_builder()
        self.cfg = {
            "video_profile": "quality", "steps": {"fast": [8, 4], "normal": [12, 6]},
            "loras": {"action": ["342", "344", "343"]},
            "intensity_multipliers": {"low": .6, "mid": 1.0, "high": 1.3},
            "extend": {"context_length": "22", "audio_context_length": 24}}
        self.req = {"seconds": 5, "seed": 12345, "fast": True, "intensity": "high"}
        self.empty = {"image": [], "video": [], "audio": []}

    def verify_links(self, graph):
        for node, spec in graph.items():
            for key, value in spec["inputs"].items():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                    self.assertIn(value[0], graph, (node, key, value))

    def test_quality_modes(self):
        for task in ("T2VA", "I2VA", "FL2VA", "L2VA", "Ref2VA"):
            with self.subTest(task=task):
                chosen = copy.deepcopy(self.empty)
                if task != "T2VA":
                    chosen["image"] = [{"comfy_name": "first.png"}]
                if task == "FL2VA":
                    chosen["image"].append({"comfy_name": "last.png"})
                graph, seed = self.build(self.cfg, "test prompt", chosen, task, self.req, (1280, 736))
                self.verify_links(graph)
                self.assertEqual(seed, 12345)
                self.assertEqual(graph["192"]["inputs"]["unet_name"], QUALITY_MODEL)
                self.assertEqual(graph["38"]["inputs"]["clip_name"], QUALITY_CLIP)
                self.assertEqual(graph["36"]["inputs"]["vae_name"], QUALITY_VAE)
                self.assertEqual(graph["261"]["inputs"]["steps"], QUALITY_STEPS)
                self.assertEqual(graph["397"]["class_type"], "SamplerCustomAdvanced")
                self.assertEqual(graph["quality_guider"]["inputs"]["model"], ["333", 0])
                self.assertEqual(graph["333"]["inputs"]["model"], ["192", 0])
                self.assertEqual(graph["quality_guider"]["inputs"]["conditioning"], ["265", 0])
                self.assertEqual(graph["quality_noise"]["inputs"]["noise_seed"], 12345)
                self.assertEqual(graph["265"]["inputs"]["width"], 1280)
                self.assertEqual(graph["sv"]["inputs"]["format.codec.encoding.crf"], 12.0)
                self.assertFalse(any(n["class_type"] in ("LoraLoaderModelOnly", "SelfLiftH3Sampler", "BlockSparseAttention",
                                                        "MiniMaxH3SemanticBridgeApplyT8") for n in graph.values()))

    def test_extension(self):
        graph, _ = self.build(self.cfg, "extend", self.empty, "Ref2VA", self.req, (1280, 736),
                              {"tail_name": "tail.mp4"})
        self.verify_links(graph)
        self.assertEqual(graph["mc"]["inputs"]["conditioning"], ["265", 0])
        self.assertEqual(graph["quality_guider"]["inputs"]["conditioning"], ["mc", 0])
        self.assertEqual(graph["cv"]["inputs"]["images"], ["mt", 0])
        self.assertEqual(graph["cv"]["inputs"]["audio"], ["mt", 1])

    def test_classic_preserved(self):
        self.cfg["video_profile"] = "classic"
        graph, seed = self.build(self.cfg, "classic", self.empty, "T2VA", self.req, (1280, 736))
        self.verify_links(graph)
        self.assertEqual(seed, 12345)
        self.assertEqual(graph["397"]["class_type"], "SelfLiftH3Sampler")
        self.assertEqual(graph["261"]["inputs"]["steps"], 8)
        self.assertIn("PRISM_int8", graph["192"]["inputs"]["unet_name"])

    def test_notebook_compiles_and_uses_fork(self):
        nb = json.loads((ROOT / "H3_Toybox.ipynb").read_text(encoding="utf-8"))
        for index, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"cell-{index}", "exec")
        self.assertEqual(nb["metadata"]["colab"]["gpuType"], "G4")
        self.assertIn("APP_BRANCH = 'quality-colab'", "".join(nb["cells"][1]["source"]))
        self.assertIn('VIDEO_PROFILE = "quality"', "".join(nb["cells"][2]["source"]))
        self.assertIn("H3TOYBOX_VIDEO_PROFILE=READY_PROFILE", "".join(nb["cells"][3]["source"]))


if __name__ == "__main__":
    unittest.main()
