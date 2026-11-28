"""Adaptive, conservative single-GPU ComfyUI scheduling for Colab.

One warm primary plus at most one independent experimental worker. Admission
uses measured serial peaks, not GPU model names. Disk weights are shared;
CUDA allocations are NOT shared. Unknown workload classes run alone first.
"""
import atexit
import copy
import json
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
import urllib.error
from collections import deque
from pathlib import Path


def resources():
    """MiB, with fail-closed telemetry (serial if any reading is unavailable)."""
    try:
        raw = subprocess.check_output([
            "nvidia-smi", "-i", "0", "--query-gpu=memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True, timeout=3)
        total, used, util = map(int, raw.strip().split(","))
        mem = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("MemTotal", "MemAvailable"):
                    mem[k] = int(v.split()[0]) // 1024
        return {"total": total, "used": used, "util": util,
                "ram_total": mem["MemTotal"], "ram_used": mem["MemTotal"] - mem["MemAvailable"]}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None


def can_overlap(profile, sample, utilization):
    """Both full serial budgets plus headroom must fit. Unknown means no."""
    if not profile or not sample or len(utilization) < 3:
        return False
    # Keep spare room for CUDA context, allocator fragmentation, host spikes.
    gpu_budget = profile["gpu"] * 1.15
    ram_budget = profile["ram"] * 1.15
    gpu_reserve = max(2048, sample["total"] * .08)
    ram_reserve = max(4096, sample["ram_total"] * .10)
    return (max(2 * gpu_budget, sample["used"] + gpu_budget) + gpu_reserve <= sample["total"]
            and max(2 * ram_budget, sample["ram_used"] + ram_budget) + ram_reserve <= sample["ram_total"]
            and sum(utilization) / len(utilization) < 85)


def failed(message):
    return {"outputs": {}, "status": {"status_str": "error", "messages": [
        ["execution_error", {"node_type": "AdaptivePool", "exception_message": message}]]}}


def is_oom(entry):
    if entry.get("status", {}).get("status_str") != "error":
        return False
    message = json.dumps(entry.get("status", {}).get("messages", []), ensure_ascii=False).lower()
    return any(s in message for s in ("out of memory", "outofmemory", "cuda error: memory allocation"))


class AdaptivePool:
    def __init__(self, request, primary, client_id, comfy_dir, input_dir, output_dir,
                 monitor_worker, telemetry=resources, interval=1.5, model_cache=None):
        self.request = request
        self.urls = [primary, "http://127.0.0.1:8189"]
        self.client_id = client_id
        self.comfy_dir, self.input_dir, self.output_dir = map(Path, (comfy_dir, input_dir, output_dir))
        self.monitor_worker = monitor_worker
        self.telemetry = telemetry
        self.interval = interval
        self.model_cache = model_cache
        self.preparation = None
        self.prepared_jid = None
        self.lock = threading.RLock()
        self.pending = deque()
        self.jobs = {}
        self.active = {}
        self.profiles = {}
        self.blocked = set()
        self.proc = None
        self.ready = False
        self.start_deadline = 0
        self.start_failed = False
        self.wave = None
        self.sample = None
        self.utilization = deque(maxlen=5)
        self.reason = "learning_serial"
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True, name="adaptive-pool")
        atexit.register(self.close)

    def start(self):
        self.thread.start()

    def submit(self, workflow, profile=None, free_after=False):
        jid = str(uuid.uuid4())
        wf = copy.deepcopy(workflow)
        if "sv" in wf:
            wf["sv"]["inputs"]["filename_prefix"] = "H3Toybox/h3t_" + jid
        if "isave" in wf:
            wf["isave"]["inputs"]["filename_prefix"] = "H3Toybox/img_" + jid
        with self.lock:
            self.jobs[jid] = {"id": jid, "wf": wf, "profile": profile, "state": "queued",
                              "free_after": free_after, "attempt": 0, "actual": None}
            self.pending.append(jid)
        return jid

    def known(self, jid):
        with self.lock:
            return jid in self.jobs

    def actual_id(self, jid):
        with self.lock:
            return self.jobs.get(jid, {}).get("actual") if jid in self.jobs else jid

    def history(self, jid):
        with self.lock:
            return self.jobs.get(jid, {}).get("result")

    def queue(self):
        with self.lock:
            return {"queue_running": [[0, jid] for jid in self.active.values()],
                    "queue_pending": [[0, jid] for jid in self.pending]}

    def status(self):
        with self.lock:
            return {"enabled": True, "running": len(self.active), "queued": len(self.pending),
                    "workers": 1 + int(self.ready), "reason": self.reason,
                    "gpu": dict(self.sample) if self.sample else None,
                    "disk_cache": self.model_cache.status() if self.model_cache else None}

    def cancel_pending(self, jid):
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                return True
            if job["state"] == "running":
                return False
            if job["state"] == "queued":
                self.pending.remove(jid)
                self.terminal(job, failed("任务已取消"))
            return True

    def terminal(self, job, entry):
        # No large workflow retention after completion. Keep outputs for browser/agent.
        # Image-edit verification needs the executed graph (ComfyUI history prompt).
        job["result"] = {"outputs": entry.get("outputs", {}), "status": entry.get("status", {}),
                         "prompt": entry.get("prompt")}
        job["state"] = "done"
        job.pop("wf", None)

    def call(self, worker, path, payload=None):
        return self.request(self.urls[worker], path, payload)

    def launch_secondary(self):
        if self.proc is not None or self.start_failed:
            return
        try:
            with socket.socket() as check:
                check.bind(("127.0.0.1", 8189))
            runtime = self.comfy_dir / "adaptive_worker_2"
            runtime.mkdir(exist_ok=True)
            for name in ("temp", "user"):
                (runtime / name).mkdir(exist_ok=True)
            with (runtime / "worker.log").open("ab") as log:
                self.proc = subprocess.Popen([
                    sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8189",
                    "--input-directory", str(self.input_dir), "--output-directory", str(self.output_dir),
                    "--temp-directory", str(runtime / "temp"), "--user-directory", str(runtime / "user")],
                    cwd=self.comfy_dir, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.start_deadline = time.monotonic() + 90
            self.reason = "starting_worker"
        except OSError:
            self.start_failed = True

    def check_secondary(self):
        if self.proc is None:
            return
        if self.proc.poll() is not None or (not self.ready and time.monotonic() > self.start_deadline):
            self.retire_secondary()
            self.start_failed = True
            return
        if not self.ready:
            try:
                self.call(1, "/system_stats")
                self.ready = True
                self.monitor_worker(self.urls[1])
            except Exception:
                pass

    def retire_secondary(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            self.proc = None
        self.ready = False

    def dispatch(self, worker, jid, now):
        job = self.jobs[jid]
        job.update(state="running", worker=worker, started=now, attempt=job["attempt"] + 1,
                   peak_gpu=0, peak_ram=0, samples=0, parallel=False, misses=0)
        actual = str(uuid.uuid4())
        job["actual"] = actual
        self.active[worker] = jid
        try:
            response = self.call(worker, "/prompt", {"prompt": job["wf"], "client_id": self.client_id,
                                                    "prompt_id": actual})
            job["actual"] = response["prompt_id"]
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:
                self.active.pop(worker, None)
                self.terminal(job, failed("工作流校验失败：" + exc.read().decode("utf-8", "replace")[:2000]))
                return
            job["submit_error"] = str(exc)
        except Exception as exc:
            # A timeout is ambiguous: only reconcile the known ID, never blindly resubmit.
            job["submit_error"] = str(exc)

    def observe(self, now):
        for worker, jid in list(self.active.items()):
            job = self.jobs[jid]
            if self.sample:
                job["peak_gpu"] = max(job["peak_gpu"], self.sample["used"])
                job["peak_ram"] = max(job["peak_ram"], self.sample["ram_used"])
                job["samples"] += 1
            try:
                entry = self.call(worker, "/history/" + job["actual"]).get(job["actual"])
                if not entry:
                    queue = self.call(worker, "/queue")
                    found = any(item[1] == job["actual"] for k in ("queue_running", "queue_pending")
                                for item in queue.get(k, []))
                    job["misses"] = 0 if found else job["misses"] + 1
                    if job["misses"] >= 4:
                        entry = failed(job.get("submit_error", "推理任务已丢失，未自动重复提交"))
                    else:
                        continue
            except Exception as exc:
                job["misses"] += 1
                if worker == 1 and (self.proc is None or self.proc.poll() is not None):
                    entry = failed("额外推理进程已退出，无法确认任务结果，请载入原设置重试。")
                elif job["misses"] >= 20:
                    entry = failed("推理引擎不可用，任务结果未知：" + str(exc))
                else:
                    continue
            del self.active[worker]
            key = job["profile"]
            elapsed = max(.1, now - job["started"])
            error = entry.get("status", {}).get("status_str") == "error"
            if self.wave and jid in self.wave["ids"]:
                self.wave["ok"] = self.wave["ok"] and not error
            if is_oom(entry) and job["parallel"] and job["attempt"] == 1:
                self.blocked.add(key)
                job.update(state="queued", actual=None, force_serial=True)
                self.pending.appendleft(jid)
                # Confirmed OOM, not an uncertain network error. Retry only after wave drains.
                continue
            if not error and key and not job["parallel"] and not self.proc and job["samples"] >= 4:
                old = self.profiles.get(key, {})
                self.profiles[key] = {"gpu": max(job["peak_gpu"], old.get("gpu", 0)),
                                      "ram": max(job["peak_ram"], old.get("ram", 0)),
                                      "seconds": elapsed if not old else .7 * old["seconds"] + .3 * elapsed}
            if job["free_after"] and not self.active:
                try:
                    self.call(worker, "/free", {"unload_models": True, "free_memory": True})
                except Exception:
                    pass
            self.terminal(job, entry)

    def begin_prepare(self, jid):
        """Stage requested disk weights in a background thread while engines idle.

        The job remains pending, and the scheduler lock is not held during
        potentially slow Drive reads. No other job is dispatched until this
        preparation finishes, even if the pending job is cancelled.
        """
        if self.model_cache is None:
            self.prepared_jid = jid
            return
        state = {"jid": jid, "error": None, "done": threading.Event()}
        graph = self.jobs[jid]["wf"]

        def work():
            try:
                self.model_cache.prepare(graph)
            except Exception as exc:
                state["error"] = str(exc)
            finally:
                state["done"].set()

        state["thread"] = threading.Thread(target=work, daemon=True, name="model-disk-cache")
        self.preparation = state
        self.reason = "preparing_models"
        state["thread"].start()

    def tick(self):
        now = time.monotonic()
        self.sample = self.telemetry()
        with self.lock:
            if self.sample:
                self.utilization.append(self.sample["util"])
            else:
                self.utilization.clear()
            self.check_secondary()
            self.observe(now)
            if self.preparation is not None:
                prep = self.preparation
                if not prep["done"].is_set():
                    self.reason = "preparing_models"
                    return
                self.preparation = None
                jid = prep["jid"]
                if jid in self.pending:
                    if prep["error"]:
                        self.pending.remove(jid)
                        self.terminal(self.jobs[jid], failed("模型准备失败：" + prep["error"]))
                    else:
                        self.prepared_jid = jid
            if self.wave and not self.active:
                wave = self.wave
                # Compare the entire pair, including stagger and startup overhead, to serial.
                if not wave["ok"] or wave["baseline"] / max(.1, now - wave["started"]) < 1.08:
                    self.blocked.add(wave["key"])
                self.wave = None
            if self.wave:
                self.reason = "parallel"
                return
            if not self.pending:
                if not self.active:
                    self.retire_secondary()
                self.reason = "idle" if not self.active else "serial"
                return
            if not self.active:
                # Use the warm primary for all unknown/exclusive workloads.
                self.retire_secondary()
                try:
                    remote = self.call(0, "/queue")
                    if remote.get("queue_running") or remote.get("queue_pending"):
                        self.reason = "waiting_engine"
                        return
                except Exception:
                    self.reason = "waiting_engine"
                    return
                jid = self.pending[0]
                if self.model_cache is not None and self.prepared_jid != jid:
                    self.begin_prepare(jid)
                    return
                self.prepared_jid = None
                self.utilization.clear()
                self.dispatch(0, self.pending.popleft(), now)
                self.reason = "serial"
                return
            if set(self.active) != {0}:
                return
            running = self.jobs[self.active[0]]
            candidate = self.jobs[self.pending[0]]
            key = running["profile"]
            profile = self.profiles.get(key)
            # A second worker can only use the already prepared paths.
            # Never modify a model link or evict a cache while a job is active.
            if self.model_cache is not None and not (
                    self.model_cache.required(candidate["wf"]) <= self.model_cache.required(running["wf"])):
                self.reason = "serial_safe"
                return
            if (not key or candidate["profile"] != key or key in self.blocked or self.start_failed
                    or running.get("force_serial") or candidate.get("force_serial")
                    or running["samples"] < 3 or not can_overlap(profile, self.sample, self.utilization)):
                self.reason = "serial_safe"
                return
            if not self.ready:
                # Do not pay the startup cost repeatedly for short jobs.
                if profile["seconds"] >= 25 and now - running["started"] < profile["seconds"] * .5:
                    self.launch_secondary()
                return
            # Recheck fresh measurements after process startup, before allocating model weights.
            if not can_overlap(profile, self.sample, self.utilization):
                return
            second = self.pending.popleft()
            self.dispatch(1, second, now)
            if 1 not in self.active:
                self.blocked.add(key)
                return
            running["parallel"] = self.jobs[second]["parallel"] = True
            self.wave = {"ids": (running["id"], second), "key": key, "ok": True,
                         "baseline": 2 * profile["seconds"], "started": running["started"]}
            self.reason = "parallel"

    def run(self):
        while not self.stopping.is_set():
            try:
                self.tick()
            except Exception as exc:
                print("adaptive pool:", repr(exc), flush=True)
            self.stopping.wait(self.interval)

    def close(self):
        self.stopping.set()
        if self.model_cache is not None:
            self.model_cache.cancel()
        with self.lock:
            self.retire_secondary()
            prep = self.preparation
        if prep is not None:
            prep["thread"].join(timeout=10)
