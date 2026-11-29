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


def overlap_reason(profile, sample, utilization, max_util=85, other_profile=None):
    """Return None if two jobs can safely overlap, else a specific diagnostic reason."""
    cand = profile if other_profile is None else other_profile
    if not profile or not cand:
        return "learning_serial"
    if not sample or len(utilization) < 3:
        return "serial_safe"
    # Keep spare room for CUDA context, allocator fragmentation, host spikes.
    gpu_a = profile["gpu"] * 1.15
    gpu_b = cand["gpu"] * 1.15
    ram_a = profile["ram"] * 1.15
    ram_b = cand["ram"] * 1.15
    gpu_reserve = max(2048, sample["total"] * .08)
    ram_reserve = max(4096, sample["ram_total"] * .10)
    if (max(gpu_a + gpu_b, sample["used"] + gpu_b) + gpu_reserve > sample["total"]
            or max(ram_a + ram_b, sample["ram_used"] + ram_b) + ram_reserve > sample["ram_total"]):
        return "serial_vram"
    if sum(utilization) / len(utilization) >= max_util:
        return "serial_gpu_busy"
    return None


def can_overlap(profile, sample, utilization, max_util=85, other_profile=None):
    """Both full serial budgets plus headroom must fit. Unknown means no."""
    return overlap_reason(profile, sample, utilization, max_util=max_util, other_profile=other_profile) is None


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
                 monitor_worker, telemetry=resources, interval=1.5, model_cache=None,
                 unmonitor_worker=None, idle_retire_seconds=180, max_util=None):
        self.request = request
        self.urls = [primary, "http://127.0.0.1:8189"]
        self.client_id = client_id
        self.comfy_dir, self.input_dir, self.output_dir = map(Path, (comfy_dir, input_dir, output_dir))
        self.monitor_worker = monitor_worker
        self.unmonitor_worker = unmonitor_worker
        self.telemetry = telemetry
        self.interval = interval
        self.idle_retire_seconds = idle_retire_seconds
        self.max_util = int(os.environ.get("H3TOYBOX_MAX_GPU_UTIL", "85")) if max_util is None else max_util
        self.model_cache = model_cache
        if model_cache is not None and hasattr(model_cache, "before_evict") and model_cache.before_evict is None:
            model_cache.before_evict = self.free_primary
        self.preparation = None
        self.prepared_jid = None
        self.lock = threading.RLock()
        self.pending = deque()
        self.jobs = {}
        self.active = {}
        self.profiles = {}
        self.blocked = set()
        self.secondary_warm_profiles = set()
        self.secondary_model_files = None
        self.idle_since = None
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

    def free_primary(self):
        """Release resident/mmapped checkpoints on idle engines before evicting disk cache."""
        with self.lock:
            self.retire_secondary()
        try:
            self.call(0, "/free", {"unload_models": True, "free_memory": True})
        except Exception:
            pass

    def submit(self, workflow, profile=None, free_after=False, priority=False):
        jid = str(uuid.uuid4())
        wf = copy.deepcopy(workflow)
        if "sv" in wf:
            wf["sv"]["inputs"]["filename_prefix"] = "H3Toybox/h3t_" + jid
        if "isave" in wf:
            wf["isave"]["inputs"]["filename_prefix"] = "H3Toybox/img_" + jid
        with self.lock:
            self.jobs[jid] = {"id": jid, "wf": wf, "profile": profile, "state": "queued",
                              "free_after": free_after, "attempt": 0, "actual": None}
            if priority:
                self.pending.appendleft(jid)
            else:
                self.pending.append(jid)
        return jid

    def known(self, jid):
        with self.lock:
            return jid in self.jobs

    def actual_id(self, jid):
        with self.lock:
            return self.jobs.get(jid, {}).get("actual") if jid in self.jobs else jid

    def worker_url(self, jid):
        with self.lock:
            worker = self.jobs.get(jid, {}).get("worker")
            return self.urls[worker] if worker in (0, 1) else self.urls[0]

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
                if (self.preparation is not None and self.preparation["jid"] == jid
                        and self.preparation.get("cancel") is not None):
                    self.preparation["cancel"].set()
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
        had_secondary = self.proc is not None or self.ready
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
        self.secondary_warm_profiles.clear()
        self.secondary_model_files = None
        if had_secondary and self.unmonitor_worker is not None:
            try:
                self.unmonitor_worker(self.urls[1])
            except Exception:
                pass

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
            if not error and key and not job["parallel"] and not self.proc and job["samples"] >= 2:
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
        cancel = threading.Event()
        state = {"jid": jid, "error": None, "cancelled": False, "cancel": cancel, "done": threading.Event()}
        graph = self.jobs[jid]["wf"]

        def work():
            try:
                if getattr(self.model_cache, "supports_job_cancel", False):
                    self.model_cache.prepare(graph, cancel_event=cancel)
                else:
                    self.model_cache.prepare(graph)
            except Exception as exc:
                if cancel.is_set() and type(exc).__name__ == "PreparationCancelled":
                    state["cancelled"] = True
                else:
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
                    elif not prep["cancelled"]:
                        self.prepared_jid = jid
            if self.wave and not self.active:
                wave = self.wave
                wave_keys = tuple(wave.get("keys") or ([wave["key"]] if wave.get("key") else []))
                # Do not permanently block on the first cold-start wave that pays
                # secondary process launch and initial weight loading overhead.
                if not wave["ok"]:
                    self.blocked.update(wave_keys)
                elif wave.get("cold"):
                    self.secondary_warm_profiles.update(wave_keys)
                elif wave["baseline"] / max(.1, now - wave["started"]) < 1.08:
                    self.blocked.update(wave_keys)
                else:
                    self.secondary_warm_profiles.update(wave_keys)
                self.wave = None
            if self.wave:
                self.reason = "parallel"
                return
            if not self.pending:
                if not self.active:
                    if self.idle_since is None:
                        self.idle_since = now
                    if now - self.idle_since >= self.idle_retire_seconds:
                        self.retire_secondary()
                else:
                    self.idle_since = None
                self.reason = "idle" if not self.active else "serial"
                return
            self.idle_since = None
            if not self.active:
                # Keep a warm secondary across compatible same-weight batches; retire for exclusive or incompatible switches.
                next_job = self.jobs[self.pending[0]]
                incompatible_weights = False
                if (self.ready and self.secondary_model_files is not None
                        and self.model_cache is not None and hasattr(self.model_cache, "required")):
                    incompatible_weights = not (self.model_cache.required(next_job["wf"]) <= self.secondary_model_files)
                if (next_job["profile"] is None or next_job.get("force_serial")
                        or incompatible_weights
                        or (self.ready and self.secondary_model_files is None
                            and next_job["profile"] not in self.secondary_warm_profiles)):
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
            cand_key = candidate["profile"]
            profile = self.profiles.get(key)
            cand_profile = self.profiles.get(cand_key)
            # A second worker can only use the already prepared paths.
            # Never modify a model link or evict a cache while a job is active.
            run_req = self.model_cache.required(running["wf"]) if self.model_cache is not None else None
            if self.model_cache is not None and not (
                    self.model_cache.required(candidate["wf"]) <= run_req):
                self.reason = "serial_model_switch"
                return
            if not key or not cand_key or running.get("force_serial") or candidate.get("force_serial") or self.start_failed:
                self.reason = "serial_safe"
                return
            if key in self.blocked or cand_key in self.blocked:
                self.reason = "serial_blocked"
                return
            if not profile or not cand_profile:
                self.reason = "learning_serial"
                return
            if running["samples"] < 3:
                self.reason = "serial_safe"
                return
            reason = overlap_reason(profile, self.sample, self.utilization,
                                    max_util=self.max_util, other_profile=cand_profile)
            if reason is not None:
                self.reason = reason
                return
            if not self.ready:
                # Launch secondary for long jobs or batches with enough queued compatible work to amortize startup.
                queued_compat_work = 0.0
                for qid in self.pending:
                    qj = self.jobs[qid]
                    qp = self.profiles.get(qj["profile"])
                    if not qp or qj["profile"] in self.blocked or qj.get("force_serial"):
                        continue
                    if self.model_cache is not None and not (self.model_cache.required(qj["wf"]) <= run_req):
                        continue
                    queued_compat_work += qp["seconds"]
                long_job = profile["seconds"] >= 25 and now - running["started"] < profile["seconds"] * .5
                if long_job or queued_compat_work >= 25:
                    self.secondary_model_files = set(run_req) if run_req is not None else None
                    self.launch_secondary()
                else:
                    self.reason = "serial_safe"
                return
            # Recheck fresh measurements after process startup, before allocating model weights.
            reason = overlap_reason(profile, self.sample, self.utilization,
                                    max_util=self.max_util, other_profile=cand_profile)
            if reason is not None:
                self.reason = reason
                return
            second = self.pending.popleft()
            self.dispatch(1, second, now)
            if 1 not in self.active:
                self.blocked.add(cand_key)
                return
            if run_req is not None:
                self.secondary_model_files = set(run_req)
            running["parallel"] = self.jobs[second]["parallel"] = True
            self.wave = {"ids": (running["id"], second), "key": key, "keys": (key, cand_key), "ok": True,
                         "cold": (key not in self.secondary_warm_profiles
                                  or cand_key not in self.secondary_warm_profiles),
                         "baseline": profile["seconds"] + cand_profile["seconds"],
                         "started": running["started"]}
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
