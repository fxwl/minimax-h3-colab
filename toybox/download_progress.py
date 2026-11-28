"""Thread-safe byte progress for the Colab model downloader.

Only count reconstruction / HTTP payload callbacks, never a preallocated
file's apparent size or compressed Xet network bytes as completed weights.
"""
import json
import threading
import time
import sys


class DownloadProgress:
    prefix = "@@H3_PROGRESS@@"

    def __init__(self, plan, enabled=True):
        self.enabled = enabled
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.start = time.monotonic()
        self.rows = {}
        self.thread = None
        self.last_sample = {}
        self.resource_state = {}
        for _, _, _, path, size, _ in plan:
            cached = path.is_file() and path.stat().st_size == size
            self.rows[path.name] = {"name": path.name, "size": size,
                                    "done": size if cached else 0,
                                    "archive": size if cached else 0,
                                    "stage": "cached" if cached else "queued"}
        self.initial = sum(r["archive"] for r in self.rows.values())
        self.last_emit = self.start
        self.last_done = {k: (v["done"], v["archive"]) for k, v in self.rows.items()}

    def change(self, name, stage=None, done=None, archive=None):
        with self.lock:
            r = self.rows[name]
            if stage is not None:
                r["stage"] = stage
            if done is not None and (stage is not None or r["stage"] not in ("cached", "complete")):
                r["done"] = min(r["size"], max(0, int(done)))
            if archive is not None:
                r["archive"] = min(r["size"], max(0, int(archive)))

    def resources(self, **snapshot):
        with self.lock:
            self.resource_state.update(snapshot)

    def bar_class(self, name):
        from tqdm import tqdm
        import io
        owner = self

        class ModelBar(tqdm):
            def __init__(self, *args, **kwargs):
                self.model_ready = False
                kwargs["disable"] = False
                kwargs["file"] = io.StringIO()
                super().__init__(*args, **kwargs)
                self.model_ready = True
                self.publish()

            def display(self, *args, **kwargs):
                # Notebook renders a single live panel, not terminal control codes.
                return True

            def publish(self):
                if self.model_ready:
                    owner.change(name, done=self.n)

            def update(self, n=1):
                result = super().update(n)
                self.publish()
                return result

            def update_transfer(self, n):
                # Xet's compressed network bytes are not reconstructed model bytes.
                pass

            def set_transfer_postfix_str(self, *args, **kwargs):
                pass

            def close(self):
                if getattr(self, "model_ready", False):
                    self.publish()
                super().close()

        return ModelBar

    def emit(self):
        if not self.enabled:
            return
        with self.lock:
            now = time.monotonic()
            dt = max(.001, now-self.last_emit)
            rows = []
            for key, row in self.rows.items():
                r = dict(row)
                prev = self.last_done[key]
                idx = 1 if r["stage"] == "archiving" else 0
                value = r["archive"] if idx else r["done"]
                rate = max(0, value-prev[idx])/dt
                # Use a little smoothing, reset when the stage changes.
                old_stage, old_rate = self.last_sample.get(key, (None, 0))
                if old_stage == r["stage"] and rate > 0 and old_rate > 0:
                    rate = .6*rate + .4*old_rate
                if r["stage"] not in ("downloading", "archiving"):
                    rate = 0
                r["rate"] = round(rate)
                r["eta"] = round((r["size"]-value)/rate) if rate > 0 else None
                self.last_sample[key] = (r["stage"], rate)
                self.last_done[key] = (r["done"], r["archive"])
                rows.append(r)
            self.last_emit = now
            total = sum(r["size"] for r in rows)
            stored = sum(r["size"] for r in rows if r["stage"] in ("cached", "complete"))
            prepared = sum(r["done"] for r in rows)
            payload = {"total": total, "stored": stored, "prepared": prepared,
                       "count": len(rows),
                       "completed": sum(r["stage"] in ("cached", "complete") for r in rows),
                       "elapsed": round(now-self.start), "rows": rows,
                       "resources": dict(self.resource_state)}
            sys.stdout.write(self.prefix + json.dumps(payload, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    def start_reporter(self):
        if not self.enabled:
            return
        self.emit()
        def loop():
            while not self.stop_event.wait(2):
                self.emit()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        self.emit()
