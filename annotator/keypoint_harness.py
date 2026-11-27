"""Independent prediction runs and per-image measurements for Keypoint Studio."""

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import platform
import shutil
import subprocess
from threading import Event, Lock, Thread
import time
import uuid

from .annotation_agent import annotate_frame
from .annotation_controller import Controller
from .model_factory import create_client
from . import RELEASE_VERSION, __version__


METRIC_FIELDS = (
    "inference_id", "frame", "image_sha256", "slot", "model", "adapter", "status", "error",
    "wall_seconds", "request_seconds", "requests", "instances", "prompt_tokens", "completion_tokens",
    "total_tokens", "completion_tokens_per_request_second", "server_generation_tokens_per_second", "generation_timing_method",
    "image_width", "image_height",
    "gpu_device_used_peak_mib", "gpu_used_total_peak_mib", "gpu_capacity_total_mib", "gpu_samples",
)


class GpuSampler:
    """Sample total device memory, including desktop and other resident processes."""

    def __init__(self):
        self.exe = shutil.which("nvidia-smi")
        self.samples = []
        self.stop = Event()
        self.lock = Lock()
        self.thread = None

    def __enter__(self):
        if self.exe:
            self.thread = Thread(target=self.poll, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.thread:
            self.thread.join()

    def poll(self):
        while not self.stop.is_set():
            try:
                result = subprocess.run([self.exe, "--query-gpu=uuid,name,driver_version,memory.used,memory.total",
                    "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=3,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                sample = [dict(uuid=ident.strip(), name=name.strip(), driver=driver.strip(),
                               used_mib=int(used), capacity_mib=int(capacity))
                          for ident, name, driver, used, capacity in csv.reader(result.stdout.splitlines())]
                if sample:
                    with self.lock:
                        self.samples.append((time.monotonic(), sample))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            self.stop.wait(1)

    def collect(self, start, end):
        with self.lock:
            elapsed = [(stamp - start, devices) for stamp, devices in self.samples if start <= stamp <= end]
            baseline = next((devices for stamp, devices in reversed(self.samples) if stamp < start), [])
            self.samples[:] = [sample for sample in self.samples if sample[0] >= end] or self.samples[-1:]
        return baseline, elapsed


def summarize_requests(records):
    def total(key):
        values = [(record.get("usage") or {}).get(key) for record in records]
        return sum(values) if values and all(type(value) is int and value >= 0 for value in values) else None

    elapsed = sum(record["seconds"] for record in records)
    completion = total("completion_tokens")
    timings = [record.get("server_timings") or {} for record in records]
    generation = method = None
    if timings and all(isinstance(row.get("predicted_ms"), (int, float)) and row["predicted_ms"] > 0
                       and type(row.get("predicted_n")) is int and row["predicted_n"] >= 0 for row in timings):
        generation = 1000 * sum(row["predicted_n"] for row in timings) / sum(row["predicted_ms"] for row in timings)
        methods = {row.get("generation_timing_method") or "server.predicted_ms" for row in timings}
        method = methods.pop() if len(methods) == 1 else "mixed server timings"
    return dict(request_seconds=elapsed if records else None, requests=len(records),
                prompt_tokens=total("prompt_tokens"), completion_tokens=completion, total_tokens=total("total_tokens"),
                completion_tokens_per_request_second=completion / elapsed if completion is not None and elapsed else None,
                server_generation_tokens_per_second=generation, generation_timing_method=method)


def run_predictions(project, root, settings, slot, frames, instructions, maximum, cancelled, publish, runtime_profile=None):
    """Run in a background thread. Each result remains independent of the editor's current frame."""
    run_id = uuid.uuid4().hex
    run = root / "predictions" / run_id
    run.mkdir(parents=True)
    config = asdict(settings)
    config.pop("api_key", None)
    (run / "run-config.json").write_text(json.dumps(dict(
        schema_version=1, app_version=RELEASE_VERSION, package_version=__version__, id=run_id,
        started_utc=datetime.now(timezone.utc).isoformat(),
        platform=platform.platform(), python=platform.python_version(), project_sha256=project.sha256,
        slot=slot, connection=config, managed_runtime=runtime_profile, frames=frames,
        instructions=instructions, max_instances=maximum, gpu_source="nvidia-smi sampled device-wide every 1 s",
    ), indent=2), encoding="utf-8")
    client = create_client(settings, project, native_task_prompt=True)
    publish("run", run)
    session = None
    terminal = "completed"
    completed = 0
    with GpuSampler() as gpu, (run / "metrics.csv").open("w", newline="", encoding="utf-8") as fp, \
            (run / "predictions.jsonl").open("w", encoding="utf-8") as outputs:
        writer = csv.DictWriter(fp, fieldnames=METRIC_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for index, frame in enumerate(frames, start=1):
            if cancelled():
                terminal = "stopped"
                break
            start = time.monotonic()
            responses = []
            entry = dict(inference_id=f"{run_id}:{index}", slot=slot, model=settings.model, adapter=settings.adapter,
                         frame=frame, status="completed", instances=[], error=None)
            publish("progress", (index, len(frames), frame))
            try:
                if session is None:
                    session = Controller(project, run / "trace", initial_frame=frame, read_project_labels=False)
                session.open_frame(frame)
                entry["image_sha256"] = session.frame.image_hash
                entry["image_width"], entry["image_height"] = session.frame.size
                entry.update(annotate_frame(session, client, expected_instances=maximum, instructions=instructions,
                                          preview_only=True, cancelled=cancelled, on_response=responses.append))
                if cancelled():
                    entry["status"] = "stopped"
            except Exception as exc:
                entry.update(status="stopped" if cancelled() else "error", error=str(exc))
            end = time.monotonic()
            baseline, samples = gpu.collect(start, end)
            entry.update(summarize_requests(responses), wall_seconds=end - start,
                         gpu_baseline=baseline, gpu_device_samples=samples, gpu_samples=len(samples),
                         gpu_device_used_peak_mib=max((gpu["used_mib"] for _, devices in samples for gpu in devices), default=None),
                         gpu_used_total_peak_mib=max((sum(gpu["used_mib"] for gpu in devices) for _, devices in samples), default=None),
                         gpu_capacity_total_mib=sum(gpu["capacity_mib"] for gpu in (samples[0][1] if samples else baseline)) or None)
            outputs.write(json.dumps(entry, allow_nan=False) + "\n")
            outputs.flush()
            writer.writerow(entry | {"instances": len(entry["instances"])})
            fp.flush()
            if entry["status"] != "stopped":
                publish("prediction", entry | {"responses": [
                    {key: response.get(key) for key in ("stage", "raw", "finish_reason", "prompt", "input_views")}
                    for response in responses
                ]})
            if entry["status"] != "completed":
                terminal = entry["status"]
                publish(terminal, (frame, entry["error"]))
                break
            completed += 1
            session.frames.clear()
            session.views.clear()
    (run / "run-result.json").write_text(json.dumps(dict(status=terminal, completed=completed, total=len(frames)), indent=2), encoding="utf-8")
    return terminal, completed, run
