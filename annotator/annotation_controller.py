"""Project-scoped annotation state and loopback tools; no desktop input hooks."""

from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import threading
import time
import uuid

from .annotation_project import (
    AnnotationError,
    Project,
    decode_labels,
    digest,
    encode_labels,
    number,
    unlinked,
    validate_instance,
)


MAX_DELEGATED_MINUTES = 24 * 60


def atomic_write(path, data):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def label_bytes(path):
    path = unlinked(path)
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
        raise AnnotationError("Label is not a bounded regular file")
    return path.read_bytes()


def default_run_directory(project):
    """Keep new annotation runs visible beside the selected project file."""
    ident = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:12]
    return unlinked(project.path.parent / "qwarf-annotation" / "runs" / ident)


def reset_project_labels(project, backup):
    """Verify a complete byte backup before clearing this project's frame labels.

    Only matching frame-stem .txt files are touched. A failed clear attempts an
    exclusive restore; concurrent changes are never overwritten during recovery.
    """
    project.check()
    backup = unlinked(backup)
    backup.mkdir(parents=True, exist_ok=False)
    copies = backup / "labels"
    copies.mkdir()
    manifest = dict(
        schema_version=1, project=str(project.path), project_sha256=project.sha256,
        label_directory=str(project.labels), status="backing_up", files=[],
    )
    receipt = backup / "manifest.json"
    removed = []

    def record():
        atomic_write(receipt, json.dumps(manifest, indent=2).encode("utf-8"))

    def exclusive_write(path, raw):
        with path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())

    try:
        for frame in project.frames:
            name = frame.stem + ".txt"
            raw = label_bytes(project.labels / name)
            if raw is None:
                continue
            exclusive_write(copies / name, raw)
            manifest["files"].append(dict(name=name, sha256=digest(raw), bytes=len(raw)))
        # Validate every saved copy and every original before clearing any file.
        for item in manifest["files"]:
            for path in (copies / item["name"], project.labels / item["name"]):
                raw = label_bytes(path)
                if raw is None or digest(raw) != item["sha256"]:
                    raise AnnotationError("Label changed or backup verification failed: " + str(path))
        project.check()
        manifest["status"] = "backup_verified"
        record()
        for item in manifest["files"]:
            path = unlinked(project.labels / item["name"])
            raw = label_bytes(path)
            if raw is None or digest(raw) != item["sha256"]:
                raise AnnotationError("Label changed during reset: " + str(path))
            path.unlink()
            removed.append(item)
        # A newly created label must not make a supposedly fresh run nonempty.
        if any(label_bytes(project.labels / (frame.stem + ".txt")) is not None
               for frame in project.frames):
            raise AnnotationError("Labels were created during reset; close other annotation writers")
        manifest["status"] = "reset_complete"
        record()
    except Exception as exc:
        recovery_errors = []
        for item in removed:
            try:
                path = unlinked(project.labels / item["name"])
                raw = label_bytes(copies / item["name"])
                if raw is None or digest(raw) != item["sha256"]:
                    raise AnnotationError("Recovery copy failed verification")
                exclusive_write(path, raw)
            except Exception as recovery:
                recovery_errors.append(dict(name=item["name"], error=str(recovery)))
        manifest.update(status="reset_failed", error=str(exc), recovery_errors=recovery_errors)
        record()
        raise AnnotationError(f"Reset failed; inspect backup {backup}: {exc}") from exc
    return backup


@dataclass
class Frame:
    name: str
    size: tuple[int, int]
    image_hash: str
    target_hash: str | None
    instances: list
    revision: int = 0
    dirty: bool = False
    approved_revision: int = -1


class Controller:
    def __init__(self, project: Project, run: Path, *, write_project_labels=False,
                 reset_labels=False, initial_frame=None, read_project_labels=True):
        self.project = project
        self.run = unlinked(run)
        self.run.mkdir(parents=True, exist_ok=False)
        self.output = project.labels if write_project_labels else self.run / "labels"
        self.output = unlinked(self.output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.write_project_labels = write_project_labels
        self.read_project_labels = read_project_labels
        self.lock = threading.RLock()
        self.frames = {}
        frame_name = getattr(project, "frame_name", lambda p: p.name)
        self.current = initial_frame or frame_name(project.frames[0])
        self.paths = {frame_name(p): p for p in project.frames}
        self.views = {}
        self.revision_undo = {}
        self.active = True
        self.cancel_generation = 0
        self.terminated = False
        self.delegated_until = 0.0
        self.actions_left = 0
        self.saved_count = 0
        self.feedback = ""
        self.operator_sequence = 0
        self.notice = "Supervised: proposals are active; the operator approves saves."
        self.started = time.monotonic()
        self.batch = None
        self.frame_progress = {}
        self.maximum_animals = None
        self.reset_backup = None
        snapshot = json.loads(project.path.read_text(encoding="utf-8-sig"))
        if isinstance(snapshot.get("model"), dict):
            snapshot["model"].pop("api_key", None)
        (self.run / "project-snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        self.log("created", dict(schema=project.schema(), output=str(self.output)))
        if reset_labels:
            self.reset_backup = reset_project_labels(project, self.run / "reset-backup")
            self.log("project_labels_reset", dict(backup=str(self.reset_backup)))
        self.open_frame(self.current)

    def log(self, event, data):
        if event == "model_response" and self.batch and self.batch["running"]:
            self.batch["model_seconds"] += float(data.get("seconds", 0))
        with (self.run / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(dict(time=time.time(), event=event, **data), allow_nan=False) + "\n"
            )

    def notify(self, message):
        self.feedback = message
        self.operator_sequence += 1
        self.log("operator_feedback", dict(sequence=self.operator_sequence, message=message))

    def image(self):
        from PIL import Image

        path = unlinked(self.paths[self.current])
        raw = path.read_bytes()
        frame = self.frames.get(self.current)
        if frame and digest(raw) != frame.image_hash:
            raise AnnotationError(
                "Image changed on disk. Reopen controller; coordinates cannot be reused"
            )
        # IntegraPose uses the file pixel grid. Do not silently apply EXIF rotation.
        with Image.open(BytesIO(raw)) as source:
            if source.getexif().get(274, 1) != 1:
                raise AnnotationError(
                    "EXIF-oriented images need an explicitly normalized working copy"
                )
            return source.convert("RGB"), digest(raw)

    @property
    def frame(self):
        return self.frames[self.current]

    def target(self, name):
        return unlinked(self.output / (Path(name).stem + ".txt"))

    def open_frame(self, name):
        timer = getattr(self, 'human_timer', None)
        if timer is not None:
            timer.update()
        if name not in self.paths:
            raise AnnotationError(
                "Select a frame name from frames; arbitrary paths are not allowed"
            )
        self.project.check()
        previous = self.current
        self.current = name
        try:
            picture, sha = self.image()
            if name not in self.frames:
                target = label_bytes(self.target(name))
                existing = target
                if existing is None and self.read_project_labels:
                    existing = label_bytes(self.project.labels / (Path(name).stem + ".txt"))
                annotations = (
                    decode_labels(existing, self.project, picture.size) if existing else []
                )
                self.frames[name] = Frame(
                    name,
                    picture.size,
                    sha,
                    digest(target) if target is not None else None,
                    annotations,
                )
            self.views.clear()
            self.log("open_frame", dict(frame=name))
        except Exception:
            self.current = previous
            raise
        if timer is not None:
            timer.update()
        return self.status()

    def status(self):
        frame = self.frame
        return dict(
            schema=self.project.schema(),
            frame=self.current,
            size=frame.size,
            revision=frame.revision,
            instances=deepcopy(frame.instances),
            dirty=frame.dirty,
            active=self.active,
            terminated=self.terminated,
            save_mode="delegated"
            if time.monotonic() < self.delegated_until and self.actions_left > 0
            else "supervised",
            seconds_remaining=max(0, self.delegated_until - time.monotonic()),
            actions_remaining=self.actions_left,
            output_directory=str(self.output),
            run_directory=str(self.run),
            reset_backup=str(self.reset_backup) if self.reset_backup else None,
            writes_project_labels=self.write_project_labels,
            saved_count=self.saved_count,
            elapsed_seconds=time.monotonic() - self.started,
            batch=self.batch_status(),
            animal_progress=deepcopy(self.frame_progress.get(self.current, {})),
            feedback=self.feedback,
            operator_sequence=self.operator_sequence,
            notice=self.notice,
        )

    def batch_status(self):
        if self.batch is None:
            return None
        result = deepcopy(self.batch)
        if result["running"]:
            result["elapsed_seconds"] = time.monotonic() - result["started_monotonic"]
        return result

    def observe(self, crop=None, overlay=False, *, native_pointing=False):
        from PIL import Image, ImageDraw

        picture, _ = self.image()
        w, h = picture.size
        rect = [0, 0, w, h] if crop is None else crop
        if not isinstance(rect, list) or len(rect) != 4 or any(type(v) is not int for v in rect):
            raise AnnotationError(
                "crop is [left, top, width, height] in source image integer pixels"
            )
        x, y, cw, ch = rect
        if x < 0 or y < 0 or cw < 1 or ch < 1 or x + cw > w or y + ch > h:
            raise AnnotationError("Crop must lie inside the source frame")
        if overlay:
            draw = ImageDraw.Draw(picture)
            for ann in self.frame.instances:
                draw.rectangle(ann["bbox"], outline="#e09000", width=1)
                for p in ann["points"]:
                    if p["x"] is not None:
                        px, py = p["x"], p["y"]
                        draw.line((px - 3, py, px + 3, py), fill="#00aaff", width=1)
                        draw.line((px, py - 3, px, py + 3), fill="#00aaff", width=1)
        picture = picture.crop((x, y, x + cw, y + ch))
        # Enlarge small crops for visual inspection. Normalized coordinates always
        # refer to this entire returned image, without headers or letterboxing.
        longest = max(cw, ch)
        if native_pointing:
            # Match the original Pose Lab's small-crop input size while bounding large requests.
            minimum = 512 if rect != [0, 0, w, h] else longest
            scale = min(max(1, minimum / longest), 1280 / longest)
        else:
            scale = min(3.0, 1280 / longest)
        returned_size = (max(1, round(cw * scale)), max(1, round(ch * scale)))
        resampling = None
        if returned_size != picture.size:
            picture = picture.resize(returned_size, Image.Resampling.BICUBIC)
            resampling = "bicubic"
        ident = uuid.uuid4().hex
        self.views[ident] = dict(frame=self.current, revision=self.frame.revision, crop=rect)
        while len(self.views) > 8:
            self.views.pop(next(iter(self.views)))
        stream = BytesIO()
        picture.save(stream, format="PNG")
        raw = stream.getvalue()
        (self.run / f"view-{ident}.png").write_bytes(raw)
        result = dict(
            view_id=ident,
            frame=self.current,
            revision=self.frame.revision,
            crop=rect,
            returned_size=picture.size,
            source_size=[w, h],
            resampling=resampling,
            overlay=overlay,
            coordinate_space="normalized_1000",
            instruction="Normalize over this entire image. Origin is upper left, x increases right and y increases down.",
        )
        self.log("observe", result)
        return dict(**result, image=base64.b64encode(raw).decode("ascii"))

    def check_revision(self, revision):
        if type(revision) is not int or revision != self.frame.revision:
            raise AnnotationError(
                "Frame was edited. Read status and observe before revising; controller remains active"
            )

    def changed(self, event):
        if event not in ("landmark_revision", "undo_revision", "model_prediction_applied"):
            self.revision_undo.pop(self.current, None)
        self.frame.revision += 1
        self.frame.dirty = True
        self.frame.approved_revision = -1
        self.views.clear()
        self.log(
            event,
            dict(frame=self.current, revision=self.frame.revision, instances=self.frame.instances),
        )

    def convert_proposal(self, view_id, instance, revision):
        self.check_revision(revision)
        view = self.views.get(view_id)
        if not view or view["frame"] != self.current or view["revision"] != revision:
            raise AnnotationError(
                "Unknown/changed view. Observe this frame again; no time-based expiry"
            )
        x, y, w, h = view["crop"]
        size = self.frame.size

        def xy(px, py):
            return [
                min(size[0] - 1, x + number(px, 0, 1000) * w / 1000),
                min(size[1] - 1, y + number(py, 0, 1000) * h / 1000),
            ]

        box = instance.get("bbox")
        if not isinstance(box, list) or len(box) != 4:
            raise AnnotationError("Provide bbox [left,top,right,bottom] in normalized_1000")
        converted = dict(instance, bbox=xy(*box[:2]) + xy(*box[2:]), points=[])
        for p in instance.get("points", []):
            if p.get("visibility") == 0:
                px, py = p.get("x"), p.get("y")
            else:
                px, py = xy(p.get("x"), p.get("y"))
            converted["points"].append(dict(p, x=px, y=py))
        return validate_instance(converted, self.project, size)

    def propose(self, view_id, instance, revision):
        checked = self.convert_proposal(view_id, instance, revision)
        ident = checked.get("id")
        if ident is None:
            checked["id"] = uuid.uuid4().hex[:12]
            if len(self.frame.instances) >= (self.maximum_animals or 256):
                raise AnnotationError("Frame instance limit reached")
            self.frame.instances.append(checked)
        else:
            matches = [i for i, a in enumerate(self.frame.instances) if a["id"] == ident]
            if len(matches) != 1:
                raise AnnotationError(
                    "To revise, supply an existing instance id; omit id for a new animal"
                )
            self.frame.instances[matches[0]] = checked
        self.changed("proposal")
        return self.status()

    def use_prediction(self, prediction):
        if prediction["frame"] != self.current or prediction["image_sha256"] != self.image()[1]:
            raise AnnotationError("This prediction belongs to another image or the source file changed.")
        self.project.check()
        previous = deepcopy(self.frame.instances)
        self.frame.instances = [dict(validate_instance(item, self.project, self.frame.size), id=uuid.uuid4().hex[:12])
                                for item in prediction["instances"]]
        stack = self.revision_undo.setdefault(self.current, [])
        stack.append(previous)
        if len(stack) > 20:
            stack.pop(0)
        self.changed("model_prediction_applied")
        self.log("prediction_selected", {key: prediction[key] for key in ("slot", "model", "inference_id", "frame", "image_sha256")})

    def revise_points(self, view_id, revision, ident, points, allowed_names):
        self.check_revision(revision)
        self.project.check()
        self.image()
        if not self.active or self.terminated:
            raise AnnotationError("Operator stopped controller actions")
        view = self.views.get(view_id)
        if not view or view["frame"] != self.current or view["revision"] != revision:
            raise AnnotationError("Revision view changed; observe again")
        names = list(allowed_names)
        if (
            not names
            or len(set(names)) != len(names)
            or any(name not in self.project.keypoints for name in names)
            or not isinstance(points, list)
            or any(not isinstance(p, dict) for p in points)
            or [p.get("name") for p in points] != names
        ):
            raise AnnotationError(
                "Revision must contain exactly the selected landmarks in project order"
            )
        item = next((a for a in self.frame.instances if a["id"] == ident), None)
        if item is None:
            raise AnnotationError("Selected animal no longer exists")
        x, y, w, h = view["crop"]
        updated = deepcopy(item)
        for p in points:
            q = dict(p)
            if p.get("visibility") != 0:
                q["x"] = min(self.frame.size[0] - 1, x + number(p.get("x"), 0, 1000) * w / 1000)
                q["y"] = min(self.frame.size[1] - 1, y + number(p.get("y"), 0, 1000) * h / 1000)
            updated["points"][self.project.keypoints.index(p["name"])] = q
        checked = validate_instance(updated, self.project, self.frame.size)
        previous = deepcopy(self.frame.instances)
        self.frame.instances[self.frame.instances.index(item)] = checked
        stack = self.revision_undo.setdefault(self.current, [])
        stack.append(previous)
        if len(stack) > 20:
            stack.pop(0)
        self.changed("landmark_revision")

    def undo_revision(self):
        stack = self.revision_undo.get(self.current, [])
        if not stack:
            raise AnnotationError("No model landmark revision to undo in this draft")
        self.frame.instances = stack.pop()
        self.cancel_generation += 1
        self.changed("undo_revision")
        self.notice = "Undid the last model landmark revision. Label files are unchanged."

    def operator_edit(self, ident, point_index, x, y, visibility):
        item = next(a for a in self.frame.instances if a["id"] == ident)
        updated = deepcopy(item)
        updated["points"][point_index].update(x=x, y=y, visibility=visibility)
        checked = validate_instance(updated, self.project, self.frame.size)
        self.frame.instances[self.frame.instances.index(item)] = checked
        self.changed("operator_edit")

    def save(self, revision, *, operator=False):
        self.check_revision(revision)
        self.project.check()
        self.image()  # Confirm that the image still defines this coordinate grid.
        delegated = (
            self.active and time.monotonic() < self.delegated_until and self.actions_left > 0
        )
        if not operator and not delegated:
            self.notice = "Agent requested save. Inspect all instances, then click Approve & save."
            return dict(executed=False, awaiting_review=True, **self.status())
        if not self.frame.instances:
            raise AnnotationError(
                "Empty-label exports are disabled in this trial; no existing label will be cleared"
            )
        if self.maximum_animals is not None and len(self.frame.instances) > self.maximum_animals:
            raise AnnotationError(
                "Animal count exceeds the configured maximum; review before saving"
            )
        progress = self.frame_progress.get(self.current)
        if (
            not operator
            and progress
            and progress.get("annotated", 0) != progress.get("detected", 0)
        ):
            raise AnnotationError("Not every detected animal has landmarks; partial draft retained")
        if label_bytes(self.target(self.current)) is not None:
            if self.write_project_labels and not operator:
                raise AnnotationError(
                    "Existing project labels require explicit operator approval to replace"
                )
        payload = encode_labels(self.frame.instances, self.project, self.frame.size)
        target = self.target(self.current)
        before = label_bytes(target)
        if (digest(before) if before is not None else None) != self.frame.target_hash:
            raise AnnotationError(
                "Output label changed outside this session. Reopen to merge; no overwrite occurred"
            )
        if before is not None:
            backup = self.run / ("backup-" + uuid.uuid4().hex + "-" + target.name)
            backup.write_bytes(before)
            self.log("backup", dict(path=str(backup), sha256=digest(before)))
        # Exclusive creation catches another writer creating a previously absent file.
        if before is None:
            with target.open("xb") as stream:
                stream.write(payload)
        else:
            atomic_write(target, payload)
        self.frame.target_hash = digest(payload)
        self.frame.dirty = False
        self.frame.approved_revision = revision if operator else -1
        self.saved_count += 1
        self.notice = "Saved " + str(target)
        self.log(
            "saved",
            dict(
                frame=self.current,
                revision=revision,
                path=str(target),
                sha256=digest(payload),
                operator_approved=operator,
                instances=self.frame.instances,
            ),
        )
        if operator:
            self.notify(
                "Operator approved and saved "
                + self.current
                + ". Continue only the unfinished authorized task."
            )
        return dict(executed=True, path=str(target), operator_approved=operator, **self.status())

    def delegate(self, minutes, actions):
        duration = number(minutes, 1, MAX_DELEGATED_MINUTES) * 60
        if type(actions) is not int or not 1 <= actions <= 10000:
            raise AnnotationError("Action budget must be 1..10000")
        self.active = True
        self.delegated_until = time.monotonic() + duration
        self.actions_left = actions
        self.notify(
            "Operator enabled delegated saves within the current task and displayed time/action limits."
        )

    def dispatch(self, request):
        with self.lock:
            op = request.get("op")
            if op == "status":
                return self.status()
            if self.terminated or not self.active:
                raise AnnotationError(
                    "Operator stopped controller actions; status remains available"
                )
            self.project.check()
            if op == "frames":
                start = request.get("start", 0)
                if type(start) is not int or start < 0:
                    raise AnnotationError("start must be a nonnegative integer")
                return dict(total=len(self.paths), frames=list(self.paths)[start : start + 100])
            if op == "observe":
                return self.observe(request.get("crop"), request.get("overlay", False))
            if op == "open_frame":
                return self.open_frame(request.get("frame"))
            if op == "propose_instance":
                result = self.propose(
                    request.get("view_id"), request.get("instance", {}), request.get("revision")
                )
            elif op == "save":
                result = self.save(request.get("revision"))
            elif op == "request_review":
                self.notice = str(request.get("note", "Inspect the current proposals."))[:2000]
                self.log("review_requested", dict(frame=self.current, note=self.notice))
                return dict(awaiting_review=True, **self.status())
            else:
                raise AnnotationError(
                    "Unknown operation; use status, frames, open_frame, observe, propose_instance, request_review or save"
                )
            if self.actions_left > 0 and not result.get("awaiting_review"):
                self.actions_left -= 1
                result.update(actions_remaining=self.actions_left)
            return result


def make_server(controller):
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            if self.path != "/call" or not secrets.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + token
            ):
                self.send_error(403)
                return
            # This API is for an explicit Qwarf connection, not web pages.
            if self.headers.get("Origin"):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 256 * 1024:
                    raise AnnotationError("Request size limit exceeded")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise AnnotationError("Expected a request object")
                result = controller.dispatch(request)
                body = dict(ok=True, result=result)
            except Exception as exc:
                body = dict(
                    ok=False,
                    executed=False,
                    error=str(exc),
                    next_step="Read status, correct arguments or obtain a current view. Errors do not pause the controller. Do not blindly repeat saves after transport errors.",
                )
            payload = json.dumps(body, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    return server, dict(
        schema_version=1,
        kind="qwarf-annotation-controller",
        port=server.server_port,
        token=token,
        project=str(controller.project.path),
        run=str(controller.run),
    )
