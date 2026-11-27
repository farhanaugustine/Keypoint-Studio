"""Standalone annotation project: a small annotator.json config + YOLO pose codec.

The codec, path guards and validation are Qwarf's, copied unchanged. Only the project
loader differs: an annotator.json config (image folder, label folder, keypoint
names, classes, optional model endpoint) replaces the IntegraPose project JSON.
No IntegraPose imports, model imports, GUI access or writes on import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import stat


class AnnotationError(ValueError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unlinked(path):
    """Reject symlinks/junctions before resolving a controller-managed path."""
    path = Path(path).absolute()
    for part in [path, *path.parents]:
        try:
            linked = part.is_symlink() or (
                part.exists()
                and getattr(part.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            )
        except OSError:
            # Some Windows known folders refuse metadata reads for ordinary processes.
            # An unreadable ancestor cannot be inspected, but it must not block a
            # legitimate project either; the project path itself is checked first.
            continue
        if linked:
            raise AnnotationError(f"Linked paths are unsupported: {part}")
    return path.resolve()


def number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise AnnotationError(f"Expected a finite coordinate between {low} and {high}")
    return float(value)


CONFIG_NAME = "annotator.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _names(value):
    """Accept a list of landmark names or a comma-separated string."""
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, list):
        items = value
    else:
        raise AnnotationError("keypoint_names must be a list or a comma-separated string")
    names = tuple(str(name).strip() for name in items)
    if not 1 <= len(names) <= 256 or any(not name for name in names):
        raise AnnotationError("Project needs 1..256 nonempty keypoint names")
    if len(set(names)) != len(names):
        raise AnnotationError("Keypoint names must be unique")
    return names


def _classes(value):
    """Accept {id: name}, [name, ...], [{id, name}, ...] or a comma-separated string."""
    if isinstance(value, str):
        value = [part for part in value.split(",") if part.strip()]
    if not isinstance(value, (list, dict)) or not value:
        raise AnnotationError("classes must be a nonempty object, list or comma-separated string")
    items = (
        list(value.items())
        if isinstance(value, dict)
        else [
            (item.get("id"), item.get("name")) if isinstance(item, dict) else (None, item)
            for item in value
        ]
    )
    classes = {}
    for ident, name in items:
        if isinstance(ident, str) and ident.strip().isdigit():
            ident = int(ident.strip())
        if ident is None:
            ident = len(classes)
        if type(ident) is not int or ident < 0 or ident in classes:
            raise AnnotationError("Invalid or duplicate class ID: " + repr(ident))
        if not isinstance(name, str) or not name.strip():
            raise AnnotationError("Every class needs a nonempty name")
        classes[ident] = name.strip()
    return classes


@dataclass
class ModelSettings:
    """Where the GUI sends frame images. Left empty, the annotator is manual-only."""

    endpoint: str = ""
    model: str = ""
    api_key: str = ""
    api_key_env: str = ""
    max_tokens: int = 768
    structured_output: bool = True
    timeout: int = 300
    adapter: str = "json"
    qwen_thinking: str = "off"

    def __post_init__(self):
        if self.qwen_thinking not in ("off", "low"):
            raise AnnotationError("Qwen thinking must be Off or Low.")
        if self.qwen_thinking == "low" and self.adapter != "json":
            raise AnnotationError("Low thinking requires the Qwen JSON adapter.")

    def resolved_api_key(self):
        import os

        return self.api_key or (os.environ.get(self.api_key_env, "") if self.api_key_env else "")


def write_config(path, config):
    path = Path(path).absolute()
    if path.exists():
        raise AnnotationError(f"Refusing to overwrite an existing config: {path} (use --force)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


@dataclass(frozen=True)
class Project:
    """A folder of images plus the landmark/class schema, described by annotator.json."""

    path: Path
    sha256: str
    images: Path
    labels: Path
    keypoints: tuple
    classes: dict
    frames: tuple
    name: str = ""
    max_animals: int | None = None
    instructions: str = ""
    recursive: bool = False
    model: ModelSettings = field(default_factory=ModelSettings)

    @classmethod
    def load(cls, filename):
        """Load annotator.json, or the config inside/next to a project folder."""
        path = unlinked(filename)
        if path.is_dir():
            candidate = path / CONFIG_NAME
            if not candidate.is_file():
                matches = sorted(
                    item for item in path.iterdir()
                    if item.is_file() and item.name.endswith(".annotator.json")
                )
                if len(matches) != 1:
                    raise AnnotationError(
                        f"No {CONFIG_NAME} in {path}. Create one with: python -m annotator init "
                        f"{path} --keypoints \"nose,left_ear,right_ear,tail_base\" --classes mouse"
                    )
                candidate = matches[0]
            path = candidate
        if not path.is_file():
            raise AnnotationError(f"Project config does not exist: {path}")
        if path.stat().st_size > 1024 * 1024:
            raise AnnotationError("Oversized project config")
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(data, dict):
            raise AnnotationError("Project config must be a JSON object")
        if data.get("schema_version", 1) != 1:
            raise AnnotationError(
                "Unsupported project config schema_version "
                + repr(data.get("schema_version"))
                + "; this annotator reads schema_version 1 (see python -m annotator init)"
            )
        if data.get("kind") not in (None, "qwarf.annotator.project"):
            raise AnnotationError(
                "Unexpected project config kind " + repr(data.get("kind"))
            )

        def directory(key, default=None):
            value = data.get(key, default)
            if not isinstance(value, str) or not value.strip():
                raise AnnotationError(f"Missing or empty project config.{key}")
            candidate = Path(value).expanduser()
            return unlinked(candidate if candidate.is_absolute() else path.parent / candidate)

        images = directory("image_dir")
        labels = directory("label_dir", "labels")
        if not images.is_dir():
            raise AnnotationError(f"Image directory does not exist: {images}")
        recursive = bool(data.get("recursive", False))
        image_file = data.get("image_file")
        if image_file is not None:
            if (not isinstance(image_file, str) or not image_file or Path(image_file).name != image_file
                    or Path(image_file).drive or image_file in (".", "..")):
                raise AnnotationError("image_file must name one file inside image_dir")
            listing = (images / image_file,)
        else:
            listing = images.rglob("*") if recursive else images.iterdir()
        frames = tuple(
            sorted(
                (
                    unlinked(item)
                    for item in listing
                    if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
                ),
                key=lambda item: str(item).lower(),
            )
        )
        if not frames:
            raise AnnotationError(f"No images found in {images}")
        if len({item.stem.lower() for item in frames}) != len(frames):
            raise AnnotationError(
                "Duplicate image stems would overwrite the same label; rename them or set "
                "recursive=false"
            )
        keypoints = _names(
            data.get("keypoint_names", "")
        )
        classes = _classes(
            data.get("classes", [])
        )
        maximum = data.get("max_animals")
        if maximum is not None and (type(maximum) is not int or not 1 <= maximum <= 32):
            raise AnnotationError("max_animals must be an integer between 1 and 32")
        settings = data.get("model") or {}
        if not isinstance(settings, dict):
            raise AnnotationError("Project config.model must be an object")
        max_tokens = settings.get("max_tokens", 768)
        if type(max_tokens) is not int or not 64 <= max_tokens <= 16384:
            raise AnnotationError("model.max_tokens must be an integer between 64 and 16384")
        structured = settings.get("structured_output", True)
        timeout = settings.get("timeout", 300)
        if type(structured) is not bool or type(timeout) is not int or not 1 <= timeout <= 3600:
            raise AnnotationError("model.structured_output must be boolean; timeout must be 1..3600 seconds")
        return cls(
            path,
            digest(raw),
            images,
            labels,
            keypoints,
            classes,
            frames,
            name=str(data.get("name") or path.parent.name),
            max_animals=maximum,
            instructions=str(data.get("instructions", "")),
            recursive=recursive,
            model=ModelSettings(
                endpoint=str(settings.get("endpoint", "")).strip(),
                model=str(settings.get("model", "")).strip(),
                api_key=str(settings.get("api_key", "")),
                api_key_env=str(settings.get("api_key_env", "")),
                max_tokens=max_tokens,
                structured_output=structured,
                timeout=timeout,
                adapter=str(settings.get("adapter", "json")),
                qwen_thinking=settings.get("qwen_thinking", "off"),
            ),
        )

    def check(self):
        if digest(unlinked(self.path).read_bytes()) != self.sha256:
            raise AnnotationError(
                "Project configuration changed. Reopen the annotator to reload it"
            )

    def schema(self):
        return dict(
            project=str(self.path),
            project_sha256=self.sha256,
            name=self.name,
            image_directory=str(self.images),
            project_label_directory=str(self.labels),
            keypoints=list(self.keypoints),
            classes=self.classes,
            visibility={
                "0": "unknown/unlabeled: null coordinates",
                "1": "occluded: estimated coordinates retained",
                "2": "visible",
            },
            label_format=f"class cx cy width height + {len(self.keypoints)} ordered x y visibility triplets",
        )


def validate_instance(instance, project, size):
    w, h = size
    if type(instance.get("class_id")) is not int or instance["class_id"] not in project.classes:
        raise AnnotationError("class_id must be an ID defined by the project")
    box = instance.get("bbox")
    if not isinstance(box, list) or len(box) != 4:
        raise AnnotationError("bbox must be [left, top, right, bottom]")
    x1, y1, x2, y2 = [number(v, 0, bound) for v, bound in zip(box, [w - 1, h - 1, w - 1, h - 1])]
    if x2 <= x1 or y2 <= y1:
        raise AnnotationError("Bounding box must have positive width and height")
    points = instance.get("points")
    if not isinstance(points, list) or [p.get("name") for p in points] != list(project.keypoints):
        raise AnnotationError("Supply every project keypoint exactly once, in project order")
    normalized = []
    for p in points:
        v = p.get("visibility")
        if type(v) is not int or v not in (0, 1, 2):
            raise AnnotationError("Visibility must be integer 0, 1 or 2")
        if v == 0:
            if p.get("x") is not None or p.get("y") is not None:
                raise AnnotationError("Unknown landmarks require null x and y")
            x = y = None
        else:
            x, y = number(p.get("x"), 0, w - 1), number(p.get("y"), 0, h - 1)
        normalized.append(dict(name=p["name"], x=x, y=y, visibility=v))
    return dict(
        id=instance.get("id"),
        class_id=instance["class_id"],
        bbox=[x1, y1, x2, y2],
        points=normalized,
    )


def encode_labels(instances, project, size):
    w, h = size
    lines = []
    for item in instances:
        ann = validate_instance(item, project, size)
        x1, y1, x2, y2 = ann["bbox"]
        values = [(x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h]
        for p in ann["points"]:
            values.extend(
                [0, 0, 0] if p["visibility"] == 0 else [p["x"] / w, p["y"] / h, p["visibility"]]
            )
        lines.append(str(ann["class_id"]) + " " + " ".join(f"{v:.8f}" for v in values))
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def decode_labels(raw, project, size):
    w, h = size
    instances = []
    for line in raw.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        vals = [float(s) for s in line.split()]
        if len(vals) != 5 + 3 * len(project.keypoints) or not all(math.isfinite(v) for v in vals):
            raise AnnotationError("Existing label has wrong keypoint count or invalid numbers")
        if not vals[0].is_integer():
            raise AnnotationError("Existing class ID is not an integer")
        cx, cy, bw, bh = [number(v, 0, 1) for v in vals[1:5]]
        # Eight-decimal serialization can shift a valid boundary by < 1e-4 pixels.
        box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
        for v, bound in zip(box, [w - 1, h - 1, w - 1, h - 1]):
            number(v, -1e-4, bound + 1e-4)
        box = [max(0, min(bound, v)) for v, bound in zip(box, [w - 1, h - 1, w - 1, h - 1])]
        points = []
        for i, name in enumerate(project.keypoints):
            x, y, v = vals[5 + 3 * i : 8 + 3 * i]
            if v not in (0, 1, 2):
                raise AnnotationError("Invalid label visibility")
            number(x, 0, 1)
            number(y, 0, 1)
            points.append(
                dict(
                    name=name,
                    x=None if v == 0 else min(w - 1, x * w),
                    y=None if v == 0 else min(h - 1, y * h),
                    visibility=int(v),
                )
            )
        instances.append(
            validate_instance(
                dict(
                    id=f"existing-{len(instances) + 1}",
                    class_id=int(vals[0]),
                    bbox=box,
                    points=points,
                ),
                project,
                size,
            )
        )
    return instances
