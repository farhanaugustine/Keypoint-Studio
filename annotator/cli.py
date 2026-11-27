"""Command-line launcher for the standalone annotator.

No Qwarf process, no gateway environment variables and no IntegraPose project file.
One small JSON config (image folder, label folder, keypoint names, classes, optional
model endpoint) is all the GUI needs.

    python -m annotator init  ./frames --keypoints "nose,left_ear,right_ear,tail_base" --classes mouse
    python -m annotator models --endpoint http://127.0.0.1:8081
    python -m annotator gui    ./frames --model qwen2.5-vl-7b-instruct
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from . import STUDIO_TITLE
from .annotation_project import (
    CONFIG_NAME,
    AnnotationError,
    Project,
    decode_labels,
    write_config,
)

EXAMPLE_KEYPOINTS = "nose,left_ear,right_ear,tail_base"


def _classes_argument(text):
    """Accept "mouse", "mouse,rat" or "0=mouse,1=rat"; Project validates the result."""
    if "=" not in text:
        return text
    mapping = {}
    for part in text.split(","):
        if not part.strip():
            continue
        ident, _, name = part.partition("=")
        mapping[ident.strip()] = name.strip()
    if not mapping:
        raise AnnotationError("Could not parse --classes; use mouse,rat or 0=mouse,1=rat")
    return mapping


def _model_updates(args):
    updates = {}
    for attribute in ("endpoint", "model", "api_key", "api_key_env"):
        value = getattr(args, attribute, None)
        if value:
            updates[attribute] = value
    if getattr(args, "max_tokens", None):
        updates["max_tokens"] = args.max_tokens
    return updates


def cmd_init(args):
    target = Path(args.target).expanduser().resolve()
    base = {}
    if args.images:
        base["image_dir"] = str(Path(args.images).expanduser())
    base.setdefault("image_dir", str(target) if target.is_dir() else "frames")
    if args.labels:
        base["label_dir"] = str(Path(args.labels).expanduser())
    base.setdefault("label_dir", "labels")
    if args.keypoints:
        base["keypoint_names"] = args.keypoints
    if args.classes:
        base["classes"] = _classes_argument(args.classes)
    if args.name:
        base["name"] = args.name
    if args.max_animals:
        base["max_animals"] = args.max_animals
    if args.recursive:
        base["recursive"] = True
    if args.instructions_file:
        base["instructions"] = Path(args.instructions_file).read_text(encoding="utf-8").strip()
    elif args.instructions:
        base["instructions"] = args.instructions
    base["kind"] = "qwarf.annotator.project"
    base["schema_version"] = 1
    model = {}
    if args.endpoint or args.model:
        model = {"endpoint": args.endpoint or "", "model": args.model or ""}
    if model:
        base["model"] = model

    config = Path(args.config).expanduser().resolve() if args.config else target / CONFIG_NAME
    if not base.get("keypoint_names"):
        raise AnnotationError(
            "Keypoint names are required. Example: --keypoints \"" + EXAMPLE_KEYPOINTS + "\""
        )
    if not base.get("classes"):
        base["classes"] = {"0": "animal"}
    if args.force and config.exists():
        config.unlink()
    write_config(config, base)

    project = Project.load(config)
    print("Wrote " + str(config))
    print(f"  images : {project.images} ({len(project.frames)} frames)")
    print(f"  labels : {project.labels}")
    print(f"  keypoints: {', '.join(project.keypoints)}")
    print(f"  classes  : " + ", ".join(f"{i}={n}" for i, n in project.classes.items()))
    if not project.frames:
        print(
            "  WARNING: no images found yet. Put .jpg/.png/.bmp/.tif files in the image folder"
            " (subfolders need \"recursive\": true)."
        )
    print("\nStart the GUI:")
    print(f"  python -m annotator gui {config}")
    print(
        "Model-assisted: start your Qwen server, then\n"
        f"  python -m annotator gui {config} --endpoint http://127.0.0.1:8081 --model NAME"
    )
    return 0


def cmd_check(args):
    project = Project.load(args.project)
    labels = sorted(project.labels.glob("*.txt")) if project.labels.is_dir() else []
    print("project   : " + str(project.path))
    print(f"name      : {project.name}")
    print(f"images    : {project.images} ({len(project.frames)} frames)")
    print(f"labels    : {project.labels} ({len(labels)} .txt present)")
    print(f"keypoints : {list(project.keypoints)}")
    print(f"classes   : " + ", ".join(f"{i}={n}" for i, n in project.classes.items()))
    print(f"max animals: {project.max_animals or 'GUI default'}")
    print(f"instructions: {(project.instructions[:120] + '...') if len(project.instructions) > 120 else project.instructions or '(none)'}")
    if project.model.endpoint or project.model.model:
        print(
            "model     : "
            + f"{project.model.model or '(missing alias)'} @ {project.model.endpoint or '(missing endpoint)'}"
            + f" Â· max_tokens={project.model.max_tokens}"
        )
    else:
        print("model     : not configured (manual annotation only)")
    if args.strict:
        from PIL import Image

        bad = 0
        for frame in project.frames:
            target = project.labels / (frame.stem + ".txt")
            if not target.is_file():
                continue
            with Image.open(frame) as picture:
                size = picture.size
            try:
                decode_labels(target.read_bytes(), project, size)
            except AnnotationError as exc:
                bad += 1
                print(f"  INVALID {target.name}: {exc}")
        print(f"label check: {len(labels) - bad} valid, {bad} invalid")
        return 1 if bad else 0
    return 0


def cmd_models(args):
    from .annotation_agent import LocalVision

    endpoint = args.endpoint
    if not endpoint and args.project:
        endpoint = Project.load(args.project).model.endpoint
    if not endpoint:
        raise AnnotationError(
            "Give --endpoint URL (for example http://127.0.0.1:8081) or a --project with model.endpoint"
        )
    client = LocalVision(endpoint, "model-list-probe")
    models = client.models()
    if not models:
        print("The server answered but listed no models.")
        return 1
    print(f"Models served by {client.endpoint}:")
    for name in models:
        print("  " + name)
    print("\nUse one of these with: python -m annotator gui PROJECT --model NAME")
    return 0


def cmd_gui(args):
    project = Project.load(args.project)
    settings = project.model
    updates = _model_updates(args)
    if getattr(args, "manual", False):
        updates = {"endpoint": "", "model": ""}
    if updates:
        settings = dataclasses.replace(settings, **updates)
    if settings.endpoint and not settings.model:
        raise AnnotationError(
            "A model endpoint is set but no model alias was given. Run "
            "\"python -m annotator models --endpoint " + settings.endpoint + "\" and pass --model NAME."
        )
    if settings.model and not settings.endpoint:
        raise AnnotationError("A model alias is set but no endpoint; pass --endpoint URL.")

    from .annotation_gui import run

    run(
        args.project,
        args.run_dir,
        not args.stage_labels,
        project=project,
        instructions=args.instructions,
        max_animals=args.max_animals,
        model=settings,
        reset_labels=args.reset,
        agent_server=args.agent_server,
        title=args.title,
    )
    print("Annotation GUI closed. Labels: " + str(project.labels) + " Â· run records: see the GUI header.")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="annotator",
        description=(
            "Standalone image annotation workspace: local folders + a local Qwen (or any "
            "OpenAI-compatible) vision model. No Qwarf launch and no IntegraPose project needed."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "typical session:\n"
            "  python -m annotator init  path/to/images --keypoints \"" + EXAMPLE_KEYPOINTS + "\" --classes mouse\n"
            "  python -m annotator models --endpoint http://127.0.0.1:8081\n"
            "  python -m annotator gui    path/to/images --model qwen2.5-vl-7b-instruct\n"
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    studio = commands.add_parser("studio", help="open the Keypoint Studio desktop workspace")
    studio.add_argument("--version", action="version", version=STUDIO_TITLE)
    studio.add_argument("project", nargs="?", help="optional existing keypoint project")
    studio.add_argument("--state-dir", help="model connections, download jobs, and preview records")
    def open_studio(args):
        from .workspace import run
        run(args.project, args.state_dir)
        return 0
    studio.set_defaults(func=open_studio)

    init = commands.add_parser("init", help="create a project config for an image folder")
    init.add_argument("target", help="project folder (gets annotator.json) or an existing config's folder")
    init.add_argument("--images", help="image folder (default: TARGET)")
    init.add_argument("--labels", help="label output folder (default: TARGET/labels)")
    init.add_argument("--keypoints", help="comma-separated landmark names in annotation order")
    init.add_argument("--classes", help="mouse | mouse,rat | 0=mouse,1=rat (default: 0=animal)")
    init.add_argument("--max-animals", type=int, help="default animal ceiling for the GUI (1..32)")
    init.add_argument("--recursive", action="store_true", help="also index image subfolders")
    init.add_argument("--instructions", help="anatomical definitions the model should use")
    init.add_argument("--instructions-file", help="read the instruction text from a file")
    init.add_argument("--name", help="project name shown in the GUI")
    init.add_argument("--endpoint", help="model server base URL to store in the config")
    init.add_argument("--model", help="model alias to store in the config")
    init.add_argument("--config", help="config path (default: TARGET/annotator.json)")
    init.add_argument("--force", action="store_true", help="replace an existing config")
    init.set_defaults(func=cmd_init)

    check = commands.add_parser("check", help="validate a config without opening the GUI")
    check.add_argument("project", help="config file or its folder")
    check.add_argument("--strict", action="store_true", help="also decode every existing label file")
    check.set_defaults(func=cmd_check)

    models = commands.add_parser("models", help="list model aliases served by an endpoint")
    models.add_argument("--endpoint")
    models.add_argument("--project", help="read the endpoint from this config instead")
    models.set_defaults(func=cmd_models)

    gui = commands.add_parser("gui", help="open the annotation GUI")
    gui.add_argument("project", help="config file or its folder")
    gui.add_argument("--endpoint", help="override model.endpoint")
    gui.add_argument("--model", help="override model.model")
    gui.add_argument("--api-key", help="bearer token for the endpoint")
    gui.add_argument("--api-key-env", help="environment variable holding the bearer token")
    gui.add_argument("--max-tokens", type=int, help="output ceiling per request (64..16384)")
    gui.add_argument("--manual", action="store_true", help="ignore model settings: manual labeling only")
    gui.add_argument("--max-animals", type=int, help="default animal ceiling for this session")
    gui.add_argument("--instructions", help="override the config's anatomical instructions")
    gui.add_argument("--run-dir", help="explicit run-record folder")
    gui.add_argument(
        "--stage-labels",
        action="store_true",
        help="write labels into the run folder instead of the project label folder",
    )
    gui.add_argument(
        "--reset",
        action="store_true",
        help="back up and clear existing label files for these frames before starting",
    )
    gui.add_argument(
        "--agent-server",
        action="store_true",
        help="in manual mode, also write connection.json for /annotation-connect",
    )
    gui.add_argument("--title", default="Standalone project annotator")
    gui.set_defaults(func=cmd_gui)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except (AnnotationError, OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
