"""Package exports for the standalone annotator.

The GUI is the usual entry point (python -m annotator gui PROJECT), but the
controller, project loader and model client are importable for scripts and tests.
"""

from .annotation_agent import LocalVision, annotate_frame, converse, review_frame, run_sequence
from .annotation_controller import Controller, default_run_directory, reset_project_labels
from .annotation_project import (
    AnnotationError,
    ModelSettings,
    Project,
    decode_labels,
    encode_labels,
    validate_instance,
    write_config,
)

__all__ = [
    "AnnotationError",
    "Controller",
    "LocalVision",
    "ModelSettings",
    "Project",
    "annotate_frame",
    "converse",
    "decode_labels",
    "default_run_directory",
    "encode_labels",
    "reset_project_labels",
    "review_frame",
    "run_sequence",
    "validate_instance",
    "write_config",
]

RELEASE_VERSION = "1.0.0rp"
STUDIO_TITLE = f"Keypoint Studio {RELEASE_VERSION} (Research Preview)"
__version__ = "1.0.0a0"
