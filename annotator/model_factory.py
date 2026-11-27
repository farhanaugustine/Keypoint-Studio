"""Explicit model protocol selection, shared by workspace and legacy GUI."""
from .annotation_agent import LocalVision
from .annotation_project import AnnotationError

ADAPTER_LABELS = {"openai": "Generic vision (JSON)", "json": "Qwen (JSON)",
                  "wevisone_native": "WeVisOne (native)"}
ADAPTERS = tuple(ADAPTER_LABELS)


def create_client(settings, project, *, native_task_prompt=False):
    if not settings.endpoint and not settings.model:
        return None
    if not settings.endpoint or not settings.model:
        raise AnnotationError("Set both a local endpoint and its served model alias.")
    if settings.adapter not in ADAPTERS:
        raise AnnotationError("Unknown model adapter: " + settings.adapter)
    options = dict(max_tokens=settings.max_tokens, api_key=settings.resolved_api_key(),
                   timeout=settings.timeout, structured_output=settings.structured_output, qwen_thinking=settings.qwen_thinking,
                   portable_protocol=settings.adapter != "json")
    if settings.adapter == "wevisone_native":
        from .wevisone_adapter import WeVisOneVision
        options.update(project=project, structured_output=False, native_task_prompt=native_task_prompt)
        return WeVisOneVision(settings.endpoint, settings.model, **options)
    return LocalVision(settings.endpoint, settings.model, **options)
