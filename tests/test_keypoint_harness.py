import base64
import csv
from io import BytesIO
import json

from PIL import Image
import pytest

from annotator.annotation_project import AnnotationError, ModelSettings, Project, decode_labels, encode_labels
from annotator.keypoint_harness import run_predictions, summarize_requests
from annotator.model_factory import create_client


def test_generic_model_uses_portable_request(monkeypatch):
    from annotator import annotation_agent

    def server(request, timeout):
        assert request.full_url == "http://localhost:8080/v1/chat/completions"
        data = json.loads(request.data)
        assert set(data) == {"model", "temperature", "stream", "messages", "max_tokens", "response_format"}
        assert data["messages"][0]["content"][1]["type"] == "image_url"
        assert data["response_format"]["json_schema"]["schema"] == {"type": "object"}
        return BytesIO(b'{"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]}')

    monkeypatch.setattr(annotation_agent, "urlopen", server)
    client = create_client(ModelSettings("http://localhost:8080/v1/", "another-vlm", adapter="openai"), None)
    assert client.infer([("image", "xyz")], "prompt", schema={"type": "object"})["raw"] == "{}"


def test_throughput_uses_weighted_time_and_preserves_missing_usage():
    first = dict(seconds=1, usage={"completion_tokens": 12}, server_timings={"predicted_n": 12, "predicted_ms": 200})
    second = dict(seconds=2, usage={"completion_tokens": 18}, server_timings={"predicted_n": 18, "predicted_ms": 800})
    result = summarize_requests([first, second])
    assert result["completion_tokens"] == 30
    assert result["completion_tokens_per_request_second"] == 10
    assert result["server_generation_tokens_per_second"] == 30
    assert result["prompt_tokens"] is None and result["total_tokens"] is None
    assert summarize_requests([first, dict(seconds=1)])["completion_tokens"] is None


@pytest.mark.parametrize("adapter", ["json", "wevisone_native"])
def test_mixed_class_prediction_keeps_each_instance_and_crop(tmp_path, monkeypatch, adapter):
    from annotator.annotation_agent import LocalVision

    Image.new("RGB", (300, 100)).save(tmp_path / "group.png")
    config = tmp_path / "annotator.json"
    config.write_text(json.dumps(dict(image_dir=".", max_animals=3, keypoint_names=["nose"], classes=["mouse", "rat"])))
    project = Project.load(config)
    targets = []
    boxes = [[50, 100, 250, 800], [350, 100, 550, 800], [700, 100, 900, 800]]
    calls = []

    def infer(self, images, prompt, **kwargs):
        calls.append(len(images))
        if len(calls) == 1:
            if adapter == "json":
                assert '"class_id": 0' in prompt and '"class_id": 1' in prompt
                raw = json.dumps(dict(instances=[dict(class_id=ident, bbox=box) for ident, box in zip(("0", 1, 0), boxes)]))
            else:
                raw = "".join(f"<ref>{name}</ref><box>" + "".join(f"<{v}>" for v in box) + "</box>"
                              for name, box in zip(("mouse", "rat", "mouse"), boxes))
        else:
            targets.append(next(line for line in prompt.splitlines() if line.startswith("Target instance:")))
            raw = ('{"coordinate_space":"normalized_1000","points":[{"name":"nose","x":500,"y":500,"visibility":2}]}'
                   if adapter == "json" else "<ref>nose</ref><point><500><500></point>")
        return dict(raw=raw, finish_reason="stop", seconds=.1)

    monkeypatch.setattr(LocalVision, "infer", infer)
    model = ModelSettings("http://localhost:8080", "test-vision", adapter=adapter)
    status, completed, run = run_predictions(project, tmp_path, model, "Model A", ["group.png"],
        "Find each nose in its own instance crop.", project.max_animals, lambda: False, lambda *args: None)
    assert (status, completed) == ("completed", 1)
    assert calls == [1, 2, 2, 2] if adapter == "json" else calls == [1, 1, 1, 1]
    assert targets == ["Target instance: mouse (class ID 0).", "Target instance: rat (class ID 1).",
                       "Target instance: mouse (class ID 0)."]
    entry = json.loads((run / "predictions.jsonl").read_text())
    predictions = entry["instances"]
    assert [row["class_id"] for row in predictions] == [0, 1, 0]
    assert [row["points"][0]["x"] for row in predictions] == pytest.approx([45.5, 135.5, 240.5])
    yolo = encode_labels(predictions, project, (300, 100))
    assert [row["class_id"] for row in decode_labels(yolo, project, (300, 100))] == [0, 1, 0]
    if adapter == "json":
        assert "quoted_project_class_id_to_integer" in (run / "trace" / "events.jsonl").read_text()


def test_quoted_class_id_must_match_a_defined_class_exactly():
    from annotator.annotation_agent import normalize_detection

    for unknown in ("00", "2", False):
        with pytest.raises(AnnotationError, match="project integer IDs"):
            normalize_detection({"class_id": unknown}, {0: "mouse", 1: "rat"})


def test_studio_native_pointing_uses_single_crop_and_checkpoint_template(monkeypatch):
    from types import SimpleNamespace
    from annotator.annotation_agent import LocalVision

    def fake(self, images, prompt, **kwargs):
        assert self.system_prompt
        assert images == [("", "crop")]
        assert prompt == "point to: Nose. Left Ear"
        return {"raw": "<ref>Nose</ref><point><450><500></point>"}

    monkeypatch.setattr(LocalVision, "infer", fake)
    project = SimpleNamespace(classes={0: "Mouse"}, keypoints=("Nose", "Left_Ear"))
    settings = ModelSettings("http://localhost:8080", "wevisone", adapter="wevisone_native")
    vision = create_client(settings, project, native_task_prompt=True)
    record = vision.infer([("global", "overview"), ("local", "crop")], "full user prompt",
                          schema={"properties": {"points": {}}})
    assert record["harness_prompt"] == "full user prompt"
    assert vision.parse_response(record, stage="landmarks-1")["points"][0]["x"] == 450


def test_wevisone_preview_sends_complete_instructions_and_maps_asymmetric_crop(tmp_path, monkeypatch):
    from PIL import ImageDraw
    from annotator import annotation_agent

    picture = Image.new("RGB", (200, 120))
    draw = ImageDraw.Draw(picture)
    draw.rectangle((39, 36, 45, 42), fill="red")
    draw.rectangle((124, 72, 130, 78), fill="blue")
    picture.save(tmp_path / "target.png")
    config = tmp_path / "annotator.json"
    config.write_text(json.dumps(dict(image_dir=".", keypoint_names=["nose", "tail"], classes=["mouse"])))
    project = Project.load(config)
    instructions = "Use anatomical left and right.\n" + "Keep anatomical definitions intact.\n" * 250 + "Include the distal tail."
    calls = []

    def server(request, timeout):
        payload = json.loads(request.data)
        parts = payload["messages"][-1]["content"]
        assert len(parts) == 2 and parts[0]["type"] == "image_url"
        encoded = parts[0]["image_url"]["url"].split(",", 1)[1]
        image = Image.open(BytesIO(base64.b64decode(encoded)))
        calls.append(image.size)
        if len(calls) == 1:
            assert parts[1]["text"] == "Locate all the instances that match the following description: mouse."
            raw = "<ref>mouse</ref><box><200><250><700><750></box>"
        else:
            assert instructions in parts[1]["text"]
            assert image.getpixel((51, 61))[0] > 200
            assert image.getpixel((409, 216))[2] > 200
            raw = "<ref>nose</ref><point><100><200></point><ref>tail</ref><point><800><700></point>"
        return BytesIO(json.dumps(dict(choices=[dict(message=dict(content=raw), finish_reason="stop")])).encode())

    monkeypatch.setattr(annotation_agent, "urlopen", server)
    settings = ModelSettings("http://localhost:8080", "wevisone", adapter="wevisone_native")
    terminal, completed, run = run_predictions(project, tmp_path, settings, "Model A", ["target.png"],
        instructions, 1, lambda: False, lambda *args: None)
    assert (terminal, completed) == ("completed", 1)
    assert calls == [(200, 120), (512, 309)]
    result = json.loads((run / "predictions.jsonl").read_text())
    assert [(point["x"], point["y"]) for point in result["instances"][0]["points"]] == [(42.1, 38.6), (126.8, 75.1)]
    trace = [json.loads(line) for line in (run / "trace" / "events.jsonl").read_text().splitlines()]
    landmark = next(event for event in trace if event.get("stage") == "landmarks-1" and event["event"] == "model_response")
    assert landmark["input_views"][0]["crop"] == [30, 24, 121, 73]
    assert len(landmark["input_views"]) == 1


def test_compiled_wevisone_pointing_prompt_is_transmitted_verbatim(monkeypatch):
    from types import SimpleNamespace
    from annotator.annotation_agent import LocalVision

    prompt = "point to: nose. tail\n\nUse the anatomical definitions exactly.\nThe tail tip is the distal endpoint."
    def fake(self, images, transmitted, **kwargs):
        assert transmitted == prompt
        return {"raw": "<ref>nose</ref><point><180><720></point>"}

    monkeypatch.setattr(LocalVision, "infer", fake)
    settings = ModelSettings("http://localhost:8080", "wevisone", adapter="wevisone_native")
    project = SimpleNamespace(classes={0: "mouse"}, keypoints=("nose", "tail"))
    client = create_client(settings, project, native_task_prompt=True)
    client.infer([("full image", "overview"), ("target crop", "crop")],
                 "Model instructions. Operator definitions/task: " + prompt, schema={"properties": {"points": {}}})


def test_stop_after_completion_payload_records_partial_metrics_without_saving(tmp_path, monkeypatch):
    import threading
    from annotator.annotation_agent import LocalVision

    for name in ("a.png", "b.png"):
        Image.new("RGB", (20, 20)).save(tmp_path / name)
    config = tmp_path / "annotator.json"
    config.write_text(json.dumps(dict(image_dir=".", keypoint_names=["nose"], classes=["mouse"])))
    project = Project.load(config)
    stop = threading.Event()

    def fake(*args, **kwargs):
        stop.set()
        return dict(raw='{"instances": []}', seconds=1, usage={"completion_tokens": 5}, finish_reason="stop")

    monkeypatch.setattr(LocalVision, "infer", fake)
    settings = ModelSettings("http://127.0.0.1:8081", "example", api_key="must-not-be-saved", adapter="openai")
    status, count, run = run_predictions(project, tmp_path, settings, "Model A", ["a.png", "b.png"],
        "place the nose", 1, stop.is_set, lambda *args: None)
    assert (status, count) == ("stopped", 0)
    with (run / "metrics.csv").open(newline="") as stream:
        metrics = list(csv.DictReader(stream))
    assert [(r["frame"], r["status"], r["completion_tokens"]) for r in metrics] == [("a.png", "stopped", "5")]
    assert not project.labels.exists()
    assert "must-not-be-saved" not in (run / "run-config.json").read_text()
