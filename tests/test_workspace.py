import json
import time
import tkinter as tk

from PIL import Image
import pytest

from annotator.workspace import Workspace


@pytest.fixture
def studio(tmp_path):
    root = tk.Tk()
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    app = Workspace(root, state_dir=tmp_path / "state")
    yield app
    if app.keypoint and app.keypoint.widget.winfo_exists():
        app.keypoint.close()
    root.destroy()
    assert not errors, errors


def fixture_project(tmp_path, count=1):
    folder = tmp_path / "pose"
    folder.mkdir()
    for i in range(count):
        Image.new("RGB", (100, 80)).save(folder / f"frame-{i}.png")
    config = folder / "annotator.json"
    config.write_text(json.dumps(dict(kind="qwarf.annotator.project", schema_version=1,
        image_dir=".", label_dir="labels", keypoint_names=["nose"], classes={"0": "mouse"})), encoding="utf-8")
    return config


def widgets(widget):
    for child in widget.winfo_children():
        yield child
        yield from widgets(child)


def wait_until(root, condition, timeout=8):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        root.update()
        time.sleep(.02)
    assert condition()


def test_slots_review_and_delegate_without_moving_the_editor(studio, tmp_path, monkeypatch):
    from threading import Event
    from annotator.annotation_agent import LocalVision
    from annotator.annotation_project import ModelSettings

    paths = fixture_project(tmp_path, count=3)
    studio.load_keypoints(paths)
    studio.root.geometry("1100x820")
    studio.root.deiconify()
    studio.models()
    studio.root.update()
    dialog = studio.dialog
    assert set(dialog.runtimes) == {"Model A", "Model B"}
    dialog.pytorch_build.set("")
    dialog.install_transformers_deps()
    assert dialog.py_env_status.get() == "Choose a PyTorch build first."
    for slot, alias, port in (("Model A", "vision-one", 8093), ("Model B", "vision-two", 8094)):
        dialog.assign_connection(slot, ModelSettings(f"http://localhost:{port}/v1", alias, adapter="openai"))
    dialog.close()
    session = studio.keypoint.session
    recorded = json.loads((studio.state_dir / "connections.json").read_text())
    assert [recorded["models"][slot]["model"] for slot in ("Model A", "Model B")] == ["vision-one", "vision-two"]

    block, entered = Event(), Event()
    calls = []

    def serve(self, images, prompt, **kwargs):
        calls.append((self.model, len(images)))
        if self.model == "vision-one" and len(calls) == 3:
            entered.set()
            assert block.wait(6), "Editor never released the running job"
        if len(images) == 1:
            output = dict(instances=[dict(class_id=0, bbox=[100, 100, 900, 900])])
        else:
            output = dict(coordinate_space="normalized_1000",
                          points=[dict(name="nose", x=500 if self.model == "vision-one" else 600,
                                       y=270 if self.model == "vision-one" else 740, visibility=2)])
        return dict(raw=json.dumps(output), finish_reason="stop", seconds=.25,
                    usage=dict(prompt_tokens=25, completion_tokens=10, total_tokens=35))

    monkeypatch.setattr(LocalVision, "infer", serve)

    def button(text):
        return next(w for w in widgets(studio.keypoint.widget) if w.winfo_class() in ("TButton", "TRadiobutton") and w.cget("text") == text)

    try:
        button("Delegate remaining frames").invoke()
        wait_until(studio.root, lambda: entered.is_set() and str(button("Model A").cget("state")) == "normal")
        assert studio.keypoint.busy()
        assert session.current == "frame-0.png" and session.frame.instances == []
        button("Model A").invoke()
        button("Use result").invoke()
        point = session.frame.instances[0]["points"][0]
        session.operator_edit(session.frame.instances[0]["id"], 0, point["x"] + 2, point["y"], 2)
        assert session.frame.dirty and studio.keypoint.busy()
        first_draft = session.frame.instances[0]["points"][0]["x"]
        button("Next").invoke()
        assert session.current == "frame-1.png"
        block.set()
        wait_until(studio.root, lambda: not studio.keypoint.busy())
        assert session.current == "frame-1.png"
        button("Previous").invoke()
        assert session.frame.instances[0]["points"][0]["x"] == first_draft
        assert not list(session.output.glob("*.txt"))

        studio.model_buttons["Model B"].invoke()
        button("Zoom in").invoke()
        button("Zoom in").invoke()
        button("Preview this frame").invoke()
        wait_until(studio.root, lambda: not studio.keypoint.busy())
        assert str(button("Model A").cget("state")) == str(button("Model B").cget("state")) == "normal"
        assert session.frame.instances[0]["points"][0]["x"] == first_draft
        canvas = next(node for node in widgets(studio.keypoint.widget) if isinstance(node, tk.Canvas))
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        scale = min(cw / 100, ch / 80)
        dw, dh = int(100 * scale), int(80 * scale)
        expected_x = (cw - dw) // 2 + 60.2 * dw / 100
        expected_y = (ch - dh) // 2 + 59.46 * dh / 80
        assert any(canvas.coords(item) == pytest.approx([expected_x - 7, expected_y, expected_x + 7, expected_y])
                   for item in canvas.find_all() if canvas.type(item) == "line")
        monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *args, **kwargs: True)
        button("Use result").invoke()
        assert session.frame.instances[0]["points"][0]["x"] != first_draft
        session.undo_revision()
        assert session.frame.instances[0]["points"][0]["x"] == first_draft
        assert sum(f.read_text().count("\n") - 1 for f in session.run.glob("predictions/*/metrics.csv")) == 4

        for factor in (1, 1.25, 1.5):
            studio.root.tk.call("tk", "scaling", factor * 1.333)
            studio.root.update()
            for label in ("Preview this frame", "Delegate remaining frames", "Use result", "Approve all instances & save frame"):
                node = button(label)
                assert node.winfo_ismapped()
                assert node.winfo_rooty() + node.winfo_height() <= studio.root.winfo_rooty() + studio.root.winfo_height()
        button("Approve all instances & save frame").invoke()
        assert session.target(session.current).read_text().strip().startswith("0 ")

        def visible_messages():
            return [str(node.getvar(node.cget("textvariable"))) for node in widgets(studio.keypoint.widget)
                    if node.winfo_class() == "TLabel" and node.winfo_ismapped() and node.cget("textvariable")]

        def read_raw_output():
            button("Raw output").invoke()
            window = next(node for node in studio.root.winfo_children() if isinstance(node, tk.Toplevel))
            raw = next(node for node in widgets(window) if isinstance(node, tk.Text)).get("1.0", "end")
            window.destroy()
            return raw

        def empty(*args, **kwargs):
            return dict(raw='{"instances": []}', finish_reason="stop", seconds=.05)

        monkeypatch.setattr(LocalVision, "infer", empty)
        button("Preview this frame").invoke()
        wait_until(studio.root, lambda: not studio.keypoint.busy())
        assert any("No subjects detected" in text for text in visible_messages())
        assert '{"instances": []}' in read_raw_output()

        def missing_points(self, images, prompt, **kwargs):
            if len(images) == 1:
                result = dict(instances=[dict(class_id=0, bbox=[100, 100, 900, 900])])
            else:
                result = dict(coordinate_space="normalized_1000",
                              points=[dict(name="nose", x=None, y=None, visibility=0)])
            return dict(raw=json.dumps(result), finish_reason="stop", seconds=.05)

        monkeypatch.setattr(LocalVision, "infer", missing_points)
        button("Preview this frame").invoke()
        wait_until(studio.root, lambda: not studio.keypoint.busy())
        assert any("no usable landmarks" in text for text in visible_messages())

        def malformed(*args, **kwargs):
            return dict(raw="Original malformed model response", finish_reason="stop", seconds=.05)

        monkeypatch.setattr(LocalVision, "infer", malformed)
        button("Preview this frame").invoke()
        wait_until(studio.root, lambda: not studio.keypoint.busy())
        assert any("Preview failed" in text for text in visible_messages())
        raw = read_raw_output()
        assert "Original malformed model response" in raw and "Error" in raw
        assert session.target(session.current).read_text().strip().startswith("0 ")
    finally:
        block.set()


def test_interactive_hover_and_drag_and_single_image_import(studio, tmp_path, monkeypatch):
    config = fixture_project(tmp_path, count=2)
    source = config.parent / "frame-1.png"
    separate = tmp_path / "one.annotator.json"
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kwargs: str(separate))
    studio.folder.set(str(source))
    studio.names.set("nose")
    studio.classes.set("mouse,rat")
    studio.max_instances.set("3")
    studio.create_project()
    studio.root.geometry("1100x820")
    studio.root.deiconify()
    studio.root.update()
    session = studio.keypoint.session
    assert list(session.paths) == [source.name]
    assert session.project.classes == {0: "mouse", 1: "rat"}
    assert session.project.max_animals == 3
    assert json.loads(separate.read_text())["image_file"] == source.name
    session.frame.instances.append(dict(id="inst1", class_id=0, bbox=[20, 20, 80, 60],
                                        points=[dict(name="nose", x=50, y=40, visibility=2)]))
    session.changed("test_init")
    canvas = next(w for w in widgets(studio.keypoint.widget) if isinstance(w, tk.Canvas))
    scale = min(canvas.winfo_width() / 100, canvas.winfo_height() / 80)
    dw, dh = int(100 * scale), int(80 * scale)
    left, top = (canvas.winfo_width() - dw) // 2, (canvas.winfo_height() - dh) // 2
    px, py = int(left + .5 * dw), int(top + .5 * dh)
    nx, ny = int(left + .65 * dw), int(top + .625 * dh)
    canvas.event_generate("<Motion>", x=px, y=py)
    canvas.event_generate("<ButtonPress-1>", x=px, y=py)
    canvas.event_generate("<B1-Motion>", x=nx, y=ny)
    canvas.event_generate("<ButtonRelease-1>", x=nx, y=ny)
    studio.root.update()
    point = session.frame.instances[0]["points"][0]
    assert abs(point["x"] - 65) < 2 and abs(point["y"] - 50) < 2
    assert session.target(session.current).is_file() and not session.frame.dirty


def test_preview_direct_drag_autosave_and_model_feedback(studio, tmp_path, monkeypatch):
    from annotator.annotation_agent import LocalVision
    from annotator.annotation_project import ModelSettings

    config = fixture_project(tmp_path, count=1)
    studio.load_keypoints(config)
    studio.root.geometry("1150x860")
    studio.root.deiconify()
    studio.apply_model("Model A", ModelSettings("http://127.0.0.1:8093", "qwen-test", adapter="json"))
    studio.root.update()
    session = studio.keypoint.session

    def serve(self, images, prompt, **kwargs):
        schema = kwargs.get("schema")
        if schema is None:
            return dict(raw="Nose is slightly right of the snout.", finish_reason="stop", seconds=.05)
        props = schema.get("properties", {})
        if "instances" in props:
            out = dict(coordinate_space="normalized_1000", more_than_maximum=False,
                       instances=[dict(class_id=0, bbox=[100, 100, 900, 900])])
        elif "message" in props:
            out = dict(coordinate_space="normalized_1000", message="Shifted nose to snout tip.",
                       points=[dict(name="nose", x=250, y=500, visibility=2)])
        else:
            out = dict(coordinate_space="normalized_1000",
                       points=[dict(name="nose", x=500, y=500, visibility=2)])
        return dict(raw=json.dumps(out), finish_reason="stop", seconds=.05,
                    usage=dict(prompt_tokens=20, completion_tokens=10, total_tokens=30))

    monkeypatch.setattr(LocalVision, "infer", serve)

    def button(text):
        return next(w for w in widgets(studio.keypoint.widget)
                    if w.winfo_class() in ("TButton", "TRadiobutton") and w.cget("text") == text)

    texts = [w for w in widgets(studio.keypoint.widget) if isinstance(w, tk.Text)]
    prompt_box, feedback_box, transcript = texts[0], texts[1], texts[2]
    prompt_box.insert("1.0", "Keep this anatomical prompt intact.")

    # 1. Run preview -> displays on Model A overlay
    button("Preview this frame").invoke()
    wait_until(studio.root, lambda: not studio.keypoint.busy())
    assert not session.target(session.current).exists()

    # 2. Send discussion feedback directly from preview without losing main prompt
    feedback_box.insert("1.0", "Where is the nose?")
    button("Send / discuss").invoke()
    wait_until(studio.root, lambda: not studio.keypoint.busy() and "slightly right of the snout" in transcript.get("1.0", "end"))
    assert prompt_box.get("1.0", "end-1c") == "Keep this anatomical prompt intact."
    assert feedback_box.get("1.0", "end-1c") == ""

    # 3. Revise landmarks directly from preview -> auto-adopts, updates point, auto-saves!
    feedback_box.insert("1.0", "Move nose left to the snout tip.")
    button("Revise landmarks").invoke()
    wait_until(studio.root, lambda: not studio.keypoint.busy() and "Shifted nose" in transcript.get("1.0", "end"))
    assert prompt_box.get("1.0", "end-1c") == "Keep this anatomical prompt intact."
    assert session.target(session.current).is_file() and not session.frame.dirty
    revised_x = session.frame.instances[0]["points"][0]["x"]

    # 4. Switch back to Model A preview and drag point directly on canvas -> promotes, moves, auto-saves!
    button("Model A").invoke()
    studio.root.update()
    canvas = next(w for w in widgets(studio.keypoint.widget) if isinstance(w, tk.Canvas))
    scale = min(canvas.winfo_width() / 100, canvas.winfo_height() / 80)
    dw, dh = int(100 * scale), int(80 * scale)
    left, top = (canvas.winfo_width() - dw) // 2, (canvas.winfo_height() - dh) // 2
    px, py = int(left + .50 * dw), int(top + .50 * dh)
    nx, ny = int(left + .72 * dw), int(top + .35 * dh)
    canvas.event_generate("<Motion>", x=px, y=py)
    canvas.event_generate("<ButtonPress-1>", x=px, y=py)
    canvas.event_generate("<B1-Motion>", x=nx, y=ny)
    canvas.event_generate("<ButtonRelease-1>", x=nx, y=ny)
    studio.root.update()
    moved = session.frame.instances[0]["points"][0]
    assert abs(moved["x"] - 72) < 2 and abs(moved["y"] - 28) < 2 and moved["x"] != revised_x
    assert session.target(session.current).is_file() and not session.frame.dirty
