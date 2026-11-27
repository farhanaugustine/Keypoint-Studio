"""Visible project annotation workspace; the model receives image data, never desktop access."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import queue
import threading
import time
import uuid

from .annotation_agent import LocalVision, converse, run_sequence
from .annotation_controller import (
    MAX_DELEGATED_MINUTES, Controller, default_run_directory, make_server,
)
from .annotation_project import AnnotationError, Project, validate_instance


def zoom_crop(size, crop, factor, anchor=None):
    """Zoom a source-pixel rectangle, retaining the cursor's relative position."""
    w, h = size
    x, y, cw, ch = crop or (0, 0, w, h)
    ax, ay = anchor or (x + cw / 2, y + ch / 2)
    nw = min(w, max(min(16, w), round(cw / factor)))
    nh = min(h, max(min(16, h), round(ch / factor)))
    nx = min(w - nw, max(0, round(ax - (ax - x) * nw / cw)))
    ny = min(h - nh, max(0, round(ay - (ay - y) * nh / ch)))
    return [nx, ny, nw, nh]


def run(project_file, run_dir=None, write_project_labels=True, *, project=None,
        controller_type=Controller, title="Standalone project annotator", single_animal=False,
        instructions=None, dlc_mode=False, identity_rules="", reset_labels=False,
        max_animals=None, model=None, agent_server=False, parent=None, external_busy=None,
        switch_project_command=None, on_context_change=None, model_slot=None, runtime_profile=None):
    import tkinter as tk
    from tkinter import messagebox, ttk
    from tkinter.scrolledtext import ScrolledText
    from PIL import Image, ImageTk
    from .ui_theme import CHARCOAL_BG, ScrollablePanel, apply_studio_theme, style_focusable_widget

    project = project if project is not None else Project.load(project_file)
    # Wiring change only: the model endpoint, alias and default task come from the
    # project config (or CLI overrides) instead of Qwarf's gateway environment.
    settings = model if model is not None else project.model
    if instructions is None:
        instructions = project.instructions
    max_animals = max_animals or project.max_animals
    folder = Path(run_dir) if run_dir else (
        Path.home() / ".qwarf/annotation/runs" / uuid.uuid4().hex
        if dlc_mode else default_run_directory(project)
    )
    if reset_labels and dlc_mode:
        raise AnnotationError("--reset supports project labels only")
    session = controller_type(project, folder, write_project_labels=write_project_labels,
                              **({"reset_labels": True} if reset_labels else {}))
    from .model_factory import ADAPTER_LABELS, create_client
    client = create_client(settings, project)
    server = None
    connection = session.run / "connection.json"
    # An optional agent connection is opt-in, and a model-driven GUI never exposes one.
    if client is None and agent_server:
        server, descriptor = make_server(session)
        with connection.open("x", encoding="utf-8") as stream:
            json.dump(descriptor, stream, indent=2)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    root = ttk.Frame(parent) if parent is not None else tk.Tk()
    if parent is None:
        root.title(title + " — " + project.path.parent.name if dlc_mode else title + " — " + project.path.name)
        root.geometry("1280x900")
        root.minsize(980, 720)
        apply_studio_theme(root)
    else:
        root.pack(fill="both", expand=True)
    from .human_timing import HumanTimer
    human_timer = HumanTimer(session)
    session.human_timer = human_timer
    def touch(event):
        if root.winfo_ismapped() and str(event.widget).startswith(str(root)):
            human_timer.touch(event)
    event_host = root.winfo_toplevel()
    touch_bindings = [(event, event_host.bind(event, touch, add='+'))
                      for event in ('<ButtonPress>', '<KeyPress>', '<MouseWheel>', '<B1-Motion>')]
    timing_job = [None]
    poll_job = [None]
    def is_root_focused():
        try:
            # Query the raw Tcl focus window directly to avoid KeyError in _nametowidget
            # when internal widgets like ttk.Combobox popdowns are focused.
            focused_name = root.tk.call('focus', '-displayof', root._w)
            return bool(focused_name) and root.winfo_ismapped() and (
                parent is None or str(focused_name).startswith(str(root)))
        except Exception:
            try:
                return root.focus_displayof() is not None
            except Exception:
                return False

    def timing_tick():
        try:
            human_timer.update(focused=is_root_focused())
            human_timer.snapshot('checkpoint')
        except Exception:
            pass
        timing_job[0] = root.after(5000, timing_tick)
    timing_job[0] = root.after(1000, timing_tick)
    def timing_focus(event=None):
        def _update():
            try:
                human_timer.update(focused=is_root_focused())
            except Exception:
                pass
        root.after_idle(_update)
    root.bind('<FocusIn>', timing_focus, add='+')
    root.bind('<FocusOut>', timing_focus, add='+')
    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)
    status = tk.StringVar(
        value="Ready. Ask the model or preview this frame."
        if client
        else "Ready. Manual annotation only until model.endpoint and model.model are set."
    )
    frame_name = tk.StringVar(value=session.current)
    selected_instance = tk.StringVar()
    chosen_class = tk.StringVar(
        value=f"{next(iter(project.classes))}: {next(iter(project.classes.values()))}"
    )
    visibility = tk.StringVar(value="2 visible")
    mode = tk.StringVar(value="point")
    save_mode = tk.StringVar(value="Supervised")
    limits = tk.StringVar(value="Supervised saves")
    minutes = tk.StringVar(value="60")
    actions = tk.StringVar(value="500")
    feedback = tk.StringVar()
    default_maximum = min(32, max(2, len(project.classes))) if model_slot is not None else 2
    expected = tk.StringVar(value=str(len(project.classes)) if dlc_mode else str(max_animals or default_maximum))
    review_after = tk.BooleanVar(value=False)
    task_instructions = {"text": instructions}
    batch_label = tk.StringVar(value="No timed batch yet")
    animal_label = tk.StringVar(value="")
    zoom_label = tk.StringVar(value="1.00x")
    revision_scope = tk.StringVar(value="Selected landmarks")
    auto_save = tk.BooleanVar(value=True)
    results = queue.Queue()
    history = []
    worker = dict(thread=None, closing=False)
    prediction_events = queue.Queue()
    prediction_stop = threading.Event()
    predictions = {}
    auto_show_prediction = [False]
    comparison_layer = tk.StringVar(value="Editable")
    comparison_status = tk.StringVar(value="Run a model to compare its predictions on this frame.")
    latest_run = [None]
    view = dict(crop=None, image=None, transform=None, drag=None, epoch=None, selected=None,
                hover=None, active_drag=None, rubberband=None)

    def guard(callback):
        def invoke(*args):
            try:
                with session.lock:
                    callback(*args)
            except Exception as exc:
                status.set(str(exc))
                if op_status_ref[0] is not None:
                    op_status_ref[0].set(str(exc))

        return invoke

    op_status_ref = [None]

    top = ttk.Frame(root, padding=(8, 6))
    top.grid(row=0, column=0, sticky="ew")
    nav = ttk.Frame(top)
    nav.pack(fill="x")

    def open_frame(name):
        if name != session.current:
            session.cancel_generation += 1
        session.open_frame(name)
        view["crop"] = None
        view["selected"] = None
        status.set("Opened " + name + ". Earlier drafts remain in this session and event log.")
        if on_context_change:
            on_context_change()

    def step(delta):
        frames = list(session.paths)
        index = frames.index(session.current) + delta
        if 0 <= index < len(frames):
            open_frame(frames[index])

    ttk.Button(nav, text="Previous", command=guard(lambda: step(-1))).pack(side="left")
    picker = ttk.Combobox(
        nav, textvariable=frame_name, values=list(session.paths), state="readonly", width=28
    )
    picker.pack(side="left", padx=6)
    picker.bind("<<ComboboxSelected>>", guard(lambda _e: open_frame(frame_name.get())))
    ttk.Button(nav, text="Next", command=guard(lambda: step(1))).pack(side="left", padx=(0, 8))

    tools_header = ttk.Frame(top)
    tools_header.pack(fill="x", pady=(5, 0))
    for label, value in [
        ("Correct point", "point"),
        ("Inspect crop", "crop"),
        ("Draw box", "box"),
    ]:
        if single_animal and value == "box":
            continue
        ttk.Radiobutton(tools_header, text=label, variable=mode, value=value,
                        style="Model.TRadiobutton").pack(side="left", padx=(0, 4))

    switch_btn = None
    if switch_project_command is not None:
        switch_btn = ttk.Button(nav, text="Switch project", command=switch_project_command)
        switch_btn.pack(side="right")

    conn = ttk.Frame(top)
    def _format_connection_text(curr_client, curr_settings):
        if curr_client:
            thinking = (
                f" · Qwen thinking: {curr_settings.qwen_thinking.title()}"
                if curr_settings.adapter == "json"
                else ""
            )
            route = ADAPTER_LABELS.get(curr_settings.adapter, curr_settings.adapter)
            return f"{curr_settings.model} · {route}{thinking}"
        if parent is not None:
            return "Model: Manual mode (use Models & downloads to connect a local vision server)"
        return "Model: Manual mode (set model.endpoint and model.model to enable Preview)"

    connection_text = tk.StringVar(value=_format_connection_text(client, settings))
    if agent_server and client is None:
        conn.pack(fill="x", pady=4)
        command = "/annotation-connect " + str(connection)
        entry = ttk.Entry(conn)
        entry.insert(0, command)
        entry.configure(state="readonly")
        entry.pack(side="left", fill="x", expand=True)

        def copy_command():
            root.clipboard_clear()
            root.clipboard_append(command)
            status.set(
                "Connection command copied. Paste into a Qwarf terminal chat with a vision model selected."
            )

        ttk.Button(conn, text="Copy connection command", command=copy_command).pack(side="left", padx=6)

    def full():
        view["crop"] = None
        draw()

    def zoom(factor, anchor=None):
        view["crop"] = zoom_crop(session.frame.size, view["crop"], factor, anchor)
        view["drag"] = None
        draw()

    def focus_animal():
        ann = selected()
        if ann is None:
            status.set("Select an animal in Annotations, or use the wheel over the image to zoom.")
            return
        w, h = session.frame.size
        x1, y1, x2, y2 = ann["bbox"]
        pad = max(8, (x2 - x1) * 0.15, (y2 - y1) * 0.15)
        x, y = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        view["crop"] = [x, y, min(w, int(x2 + pad) + 1) - x, min(h, int(y2 + pad) + 1) - y]
        view["drag"] = None
        draw()

    panes = ttk.Panedwindow(root, orient="horizontal")
    panes.grid(row=1, column=0, sticky="nsew", padx=8)

    # Left pane: largest resizable area with charcoal surround and external readout bar
    viewer = ttk.Frame(panes)
    panes.add(viewer, weight=3)
    viewer.columnconfigure(0, weight=1)
    viewer.rowconfigure(1, weight=1)

    viewer_top = ttk.Frame(viewer)
    viewer_top.grid(row=0, column=0, sticky="ew", pady=(0, 4))
    frame_summary_var = tk.StringVar()
    review_state_var = tk.StringVar(value="State: Ready")
    ttk.Label(viewer_top, textvariable=frame_summary_var, style="Section.TLabel").pack(side="left")
    ttk.Label(viewer_top, textvariable=review_state_var, style="ActiveTabBadge.TLabel").pack(side="right")

    def shown_prediction():
        return predictions.get((session.current, comparison_layer.get()))

    def displayed_instances():
        prediction = shown_prediction()
        return prediction["instances"] if prediction else session.frame.instances

    def sync_instance_picker():
        instances = displayed_instances()
        values = [
            f"{a.get('id') or f'inst-{idx + 1}'} | {project.classes[a['class_id']]}"
            for idx, a in enumerate(instances)
        ]
        instance_picker["values"] = values
        if selected_instance.get() not in values:
            selected_instance.set(values[0] if values else "")

    def adopt_shown_prediction(*, select_index=0):
        prediction = shown_prediction()
        if not prediction or not prediction["instances"]:
            return False
        session.use_prediction(prediction)
        comparison_layer.set("Editable")
        refresh_comparison()
        sync_instance_picker()
        values = list(instance_picker["values"])
        if values:
            idx = max(0, min(len(values) - 1, select_index))
            selected_instance.set(values[idx])
        refresh_rows()
        return True

    def landmark_count(prediction):
        return sum(point["x"] is not None for instance in prediction["instances"] for point in instance["points"])

    def prediction_outcome(prediction):
        if prediction["status"] == "error":
            return "Preview failed. See Raw output for details."
        instances = prediction["instances"]
        if not instances:
            return "No subjects detected. See Raw output for the model's response."
        count = landmark_count(prediction)
        if not count:
            return "Subjects detected, but the model returned no usable landmarks. See Raw output."
        return f"{count} landmark{'s' if count != 1 else ''} ready — drag any point to edit or send feedback below."

    def refresh_comparison():
        if model_slot is None:
            return
        prediction = shown_prediction()
        use_prediction_button.configure(state="normal" if prediction and prediction["instances"] else "disabled")
        raw_button.configure(state="normal" if prediction else "disabled")
        for slot, button in overlay_buttons.items():
            button.configure(state="normal" if (session.current, slot) in predictions else "disabled")
        if prediction:
            rate = prediction["server_generation_tokens_per_second"]
            endpoint_rate = prediction["completion_tokens_per_request_second"]
            throughput = (f" · {rate:.1f} generation tok/s" if rate is not None else
                          f" · {endpoint_rate:.1f} request tok/s" if endpoint_rate is not None else "")
            gpu = prediction["gpu_used_total_peak_mib"]
            memory = f" · {gpu:,} MiB GPU" if gpu is not None else ""
            comparison_status.set(f"{prediction['model']} · {prediction_outcome(prediction)} "
                                  f"{prediction['wall_seconds']:.2f} s{throughput}{memory}")
        else:
            comparison_layer.set("Editable")
            comparison_status.set("Editable keypoints. Select Model A or B to view a result.")

    def show_comparison():
        view.update(hover=None, active_drag=None, drag=None, rubberband=None)
        canvas.configure(cursor="")
        refresh_comparison()
        sync_instance_picker()
        refresh_rows()

    def apply_prediction():
        prediction = shown_prediction()
        if not prediction or not prediction["instances"]:
            return
        if session.frame.instances and not messagebox.askyesno(
            "Replace editable keypoints?", "Use this result as the editable draft? You can undo the change before saving.",
            parent=event_host, default=messagebox.NO,
        ):
            return
        session.use_prediction(prediction)
        comparison_layer.set("Editable")
        show_comparison()
        status.set(f"{prediction['slot']} result is now editable. Review and approve it to write labels.")

    def next_prediction():
        names = list(session.paths)
        index = names.index(session.current)
        for name in names[index+1:] + names[:index]:
            ready = [slot for slot in ("Model A", "Model B") if (name, slot) in predictions]
            if ready:
                open_frame(name)
                comparison_layer.set(model_slot() if model_slot() in ready else ready[0])
                show_comparison()
                return
        status.set("No other predicted frame is ready yet.")

    def raw_prediction():
        prediction = shown_prediction()
        if not prediction:
            return
        window = tk.Toplevel(event_host)
        window.title(f"{prediction['slot']} raw output · {session.current}")
        window.geometry("680x480")
        output = ScrolledText(window, wrap="word", padx=12, pady=10)
        output.pack(expand=True, fill="both")
        output.insert("end", prediction_outcome(prediction) + "\n\n")
        if prediction.get("error"):
            output.insert("end", f"Error\n{prediction['error']}\n\n")
        if not prediction["responses"]:
            output.insert("end", "The server did not return a model response.\n")
        for record in prediction["responses"]:
            output.insert("end", f"{record['stage']} ({record['finish_reason'] or 'unknown'})\n")
            for view in record.get("input_views") or []:
                x, y, w, h = view["crop"]
                width, height = view["returned_size"]
                output.insert("end", f"Source crop at ({x}, {y}), {w} × {h} px → input {width} × {height} px\n")
            output.insert("end", f"\nPrompt sent\n{record.get('prompt') or ''}\n\nRaw response\n{record['raw']}\n\n")
        output.configure(state="disabled")

    if model_slot is not None:
        layers = ttk.Frame(viewer)
        layers.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        overlay_buttons = {}
        for name in ("Editable", "Model A", "Model B"):
            button = ttk.Radiobutton(layers, text=name, value=name, variable=comparison_layer,
                                     style="Model.TRadiobutton", command=guard(show_comparison))
            button.pack(side="left", padx=(0, 4))
            if name != "Editable":
                overlay_buttons[name] = button
        use_prediction_button = ttk.Button(layers, text="Use result", command=guard(apply_prediction))
        use_prediction_button.pack(side="left", padx=(5, 4))
        raw_button = ttk.Button(layers, text="Raw output", command=guard(raw_prediction))
        raw_button.pack(side="left")
        ttk.Button(tools_header, text="Next result", command=guard(next_prediction)).pack(side="right")
        ttk.Label(viewer, textvariable=comparison_status, style="Muted.TLabel", wraplength=500).grid(row=5, column=0, sticky="ew", pady=(4, 0))

    canvas = tk.Canvas(
        viewer, bg=CHARCOAL_BG, highlightthickness=2,
        highlightbackground="#334155", highlightcolor="#1d4ed8", takefocus=1
    )
    canvas.grid(row=1, column=0, sticky="nsew")

    hover_readout_var = tk.StringVar(value="Cursor: —  |  Hover any landmark crosshair or box corner handle to inspect or drag.")
    ttk.Label(viewer, textvariable=hover_readout_var, style="Readout.TLabel").grid(row=2, column=0, sticky="ew", pady=(2, 0))

    zoom_row = ttk.Frame(viewer)
    zoom_row.grid(row=3, column=0, sticky="ew", pady=(4, 0))
    ttk.Label(zoom_row, textvariable=zoom_label).pack(side="right", padx=(4, 0))
    ttk.Button(zoom_row, text="Zoom in", width=7, command=guard(lambda: zoom(2))).pack(side="left")
    ttk.Button(zoom_row, text="Zoom out", width=8, command=guard(lambda: zoom(0.5))).pack(side="left", padx=4)
    ttk.Button(zoom_row, text="Fit image", width=8, command=guard(full)).pack(side="left")
    ttk.Button(zoom_row, text="Focus instance", width=13, command=guard(focus_animal)).pack(side="left", padx=4)

    # Right pane: Unified visual order: Current image -> Task & model -> Editable prompt -> Preview -> Review & Save
    right_shell = ttk.Frame(panes, padding=(10, 0, 0, 0), width=405)
    panes.add(right_shell, weight=1)
    right_shell.columnconfigure(0, weight=1)
    right_shell.rowconfigure(4, weight=1)

    # 1. Heading & current image / project context
    head_box = ttk.Frame(right_shell)
    head_box.grid(row=0, column=0, sticky="ew")
    ttk.Label(head_box, text="Keypoint annotation", style="PanelHeading.TLabel").pack(anchor="w")
    ttk.Label(
        head_box,
        text=f"{len(project.keypoints)} landmarks · YOLO pose labels",
        style="Muted.TLabel",
        wraplength=380,
    ).pack(anchor="w")

    # 2. Task & model
    task_box = ttk.Frame(right_shell)
    task_box.grid(row=1, column=0, sticky="ew", pady=(3, 2))
    ttk.Label(task_box, textvariable=connection_text, style="Body.TLabel", wraplength=380).pack(anchor="w")

    # 3. Editable prompt (always exposed at top of right panel)
    prompt_box = ttk.Frame(right_shell)
    prompt_box.grid(row=2, column=0, sticky="ew", pady=(2, 4))
    ttk.Label(prompt_box, text="Keypoint prompt / anatomical instructions", style="Section.TLabel").pack(anchor="w")
    composer = tk.Text(prompt_box, height=2, width=38, wrap="word", font=("Segoe UI", 9))
    style_focusable_widget(composer)
    composer.pack(fill="x", pady=(2, 0))
    if instructions:
        composer.insert("1.0", instructions)

    # 4. Preview action row + adjacent operation feedback
    preview_box = ttk.Frame(right_shell)
    preview_box.grid(row=3, column=0, sticky="ew", pady=(2, 4))
    preview_row = ttk.Frame(preview_box)
    preview_row.pack(fill="x")
    op_status_var = tk.StringVar(
        value="Ready to preview this frame." if client else "Preview requires a connected model (manual editing is active)."
    )
    op_status_ref[0] = op_status_var

    # 5. Scrollable Review & Secondary controls (scrolls before primary controls clip at 125%/150% scaling)
    scroll_area = ScrollablePanel(right_shell)
    scroll_area.grid(row=4, column=0, sticky="nsew", pady=(2, 4))
    side = scroll_area.body

    ttk.Label(side, text="Instances & project landmarks", style="Section.TLabel").pack(anchor="w")
    instance_picker = ttk.Combobox(side, textvariable=selected_instance, state="readonly")
    instance_picker.pack(fill="x", pady=3)
    class_picker = ttk.Combobox(
        side,
        textvariable=chosen_class,
        values=[f"{i}: {n}" for i, n in project.classes.items()],
        state="readonly",
    )
    if not single_animal:
        if dlc_mode:
            ttk.Label(side, text="Animal identity (configured individual)").pack(anchor="w")
        class_picker.pack(fill="x", pady=(0, 3))
    table = ttk.Treeview(side, columns=("xy", "v"), height=5, selectmode="extended")
    table.heading("#0", text="Keypoint")
    table.column("#0", width=115)
    table.heading("xy", text="Position (px)")
    table.column("xy", width=105)
    table.heading("v", text="State (V)")
    table.column("v", width=85)
    table.pack(fill="x", pady=3)
    vis = ttk.Combobox(
        side,
        textvariable=visibility,
        values=["0 unknown", "1 occluded (estimated)", "2 visible"],
        state="readonly",
    )
    vis.pack(fill="x", pady=2)

    def selected():
        instances = displayed_instances()
        ident = selected_instance.get().split(" | ")[0]
        for idx, a in enumerate(instances):
            if (a.get("id") or f"inst-{idx + 1}") == ident:
                return a
        return instances[0] if instances else None

    def selected_index():
        instances = displayed_instances()
        ident = selected_instance.get().split(" | ")[0]
        for idx, a in enumerate(instances):
            if (a.get("id") or f"inst-{idx + 1}") == ident:
                return idx
        return 0

    def auto_save_correction(summary):
        if not auto_save.get():
            status.set(summary)
            return
        if not session.frame.instances:
            status.set(f"{summary} (no instances left; existing label file unchanged).")
            return
        session.save(session.frame.revision, operator=True)
        human_timer.saved()
        msg = f"{summary} · Auto-saved ✓"
        status.set(msg)
        op_status_var.set(msg)

    _VIS_LABELS = {0: "0 Unknown", 1: "1 Occluded", 2: "2 Visible ✓"}

    def refresh_rows():
        ann = selected()
        old = table.selection()
        table.delete(*table.get_children())
        if ann:
            chosen_class.set(f"{ann['class_id']}: {project.classes[ann['class_id']]}")
            for i, p in enumerate(ann["points"]):
                xy = "unplaced" if p["x"] is None else f"{p['x']:.1f}, {p['y']:.1f}"
                v_txt = _VIS_LABELS.get(p["visibility"], str(p["visibility"]))
                table.insert("", "end", iid=str(i), text=p["name"], values=(xy, v_txt))
            valid_old = [iid for iid in old if table.exists(iid)]
            if valid_old:
                table.selection_set(valid_old)
        draw()

    instance_picker.bind("<<ComboboxSelected>>", guard(lambda _e: refresh_rows()))

    def class_changed(_e):
        if shown_prediction():
            adopt_shown_prediction(select_index=selected_index())
        ann = selected()
        if ann:
            ident = int(chosen_class.get().split(":")[0])
            if dlc_mode and any(a is not ann and a["class_id"] == ident for a in session.frame.instances):
                chosen_class.set(f"{ann['class_id']}: {project.classes[ann['class_id']]}")
                raise AnnotationError("This individual already has a draft in this frame")
            ann["class_id"] = ident
            session.changed("operator_class")
            sync_instance_picker()
            refresh_rows()
            auto_save_correction(f"Changed class to {project.classes[ident]}")

    class_picker.bind("<<ComboboxSelected>>", guard(class_changed))

    def point_selected(_e):
        ann = selected()
        row = table.selection()
        if ann and row:
            value = ann["points"][int(row[0])]["visibility"]
            visibility.set(["0 unknown", "1 occluded (estimated)", "2 visible"][value])
            draw()

    table.bind("<<TreeviewSelect>>", guard(point_selected))

    def change_visibility(_e):
        if shown_prediction():
            adopt_shown_prediction(select_index=selected_index())
        ann = selected()
        row = table.selection()
        if not ann or not row:
            return
        i = int(row[0])
        p = ann["points"][i]
        v = int(visibility.get()[0])
        if v and p["x"] is None:
            status.set("Click a location to place this point with the selected visibility.")
            return
        session.operator_edit(ann["id"], i, None if not v else p["x"], None if not v else p["y"], v)
        refresh_rows()
        auto_save_correction(f"Updated {p['name']} visibility")

    vis.bind("<<ComboboxSelected>>", guard(change_visibility))

    def new_instance():
        if shown_prediction():
            comparison_layer.set("Editable")
            refresh_comparison()
            sync_instance_picker()
        if dlc_mode:
            ident = int(chosen_class.get().split(":")[0])
            if any(a["class_id"] == ident for a in session.frame.instances):
                status.set("This individual already has a draft. Select and correct its landmarks, or choose another individual.")
                return
            ann = validate_instance(dict(id=uuid.uuid4().hex[:12], class_id=ident,
                bbox=[0, 0, session.frame.size[0] - 1, session.frame.size[1] - 1],
                points=[dict(name=n, x=None, y=None, visibility=0) for n in project.keypoints]), project, session.frame.size)
            session.frame.instances.append(ann)
            session.changed("operator_new_animal")
            selected_instance.set(ann["id"] + " | " + project.classes[ident])
            mode.set("point")
            refresh_rows()
            table.selection_set("0")
            status.set("Select a landmark row, then click its position on the frame. Unknown points remain unlabeled.")
            return
        selected_instance.set("")
        mode.set("box")
        refresh_rows()
        status.set("Choose the project behavior/class, then drag a box around the new animal.")

    inst_btns = ttk.Frame(side)
    inst_btns.pack(fill="x", pady=2)
    ttk.Button(inst_btns, text="Create manual draft" if dlc_mode else "New animal: draw box", command=guard(new_instance)).pack(
        side="left", padx=(0, 4)
    )

    def remove_instance():
        if shown_prediction():
            adopt_shown_prediction(select_index=selected_index())
        ann = selected()
        if ann:
            session.frame.instances.remove(ann)
            session.changed("operator_remove_instance")
            sync_instance_picker()
            refresh_rows()
            auto_save_correction("Removed instance")

    def undo_revision_action():
        session.undo_revision()
        comparison_layer.set("Editable")
        refresh_comparison()
        sync_instance_picker()
        refresh_rows()
        auto_save_correction("Undid revision")

    ttk.Button(inst_btns, text="Remove", command=guard(remove_instance)).pack(side="left", padx=(0, 4))
    ttk.Button(inst_btns, text="Undo revision", command=guard(undo_revision_action)).pack(side="left")

    def approve():
        if shown_prediction() and not session.frame.instances:
            adopt_shown_prediction()
        session.cancel_generation += 1
        session.save(session.frame.revision, operator=True)
        human_timer.saved()
        status.set(session.notice)
        op_status_var.set("Saved ✓ " + session.notice)

    # 6. Primary Approve & Save bar docked at bottom of right_shell
    approve_bar = ttk.Frame(right_shell)
    approve_bar.grid(row=5, column=0, sticky="ew", pady=(4, 0))
    approve_btn = ttk.Button(
        approve_bar,
        text="Approve & save DLC frame" if dlc_mode else "Approve all instances & save frame",
        command=guard(approve),
    )
    approve_btn.pack(side="left", fill="x", expand=True)
    ttk.Checkbutton(approve_bar, text="Auto-save", variable=auto_save).pack(side="right", padx=(6, 0))

    ttk.Separator(side).pack(fill="x", pady=6)
    ttk.Label(side, text="Model feedback & landmark revision", style="Section.TLabel").pack(anchor="w")
    identity_editor = None
    if dlc_mode and not single_animal:
        ttk.Label(side, text="Identity rules (required for model annotation)").pack(anchor="w")
        identity_editor = ScrolledText(side, height=2, wrap="word")
        style_focusable_widget(identity_editor)
        identity_editor.insert("1.0", identity_rules)
        identity_editor.pack(fill="x", pady=(2, 4))
        identity_editor.edit_modified(False)
        def identity_changed(_event):
            if identity_editor.edit_modified():
                session.cancel_generation += 1
                identity_editor.edit_modified(False)
                status.set("Identity rules changed; pending model responses are discarded.")
        identity_editor.bind("<<Modified>>", guard(identity_changed))

    model_buttons = []

    def launch(kind):
        if external_busy and external_busy():
            status.set("Another model operation is running.")
            op_status_var.set("Wait for the current model operation to finish.")
            return
        if worker["closing"]:
            return
        if worker["thread"] is not None:
            status.set("A model request is already running. Your typed message stays here.")
            return
        if client is None:
            msg = (
                "No model configured. Connect a local model in Models & downloads (or set model.endpoint/model.model). "
                "Manual editing is active."
            )
            status.set(msg)
            op_status_var.set(msg)
            return
        if model_slot is not None and kind in ("preview", "batch"):
            launch_predictions(kind)
            return
        if settings.adapter == "wevisone_native" and review_after.get():
            msg = "Turn off 'Review after annotation' for the native WeVisOne adapter; Preview, Revise, Chat, and Batch are supported."
            status.set(msg)
            op_status_var.set(msg)
            return
        if not session.active:
            msg = "Stopped. Click Start / apply mode before requesting model work."
            status.set(msg)
            op_status_var.set(msg)
            return
        if kind in ("chat", "revise"):
            message = feedback_composer.get("1.0", "end").strip()
            if not message:
                msg = "Type feedback or a correction instruction in the feedback box first."
                status.set(msg)
                op_status_var.set(msg)
                feedback_composer.focus_set()
                return
        else:
            message = composer.get("1.0", "end").strip()
        count = int(expected.get())
        if not 1 <= count <= 32:
            raise AnnotationError("Maximum animals must be 1..32")
        session.maximum_animals = count
        if identity_editor is not None:
            session.identity_rules = identity_editor.get("1.0", "end").strip()[:4000]
        if kind in ("preview", "batch"):
            if message:
                task_instructions["text"] = message
            message = task_instructions["text"]
        review_requested = review_after.get()
        task_history = list(history)
        crop = list(view["crop"]) if view["crop"] else None
        preview_insts = None
        if kind == "revise" and shown_prediction():
            adopt_shown_prediction(select_index=selected_index())
        elif kind == "chat" and shown_prediction():
            preview_insts = deepcopy(shown_prediction()["instances"])
        ann = selected()
        ident = ann["id"] if (ann and "id" in ann) else None
        if kind == "revise" and ident is None:
            raise AnnotationError("Run Preview or create an animal first before revising landmarks.")
        selected_names = [project.keypoints[int(i)] for i in table.selection() if str(i).isdigit()]
        if revision_scope.get() == "All landmarks" or not selected_names:
            names = list(project.keypoints)
        else:
            names = selected_names
        label = message or (
            "Preview this frame"
            if kind == "preview"
            else "Run remaining frames within approved limits"
        )
        scope_note = (
            f" ({', '.join(names)})"
            if kind == "revise" and len(names) < len(project.keypoints)
            else (" (all landmarks)" if kind == "revise" else "")
        )
        append_chat("You" + scope_note, label)
        history.append(dict(role="user", content=label))
        session.log("gui_model_request", dict(kind=kind, message=label, frame=session.current))
        if kind in ("chat", "revise"):
            feedback_composer.delete("1.0", "end")
        for button in model_buttons:
            button.configure(state="disabled")
        status.set(
            "Model is processing. You can inspect or correct drafts; edits invalidate pending proposals."
        )
        op_status_var.set(f"Running {kind}… Click Stop to cancel.")

        def work():
            try:
                if kind in ("chat", "revise"):
                    response = converse(
                        session,
                        client,
                        message,
                        history=task_history,
                        crop=crop,
                        instance_id=ident,
                        revise=kind == "revise",
                        point_names=names if kind == "revise" else None,
                        preview_instances=preview_insts,
                    )
                else:
                    run_sequence(
                        session,
                        client,
                        all_remaining=kind == "batch",
                        expected_instances=count,
                        instructions=message,
                        review=review_requested,
                        halt_on_failure=dlc_mode,
                        detection_crop=crop if dlc_mode and kind == "preview" else None,
                    )
                    response = (
                        "Finished. Inspect the crosshairs and project landmarks. "
                        + session.notice
                    )
                    if session.batch:
                        findings = session.batch.get("reviews", [])
                        response += "".join(
                            "\n" + item["frame"] + ": " + item["findings"] for item in findings
                        )
                results.put(("Model", response, kind))
            except Exception as exc:
                results.put(
                    (
                        "Request failed",
                        f"{exc}. Recovery: check server status or run log in {session.run}. Manual controls remain available.",
                        kind,
                    )
                )

        worker["thread"] = threading.Thread(target=work, daemon=True)
        worker["thread"].start()

    def launch_predictions(kind):
        from .keypoint_harness import run_predictions

        count = int(expected.get())
        if not 1 <= count <= 32:
            raise AnnotationError("Maximum instances must be 1..32")
        prompt = composer.get("1.0", "end-1c").strip()
        names = list(session.paths)
        frames = names[names.index(session.current):] if kind == "batch" else [session.current]
        slot = model_slot()
        connection = settings
        profile = runtime_profile(slot) if runtime_profile else None
        prediction_stop.clear()
        auto_show_prediction[0] = kind == "preview"
        for control in model_buttons:
            control.configure(state="disabled")
        op_status_var.set(f"{slot}: queued {len(frames)} frame(s).")

        def publish(event, payload):
            prediction_events.put((event, payload))

        def work():
            try:
                state, total, folder = run_predictions(project, session.run, connection, slot, frames, prompt, count,
                                                       prediction_stop.is_set, publish, profile)
                publish("finished", (state, total, folder))
            except Exception as exc:
                publish("failed", str(exc))

        worker["thread"] = threading.Thread(target=work, daemon=True)
        worker["thread"].start()

    def start():
        if save_mode.get() == "Delegated":
            session.delegate(float(minutes.get()), int(actions.get()))
        else:
            session.active = True
            session.delegated_until = 0
            session.actions_left = 0
            session.notify(
                "Operator enabled supervised annotation. Continue only the unfinished authorized task; saves require GUI approval."
            )
        status.set("Agent tools active. Switching windows does not interrupt them.")
        op_status_var.set("Active (supervised saves).")

    def stop():
        if model_slot is not None:
            if worker["thread"] is not None:
                prediction_stop.set()
                session.cancel_generation += 1
                op_status_var.set("Stopping after the current server request returns.")
            return
        session.cancel_generation += 1
        session.active = False
        session.delegated_until = 0
        session.actions_left = 0
        session.notify(
            "Operator stopped annotation actions. Do not continue until explicitly started."
        )
        status.set("Stopped by operator. Drafts and files preserved.")
        op_status_var.set("Stopped by operator. Click Start / apply mode to resume.")

    row = preview_row
    if dlc_mode:
        ttk.Label(row, text="1 animal" if single_animal else f"Up to {len(project.classes)}").pack(side="left", padx=(0, 4))
    else:
        ttk.Label(row, text="Max instances" if model_slot is not None else "Max animals").pack(side="left")
        ttk.Spinbox(row, from_=1, to=32, textvariable=expected, width=3).pack(side="left", padx=4)
    button = ttk.Button(row, text="Preview this frame", style="Accent.TButton", command=guard(lambda: launch("preview")))
    button.pack(side="left")
    model_buttons.append(button)
    ttk.Button(row, text="Stop", command=guard(stop)).pack(side="left", padx=4)
    ttk.Label(preview_box, textvariable=op_status_var, style="Muted.TLabel", wraplength=380).pack(anchor="w", pady=(2, 0))
    if model_slot is not None:
        delegate = ttk.Button(preview_box, text="Delegate remaining frames", command=guard(lambda: launch("batch")))
        delegate.pack(anchor="w", pady=(4, 0))
        model_buttons.append(delegate)

    rev_row = ttk.Frame(side)
    rev_row.pack(fill="x", pady=2)
    ttk.Label(rev_row, text="Revision scope").pack(side="left")
    ttk.Combobox(
        rev_row,
        textvariable=revision_scope,
        values=["Selected landmarks", "All landmarks"],
        state="readonly",
        width=20,
    ).pack(side="left", padx=(6, 0))
    ttk.Label(side, text="Feedback / correction for the model", style="Muted.TLabel").pack(anchor="w", pady=(3, 0))
    feedback_composer = tk.Text(side, height=3, width=38, wrap="word", font=("Segoe UI", 9))
    style_focusable_widget(feedback_composer)
    feedback_composer.pack(fill="x", pady=(2, 4))
    feedback_composer.bind("<Control-Return>", lambda _e: (guard(lambda: launch("revise"))(), "break")[1])
    rev_btns = ttk.Frame(side)
    rev_btns.pack(fill="x", pady=(0, 4))
    for text, kind in [("Revise landmarks", "revise"), ("Send / discuss", "chat")]:
        button = ttk.Button(rev_btns, text=text, command=guard(lambda k=kind: launch(k)))
        button.pack(side="left", padx=(0, 6))
        model_buttons.append(button)

    transcript = ScrolledText(
        side, height=4, width=38, wrap="word", state="disabled", font=("Segoe UI", 9)
    )
    style_focusable_widget(transcript)
    transcript.pack(fill="both", expand=True, pady=(2, 4))

    def append_chat(role, text):
        transcript.configure(state="normal")
        transcript.insert("end", f"{role}\n{text}\n\n")
        transcript.see("end")
        transcript.configure(state="disabled")

    append_chat(
        "Annotator",
        "Drag any crosshair on the image to adjust & auto-save it, or type feedback above and click Revise landmarks (Ctrl+Enter) / Send / discuss.",
    )

    if model_slot is None:
        ttk.Checkbutton(side, text="Review after annotation (report only)", variable=review_after).pack(anchor="w")
    ttk.Label(side, textvariable=animal_label, style="Muted.TLabel", wraplength=360).pack(anchor="w")
    ttk.Label(side, textvariable=batch_label, style="Muted.TLabel", wraplength=360).pack(anchor="w")
    ttk.Separator(side).pack(fill="x", pady=4)
    if model_slot is None:
        ttk.Label(side, textvariable=limits, style="Muted.TLabel", wraplength=360).pack(anchor="w")
    batch_row = ttk.Frame(side)
    if model_slot is None:
        batch_row.pack(fill="x", pady=2)
    policy = ttk.Combobox(
        batch_row, textvariable=save_mode, values=["Supervised", "Delegated"], state="readonly", width=11
    )
    policy.pack(side="left")
    ttk.Label(batch_row, text=f"Min (1–{MAX_DELEGATED_MINUTES})").pack(side="left", padx=(4, 2))
    ttk.Entry(batch_row, textvariable=minutes, width=4).pack(side="left")
    ttk.Label(batch_row, text="Actions").pack(side="left", padx=(4, 2))
    ttk.Entry(batch_row, textvariable=actions, width=5).pack(side="left")

    if model_slot is None:
        row = ttk.Frame(side)
        row.pack(fill="x", pady=3)
        ttk.Button(row, text="Start / apply mode", command=guard(start)).pack(side="left")
        button = ttk.Button(row, text="Run remaining frames", command=guard(lambda: launch("batch")))
        button.pack(side="left", padx=6)
        model_buttons.append(button)

    def send():
        if feedback.get().strip():
            session.notify(feedback.get().strip())
            feedback.set("")

    if agent_server:
        ttk.Entry(side, textvariable=feedback).pack(fill="x", pady=3)
        ttk.Button(side, text="Send feedback to terminal agent", command=guard(send)).pack(fill="x")

    footer = ttk.Frame(root, padding=(8, 4))
    footer.grid(row=2, column=0, sticky="ew")
    notice = tk.StringVar()
    if model_slot is not None:
        def open_run_folder():
            import os
            import subprocess
            import sys
            if sys.platform == "win32":
                os.startfile(latest_run[0])
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(latest_run[0])])

        run_folder_button = ttk.Button(footer, text="Open run folder", command=guard(open_run_folder), state="disabled")
        run_folder_button.pack(side="right")
    ttk.Label(footer, textvariable=status, style="Status.TLabel", wraplength=825).pack(side="left", fill="x")

    def draw():
        if not canvas.winfo_exists():
            return
        path = session.paths[session.current]
        stat = path.stat()
        image_key = (path, stat.st_mtime_ns, stat.st_size)
        if image_key != view.get("source_key"):
            view["source_image"], _ = session.image()
            view["source_key"] = image_key
        image = view["source_image"]
        w, h = image.size
        x, y, cw, ch = view["crop"] or (0, 0, w, h)
        zoom_label.set(f"{max(w / cw, h / ch):.2f}x")
        width, height = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        scale = min(width / cw, height / ch)
        dw, dh = max(1, int(cw * scale)), max(1, int(ch * scale))
        left, top = (width - dw) // 2, (height - dh) // 2
        view["transform"] = (x, y, cw, ch, left, top, dw, dh)
        render_key = (image_key, x, y, cw, ch, dw, dh)
        if render_key != view.get("render_key"):
            view["image"] = ImageTk.PhotoImage(
                image.crop((x, y, x + cw, y + ch)).resize((dw, dh), Image.Resampling.LANCZOS)
            )
            view["render_key"] = render_key
        canvas.delete("all")
        canvas.create_image(left, top, anchor="nw", image=view["image"])

        def display(px, py):
            return left + (px - x) * dw / cw, top + (py - y) * dh / ch

        prediction = shown_prediction()
        instances = prediction["instances"] if prediction else session.frame.instances
        sel_ann = selected()
        hover = view.get("hover")
        active_drag = None if prediction else view.get("active_drag")
        selected_rows = {int(r) for r in table.selection() if str(r).isdigit()}
        is_dirty = bool(session.frame.dirty or prediction)
        state_tag = prediction["slot"] if prediction else ("draft" if is_dirty else "saved ✓")

        for index, ann in enumerate(instances):
            ann_id = ann.get("id") or f"inst-{index + 1}"
            sel_id = (sel_ann.get("id") or f"inst-{selected_index() + 1}") if sel_ann is not None else None
            is_sel_inst = sel_id is not None and ann_id == sel_id
            x1, y1, x2, y2 = ann["bbox"]
            if not single_animal:
                bx1, by1 = display(x1, y1)
                bx2, by2 = display(x2, y2)
                box_color = "#facc15" if is_sel_inst else "#eab308"
                dash_pat = () if (is_sel_inst or not is_dirty) else (6, 3)
                line_w = 3 if is_sel_inst else 2
                # Dark halo rectangle + styled foreground rectangle (solid when selected/saved, dashed when unselected draft)
                canvas.create_rectangle(bx1, by1, bx2, by2, outline="#0f172a", width=line_w + 2)
                canvas.create_rectangle(bx1, by1, bx2, by2, outline=box_color, width=line_w, dash=dash_pat)
                lbl_txt = f"#{index + 1} {project.classes[ann['class_id']]} [{state_tag}]"
                canvas.create_text(bx1 + 1, by1 - 1, text=lbl_txt, fill="#0f172a", anchor="sw", font=("Segoe UI", 9, "bold"))
                canvas.create_text(bx1, by1 - 2, text=lbl_txt, fill=box_color, anchor="sw", font=("Segoe UI", 9, "bold"))
                for cname, (cx, cy) in (("nw", (bx1, by1)), ("ne", (bx2, by1)), ("sw", (bx1, by2)), ("se", (bx2, by2))):
                    is_hov_corner = (hover and hover[0] == "box_corner" and hover[1] == ann_id and hover[2] == cname) or (
                        active_drag and active_drag.get("kind") == "box_corner" and active_drag.get("instance_id") == ann_id and active_drag.get("corner") == cname
                    )
                    r = 6 if is_hov_corner else (4 if is_sel_inst else 0)
                    if r:
                        canvas.create_rectangle(
                            cx - r, cy - r, cx + r, cy + r,
                            fill="#fde047" if is_hov_corner else box_color,
                            outline="#0f172a", width=1,
                        )
            for pt_idx, p in enumerate(ann["points"]):
                if p["x"] is None or not (x <= p["x"] < x + cw and y <= p["y"] < y + ch):
                    continue
                px, py = display(p["x"], p["y"])
                is_hov_pt = (hover and hover[0] == "point" and hover[1] == ann_id and hover[2] == pt_idx) or (
                    active_drag and active_drag.get("kind") == "point" and active_drag.get("instance_id") == ann_id and active_drag.get("point_index") == pt_idx
                )
                is_sel_pt = is_sel_inst and pt_idx in selected_rows
                color = "#fde047" if is_hov_pt else ("#38bdf8" if p["visibility"] == 2 else "#f97316")
                if is_hov_pt or is_sel_pt:
                    ring_r = 11 if is_hov_pt else 8
                    canvas.create_oval(
                        px - ring_r, py - ring_r, px + ring_r, py + ring_r,
                        outline="#0f172a", width=4,
                    )
                    canvas.create_oval(
                        px - ring_r, py - ring_r, px + ring_r, py + ring_r,
                        outline="#fde047" if is_hov_pt else "#ffffff",
                        width=2,
                    )
                # Distinguish visible (v=2, solid crosshair) vs occluded (v=1, dashed crosshair + diamond) without relying on color alone
                pt_dash = () if p["visibility"] == 2 else (3, 2)
                canvas.create_line(px - 7, py, px + 7, py, fill="#0f172a", width=4)
                canvas.create_line(px, py - 7, px, py + 7, fill="#0f172a", width=4)
                canvas.create_line(px - 7, py, px + 7, py, fill=color, width=3 if is_hov_pt else 2, dash=pt_dash)
                canvas.create_line(px, py - 7, px, py + 7, fill=color, width=3 if is_hov_pt else 2, dash=pt_dash)
                if p["visibility"] == 1:
                    canvas.create_polygon(px, py - 4, px + 4, py, px, py + 4, px - 4, py, outline=color, fill="", width=1)
                pt_label = p["name"] if p["visibility"] == 2 else f"{p['name']} (occ)"
                canvas.create_text(
                    px + 10, py - 8,
                    text=pt_label,
                    anchor="sw",
                    fill="#0f172a",
                    font=("Segoe UI", 9, "bold"),
                )
                canvas.create_text(
                    px + 9, py - 9,
                    text=pt_label,
                    anchor="sw",
                    fill=color,
                    font=("Segoe UI", 9, "bold") if (is_hov_pt or is_sel_pt) else ("Segoe UI", 9),
                )

        rb = view.get("rubberband")
        if rb:
            rx1, ry1 = display(rb[0], rb[1])
            rx2, ry2 = display(rb[2], rb[3])
            canvas.create_rectangle(rx1, ry1, rx2, ry2, outline="#38bdf8", width=2, dash=(5, 3))

        # Update external readout strip so guides and hover readouts never obscure the measured image
        hud_text = None
        if active_drag and active_drag.get("kind") == "point":
            hud_text = (
                f"Dragging {active_drag['point_name']} ({active_drag['class_name']}) → "
                f"({active_drag['xy'][0]:.1f}, {active_drag['xy'][1]:.1f}) px"
            )
        elif active_drag and active_drag.get("kind") == "box_corner":
            b = active_drag["bbox"]
            hud_text = f"Resizing box ({active_drag['class_name']}) → [{b[0]:.0f}, {b[1]:.0f}, {b[2]:.0f}, {b[3]:.0f}] px"
        elif hover and hover[0] == "point":
            _, h_id, h_idx = hover
            h_ann = next((a for idx, a in enumerate(instances) if (a.get("id") or f"inst-{idx + 1}") == h_id), None)
            if h_ann and 0 <= h_idx < len(h_ann["points"]):
                hp = h_ann["points"][h_idx]
                if hp["x"] is not None:
                    hud_text = (
                        f"Hover: {project.classes[h_ann['class_id']]} · {hp['name']} "
                        f"({hp['x']:.1f}, {hp['y']:.1f} px, v={hp['visibility']}) — drag to move"
                    )
        elif hover and hover[0] == "box_corner":
            _, h_id, cname = hover
            h_ann = next((a for idx, a in enumerate(instances) if (a.get("id") or f"inst-{idx + 1}") == h_id), None)
            if h_ann:
                hud_text = f"Hover: {project.classes[h_ann['class_id']]} box ({cname.upper()}) — drag corner to resize"
        if hud_text:
            hover_readout_var.set(hud_text)
        elif prediction:
            hover_readout_var.set(f"{prediction['slot']} preview · Drag any landmark or box corner to correct & auto-save")
        else:
            hover_readout_var.set(
                f"Frame: {session.current}  |  Instances: {len(session.frame.instances)}  |  Hover any landmark crosshair or box handle to inspect or drag."
            )

    def source_xy(event):
        if not view["transform"]:
            return None
        x, y, cw, ch, left, top, dw, dh = view["transform"]
        if not left <= event.x < left + dw or not top <= event.y < top + dh:
            return None
        return [
            min(session.frame.size[0] - 1, max(0.0, x + (event.x - left) * cw / dw)),
            min(session.frame.size[1] - 1, max(0.0, y + (event.y - top) * ch / dh)),
        ]

    def clamped_source_xy(event):
        if not view["transform"]:
            return None
        x, y, cw, ch, left, top, dw, dh = view["transform"]
        cx = min(left + dw - 1, max(left, event.x))
        cy = min(top + dh - 1, max(top, event.y))
        return [
            min(session.frame.size[0] - 1, max(0.0, x + (cx - left) * cw / dw)),
            min(session.frame.size[1] - 1, max(0.0, y + (cy - top) * ch / dh)),
        ]

    def hit_test_canvas(event):
        if not view["transform"]:
            return None
        x, y, cw, ch, left, top, dw, dh = view["transform"]
        if not left <= event.x < left + dw or not top <= event.y < top + dh:
            return None
        instances = displayed_instances()
        sel_ann = selected()
        sel_id = (sel_ann.get("id") or f"inst-{selected_index() + 1}") if sel_ann is not None else None
        best_pt = None
        best_dist = 13.0
        for idx, ann in enumerate(instances):
            ann_id = ann.get("id") or f"inst-{idx + 1}"
            is_sel = sel_id is not None and ann_id == sel_id
            for pt_idx, p in enumerate(ann["points"]):
                if p["x"] is None or not (x <= p["x"] < x + cw and y <= p["y"] < y + ch):
                    continue
                px = left + (p["x"] - x) * dw / cw
                py = top + (p["y"] - y) * dh / ch
                dist = ((event.x - px) ** 2 + (event.y - py) ** 2) ** 0.5
                score = dist - (1.5 if is_sel else 0.0)
                if dist <= 12.0 and score < best_dist:
                    best_dist = score
                    best_pt = ("point", ann_id, pt_idx)
        if best_pt is not None and mode.get() != "crop":
            return best_pt
        if not single_animal and mode.get() in ("point", "box"):
            best_corner = None
            best_c_dist = 11.0
            for idx, ann in enumerate(instances):
                ann_id = ann.get("id") or f"inst-{idx + 1}"
                x1, y1, x2, y2 = ann["bbox"]
                bx1 = left + (x1 - x) * dw / cw
                by1 = top + (y1 - y) * dh / ch
                bx2 = left + (x2 - x) * dw / cw
                by2 = top + (y2 - y) * dh / ch
                for cname, (cx, cy) in (("nw", (bx1, by1)), ("ne", (bx2, by1)), ("sw", (bx1, by2)), ("se", (bx2, by2))):
                    dist = ((event.x - cx) ** 2 + (event.y - cy) ** 2) ** 0.5
                    if dist <= 10.0 and dist < best_c_dist:
                        best_c_dist = dist
                        best_corner = ("box_corner", ann_id, cname)
            if best_corner is not None:
                return best_corner
        return None

    def hover_move(event):
        if view.get("active_drag") or view.get("pan"):
            return
        hit = hit_test_canvas(event)
        if hit != view.get("hover"):
            view["hover"] = hit
            canvas.configure(cursor="hand2" if hit else "")
            draw()

    def hover_leave(_event):
        if view.get("hover") is not None and not view.get("active_drag"):
            view["hover"] = None
            canvas.configure(cursor="")
            draw()

    def press(event):
        view["active_drag"] = None
        view["rubberband"] = None
        hit = hit_test_canvas(event)
        if hit and shown_prediction() and mode.get() != "crop":
            instances = displayed_instances()
            match_idx = next(
                (idx for idx, a in enumerate(instances) if (a.get("id") or f"inst-{idx + 1}") == hit[1]),
                0,
            )
            if adopt_shown_prediction(select_index=match_idx):
                hit = (hit[0], session.frame.instances[match_idx]["id"], hit[2])
        if hit and hit[0] == "point" and mode.get() != "crop":
            _, inst_id, pt_idx = hit
            ann = next((a for a in session.frame.instances if a["id"] == inst_id), None)
            if ann is not None:
                label_val = f"{ann['id']} | {project.classes[ann['class_id']]}"
                if selected_instance.get() != label_val:
                    selected_instance.set(label_val)
                    refresh_rows()
                if table.exists(str(pt_idx)):
                    table.selection_set(str(pt_idx))
                    table.see(str(pt_idx))
                p = ann["points"][pt_idx]
                vis_val = p["visibility"] or int(visibility.get()[0]) or 2
                visibility.set(["0 unknown", "1 occluded (estimated)", "2 visible"][vis_val])
                view["active_drag"] = dict(
                    kind="point",
                    instance_id=ann["id"],
                    point_index=pt_idx,
                    point_name=p["name"],
                    class_name=project.classes[ann["class_id"]],
                    visibility=vis_val,
                    orig_xy=(p["x"], p["y"]),
                    xy=[p["x"], p["y"]],
                )
                view["drag"] = None
                canvas.configure(cursor="fleur")
                draw()
                return
        if hit and hit[0] == "box_corner" and not single_animal and mode.get() != "crop":
            _, inst_id, cname = hit
            ann = next((a for a in session.frame.instances if a["id"] == inst_id), None)
            if ann is not None:
                label_val = f"{ann['id']} | {project.classes[ann['class_id']]}"
                if selected_instance.get() != label_val:
                    selected_instance.set(label_val)
                    refresh_rows()
                view["active_drag"] = dict(
                    kind="box_corner",
                    instance_id=ann["id"],
                    corner=cname,
                    class_name=project.classes[ann["class_id"]],
                    orig_bbox=list(ann["bbox"]),
                    bbox=list(ann["bbox"]),
                )
                view["drag"] = None
                canvas.configure(cursor="fleur")
                draw()
                return
        if shown_prediction() and mode.get() == "point" and table.selection():
            adopt_shown_prediction(select_index=selected_index())
        elif shown_prediction() and mode.get() != "crop":
            return
        view["drag"] = source_xy(event)

    def drag_move(event):
        active = view.get("active_drag")
        if active:
            xy = clamped_source_xy(event)
            if xy is None:
                return
            ann = next((a for a in session.frame.instances if a["id"] == active["instance_id"]), None)
            if ann is None:
                return
            if active["kind"] == "point":
                pt_idx = active["point_index"]
                ann["points"][pt_idx]["x"] = xy[0]
                ann["points"][pt_idx]["y"] = xy[1]
                active["xy"] = xy
                if table.exists(str(pt_idx)):
                    table.item(str(pt_idx), values=(f"{xy[0]:.1f}, {xy[1]:.1f}", active["visibility"]))
                draw()
            elif active["kind"] == "box_corner":
                x1, y1, x2, y2 = active["orig_bbox"]
                cname = active["corner"]
                if "w" in cname:
                    x1 = min(xy[0], x2 - 2.0)
                if "e" in cname:
                    x2 = max(xy[0], x1 + 2.0)
                if "n" in cname:
                    y1 = min(xy[1], y2 - 2.0)
                if "s" in cname:
                    y2 = max(xy[1], y1 + 2.0)
                ann["bbox"] = [x1, y1, x2, y2]
                active["bbox"] = [x1, y1, x2, y2]
                draw()
            return
        start_xy = view.get("drag")
        if start_xy is not None and mode.get() in ("crop", "box"):
            xy = clamped_source_xy(event)
            if xy is not None:
                view["rubberband"] = [
                    min(start_xy[0], xy[0]),
                    min(start_xy[1], xy[1]),
                    max(start_xy[0], xy[0]),
                    max(start_xy[1], xy[1]),
                ]
                draw()

    def release(event):
        active = view.get("active_drag")
        view["active_drag"] = None
        view["rubberband"] = None
        if active:
            xy = clamped_source_xy(event) or active.get("xy")
            canvas.configure(cursor="hand2")
            if active["kind"] == "point" and xy is not None:
                ox, oy = active["orig_xy"]
                if ox is None or oy is None or abs(xy[0] - ox) > 1e-6 or abs(xy[1] - oy) > 1e-6:
                    session.operator_edit(
                        active["instance_id"],
                        active["point_index"],
                        xy[0],
                        xy[1],
                        active["visibility"],
                    )
                    refresh_rows()
                    auto_save_correction(
                        f"Moved {active['point_name']} ({active['class_name']}) to ({xy[0]:.1f}, {xy[1]:.1f})"
                    )
                else:
                    refresh_rows()
                    status.set(f"Selected {active['point_name']} ({active['class_name']}). Drag to move or change visibility.")
            elif active["kind"] == "box_corner":
                ann = next((a for a in session.frame.instances if a["id"] == active["instance_id"]), None)
                if ann is not None and ann["bbox"] != active["orig_bbox"]:
                    checked = validate_instance(deepcopy(ann), project, session.frame.size)
                    session.frame.instances[session.frame.instances.index(ann)] = checked
                    session.changed("operator_box")
                    refresh_rows()
                    b = checked["bbox"]
                    auto_save_correction(
                        f"Updated {active['class_name']} box to [{b[0]:.1f}, {b[1]:.1f}, {b[2]:.1f}, {b[3]:.1f}]"
                    )
                else:
                    draw()
            return
        xy = source_xy(event)
        start_xy = view["drag"]
        view["drag"] = None
        if xy is None or start_xy is None:
            draw()
            return
        if mode.get() == "point":
            ann = selected()
            rows = table.selection()
            if ann and rows and not shown_prediction():
                v = int(visibility.get()[0]) or 2
                pt_idx = int(rows[0])
                session.operator_edit(ann["id"], pt_idx, *xy, v)
                refresh_rows()
                auto_save_correction(
                    f"Placed {ann['points'][pt_idx]['name']} at ({xy[0]:.1f}, {xy[1]:.1f})"
                )
        else:
            x1, y1 = min(xy[0], start_xy[0]), min(xy[1], start_xy[1])
            x2, y2 = max(xy[0], start_xy[0]), max(xy[1], start_xy[1])
            if x2 - x1 < 2 or y2 - y1 < 2:
                draw()
                return
            if mode.get() == "crop":
                view["crop"] = [
                    int(x1),
                    int(y1),
                    max(1, int(x2) - int(x1) + 1),
                    max(1, int(y2) - int(y1) + 1),
                ]
                draw()
            else:
                old = selected() if not shown_prediction() else None
                ann = (
                    deepcopy(old)
                    if old
                    else dict(
                        id=uuid.uuid4().hex[:12],
                        class_id=int(chosen_class.get().split(":")[0]),
                        points=[
                            dict(name=n, x=None, y=None, visibility=0) for n in project.keypoints
                        ],
                    )
                )
                ann["bbox"] = [x1, y1, x2, y2]
                checked = validate_instance(ann, project, session.frame.size)
                if old:
                    session.frame.instances[session.frame.instances.index(old)] = checked
                else:
                    session.frame.instances.append(checked)
                selected_instance.set(checked["id"] + " | " + project.classes[checked["class_id"]])
                session.changed("operator_box")
                sync_instance_picker()
                refresh_rows()
                auto_save_correction("Updated bounding box")

    canvas.bind("<Motion>", guard(hover_move))
    canvas.bind("<Leave>", guard(hover_leave))
    canvas.bind("<ButtonPress-1>", guard(press))
    canvas.bind("<B1-Motion>", guard(drag_move))
    canvas.bind("<ButtonRelease-1>", guard(release))
    canvas.bind("<Configure>", guard(lambda _e: draw()))

    def wheel(event):
        anchor = source_xy(event)
        delta = getattr(event, "delta", 0)
        if anchor is not None and delta:
            zoom(2 if delta > 0 else 0.5, anchor)

    def pan_start(event):
        view["pan"] = (event.x, event.y, view["transform"])
        view["drag"] = None

    def pan_move(event):
        pan = view.get("pan")
        if not pan or not pan[2]:
            return
        sx, sy, transform = pan
        x, y, cw, ch, _left, _top, dw, dh = transform
        w, h = session.frame.size
        view["crop"] = [
            min(w - cw, max(0, round(x - (event.x - sx) * cw / dw))),
            min(h - ch, max(0, round(y - (event.y - sy) * ch / dh))),
            cw,
            ch,
        ]
        draw()

    canvas.bind("<MouseWheel>", guard(wheel))
    canvas.bind("<ButtonPress-2>", guard(pan_start))
    canvas.bind("<B2-Motion>", guard(pan_move))
    canvas.bind("<ButtonRelease-2>", lambda _e: view.pop("pan", None))
    canvas.bind("<ButtonPress-3>", guard(pan_start))
    canvas.bind("<B3-Motion>", guard(pan_move))
    canvas.bind("<ButtonRelease-3>", lambda _e: view.pop("pan", None))

    def poll():
        try:
            while not prediction_events.empty():
                event, payload = prediction_events.get_nowait()
                if event == "run":
                    latest_run[0] = payload
                    run_folder_button.configure(state="normal")
                elif event == "prediction":
                    predictions[payload["frame"], payload["slot"]] = payload
                    if auto_show_prediction[0]:
                        op_status_var.set(prediction_outcome(payload))
                    if payload["frame"] == session.current:
                        if auto_show_prediction[0] and not view.get("active_drag"):
                            comparison_layer.set(payload["slot"])
                            if view["crop"]:
                                x, y, width, height = view["crop"]
                                if any(not (x <= point["x"] < x + width and y <= point["y"] < y + height)
                                       for instance in payload["instances"] for point in instance["points"]
                                       if point["x"] is not None):
                                    view["crop"] = None
                        refresh_comparison()
                        sync_instance_picker()
                        refresh_rows()
                elif event == "progress" and not prediction_stop.is_set():
                    index, total, name = payload
                    batch_label.set(f"Predicting {index}/{total} · {name}")
                    op_status_var.set(f"Predicting frame {index} of {total}. You can review earlier results.")
                elif event == "error":
                    name, error = payload
                    if not auto_show_prediction[0]:
                        op_status_var.set(f"Prediction stopped on {name}. See Raw output or open the run folder.")
                    status.set(f"Prediction stopped on {name} · {error}")
                elif event == "failed":
                    op_status_var.set(f"Preview could not start: {payload[:165]}")
                    status.set(payload)
                elif event == "finished":
                    state, count, folder = payload
                    batch_label.set(f"{state.capitalize()} · {count} frame(s) · {folder.name[:8]}")
                    if state == "stopped" or (state == "completed" and not auto_show_prediction[0]):
                        op_status_var.set(f"{state.capitalize()} · {count} frame result(s).")
                    if state != "error":
                        status.set("Results and metrics saved. Open the run folder to inspect or export them.")
            while not results.empty():
                item = results.get_nowait()
                role, text = item[0], item[1]
                kind = item[2] if len(item) > 2 else None
                append_chat(role, text)
                history.append(dict(role="assistant", content=text))
                if role == "Model" and kind == "revise":
                    with session.lock:
                        sync_instance_picker()
                        refresh_rows()
                        auto_save_correction("Revised landmarks")
                else:
                    status.set("Response received." if role == "Model" else text)
                    op_status_var.set("Response received." if role == "Model" else text)
            if worker["thread"] is not None and not worker["thread"].is_alive():
                worker["thread"] = None
                for button in model_buttons:
                    button.configure(state="normal" if client else "disabled")
            if worker["closing"] and worker["thread"] is None:
                finish_close()
                return
            with session.lock:
                epoch = (session.current, session.frame.revision)
                if epoch != view["epoch"]:
                    if view["epoch"] and epoch[0] != view["epoch"][0]:
                        view["crop"] = None
                    refresh_comparison()
                    view["epoch"] = epoch
                    frame_name.set(session.current)
                    sync_instance_picker()
                    refresh_rows()
                    if on_context_change:
                        on_context_change()
                notice.set(session.notice)
                n_inst = len(session.frame.instances)
                frame_summary_var.set(
                    f"{session.frame.size[0]} × {session.frame.size[1]} px · {len(project.keypoints)} landmarks"
                )
                if worker["thread"] is not None:
                    review_state_var.set("Predicting…")
                elif prediction := shown_prediction():
                    if prediction["status"] == "error":
                        review_state_var.set(f"{prediction['slot']} · Preview failed")
                    else:
                        count = landmark_count(prediction)
                        review_state_var.set(f"{prediction['slot']} · {count} landmark{'s' if count != 1 else ''}")
                elif session.frame.dirty:
                    review_state_var.set(f"Draft · {n_inst} instances")
                elif n_inst > 0:
                    review_state_var.set(f"Saved · {n_inst} instances")
                else:
                    review_state_var.set("No saved instances")
                progress = session.frame_progress.get(session.current, {})
                animal_label.set(
                    f"Detected: {progress.get('detected', '—')} · Annotated: {n_inst} "
                    f"· Maximum: {session.maximum_animals or expected.get()}"
                    + (" · Needs review: " + progress["error"] if progress.get("error") else "")
                    + (
                        " · Review: " + progress["review"]["findings"]
                        if progress.get("review")
                        else ""
                    )
                )
                batch = session.batch_status()
                if batch:
                    batch_label.set(
                        f"Batch {batch['phase']}: {batch['elapsed_seconds']:.1f}s · "
                        f"{batch['completed']} completed / {batch['failed']} incomplete or failed"
                    )
                remaining = max(0, int(session.delegated_until - time.monotonic()))
                limits.set(
                    ("Active" if session.active else "Stopped")
                    + " · "
                    + (
                        (
                            "Delegation armed; batch timer stopped"
                            if batch and not batch["running"]
                            else f"Authorization limit: {remaining}s / {session.actions_left} actions left"
                        )
                        if remaining and session.actions_left
                        else "Supervised saves"
                    )
                )
        except Exception as exc:
            status.set(str(exc))
        poll_job[0] = root.after(300, poll)

    def close():
        prediction_stop.set()
        with session.lock:
            session.active = False
            session.terminated = True
            session.cancel_generation += 1
            worker["closing"] = True
        if worker["thread"] is not None:
            status.set(
                "Closing: waiting for the current model request to finish; its response will be discarded."
            )
        else:
            finish_close()

    def finish_close():
        for job in (timing_job[0], poll_job[0]):
            if job:
                root.after_cancel(job)
        for event, binding in touch_bindings:
            event_host.unbind(event, binding)
        human_timer.close()
        session.log("closed", dict(saved_count=session.saved_count))
        if server:
            threading.Thread(target=server.shutdown, daemon=True).start()
        root.destroy()

    if client is None:
        for control in model_buttons:
            control.configure(state="disabled")
    poll()
    if parent is not None:
        from types import SimpleNamespace
        def set_model(new_settings):
            nonlocal client, settings
            if worker["thread"] is not None:
                raise AnnotationError("Wait for the keypoint request to finish before changing models.")
            new_client = create_client(new_settings, project)
            client, settings = new_client, new_settings
            history.clear()
            for control in model_buttons:
                control.configure(state="normal" if client else "disabled")
            connection_text.set(_format_connection_text(client, settings))
            op_status_var.set("Ready to preview this frame." if client else "Preview requires a connected model (manual editing is active).")
            status.set("Model connection updated: " + (settings.model or "manual mode"))
            if on_context_change:
                on_context_change()
        return SimpleNamespace(widget=root, session=session, close=close,
                               set_model=set_model, busy=lambda: worker["thread"] is not None,
                               switch_button=switch_btn)
    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()
    if server:
        server.server_close()


def main(argv=None):
    """Entry point: python -m annotator [init|check|models|gui ...] or python annotate.py gui PROJECT."""
    from .cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
