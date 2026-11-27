"""Native keypoint workspace with two independent model connections."""
from dataclasses import asdict
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from . import STUDIO_TITLE
from .annotation_project import Project, ModelSettings, write_config, AnnotationError
from .model_dialog import MODEL_SLOTS, ModelDialog
from .model_factory import create_client
from .runtime import default_state_dir, legacy_state_dir
from .ui_theme import CHARCOAL_BG, ScrollablePanel, apply_studio_theme, style_focusable_widget


class Workspace:
    def __init__(self, root, project=None, state_dir=None):
        self.root = root
        self.state_dir = Path(state_dir or default_state_dir()).resolve()
        self.keypoint = None
        self.dialog = None
        self.connections = {slot: ModelSettings() for slot in MODEL_SLOTS}
        self.active_model = tk.StringVar(value=MODEL_SLOTS[0])
        self.selected_model = MODEL_SLOTS[0]
        self.has_saved_models = False
        self.setup_error = ""
        self.root.title(STUDIO_TITLE)
        self.root.geometry("1240x850")
        self.root.minsize(1060, 740)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        apply_studio_theme(root)

        header = ttk.Frame(root, padding=(18, 10), style="AppHeader.TFrame")
        header.grid(row=0, column=0, sticky="ew")
        title_row = ttk.Frame(header)
        title_row.pack(fill="x")
        ttk.Label(title_row, text="Keypoint Studio", style="AppTitle.TLabel").pack(side="left")
        ttk.Button(title_row, text="Models & downloads", command=self.models).pack(side="right")
        self.header_context = tk.StringVar()
        ttk.Label(title_row, textvariable=self.header_context, style="AppContext.TLabel", width=44).pack(side="left", padx=14)
        model_row = ttk.Frame(header)
        model_row.pack(fill="x", pady=(8, 0))
        ttk.Label(model_row, text="Active model", style="Section.TLabel").pack(side="left", padx=(0, 10))
        self.model_buttons = {}
        for model in (*MODEL_SLOTS, "Manual"):
            button = ttk.Radiobutton(model_row, text=model, value=model, variable=self.active_model,
                                     command=self.select_model, style="Model.TRadiobutton")
            button.pack(side="left", padx=(0, 4))
            self.model_buttons[model] = button
        self.model_context = tk.StringVar()
        ttk.Label(model_row, textvariable=self.model_context, style="Muted.TLabel", width=65).pack(side="left", padx=(9, 0))

        self.pose_host = ttk.Frame(root)
        self.pose_host.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 10))

        self.switch_project_btn = None
        self.load_connections()
        self.build_welcome()
        self.update_header_context()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        if project:
            self.load_keypoints(project)

    def update_header_context(self):
        if self.keypoint:
            project = self.keypoint.session.project
            count = len(project.frames)
            self.header_context.set(f"{project.name}  /  {count} {'frame' if count == 1 else 'frames'}")
        else:
            self.header_context.set("No project open")
        model = self.current_connection.model
        self.model_context.set("Manual editing" if self.selected_model == "Manual" else
                               model or "Add a connection in Models & downloads")

    @property
    def current_connection(self):
        return self.connections.get(self.selected_model, ModelSettings())

    def build_welcome(self):
        self.welcome = ttk.Frame(self.pose_host, padding=10)
        self.welcome.pack(fill="both", expand=True)
        self.welcome.columnconfigure(0, weight=3)
        self.welcome.columnconfigure(1, weight=1)
        self.welcome.rowconfigure(1, weight=1)
        ttk.Label(self.welcome, text="Image preview", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))
        empty_canvas = tk.Canvas(self.welcome, background=CHARCOAL_BG, highlightthickness=2, highlightbackground="#334155", highlightcolor="#1d4ed8")
        empty_canvas.grid(row=1, column=0, sticky="nsew")
        empty_canvas.create_text(
            28, 32, anchor="nw",
            text="Open a project to view a frame",
            fill="#e6edf3", font=("Segoe UI", 12, "bold"),
        )
        empty_canvas.create_text(
            28, 62, anchor="nw",
            text="Choose an image or folder to get started.",
            fill="#cbd5e1", font=("Segoe UI", 10),
        )
        setup_host = ttk.Frame(self.welcome, padding=(14, 0, 2, 0))
        setup_host.grid(row=0, column=1, rowspan=2, sticky="nsew")
        setup_footer = ttk.Frame(setup_host)
        setup_footer.pack(side="bottom", fill="x", pady=(6, 0))
        setup_panel = ScrollablePanel(setup_host)
        setup_panel.pack(fill="both", expand=True)
        setup = setup_panel.body
        ttk.Label(setup, text="Set up keypoints", style="PanelHeading.TLabel").pack(anchor="w")
        ttk.Label(
            setup,
            text="Load a YOLO pose project or create one from your own images.",
            style="Body.TLabel",
            wraplength=345,
        ).pack(anchor="w", pady=(6, 14))
        ttk.Button(setup, text="Open keypoint project", command=self.choose_project).pack(fill="x")
        ttk.Separator(setup).pack(fill="x", pady=16)
        ttk.Label(setup, text="Create a project", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        self.folder = tk.StringVar()
        self.names = tk.StringVar(value="nose,left_ear,right_ear,tail_base")
        self.classes = tk.StringVar(value="mouse")
        self.max_instances = tk.StringVar()
        ttk.Label(setup, text="Image or folder").pack(anchor="w")
        row = ttk.Frame(setup)
        row.pack(fill="x", pady=4)
        ttk.Entry(row, textvariable=self.folder, width=27).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Image…", command=self.browse_image).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="Folder…", command=self.browse_images).pack(side="left", padx=(6, 0))
        for label, variable in (("Landmarks (in order)", self.names), ("Classes", self.classes)):
            ttk.Label(setup, text=label).pack(anchor="w", pady=(6, 0))
            ttk.Entry(setup, textvariable=variable, width=35).pack(fill="x", pady=2)
        ttk.Label(setup, text="Max instances per image (optional)").pack(anchor="w", pady=(6, 0))
        ttk.Spinbox(setup, from_=1, to=32, textvariable=self.max_instances, width=6).pack(anchor="w", pady=2)
        ttk.Label(setup, text="Landmark instructions (optional)").pack(anchor="w", pady=(6, 0))
        self.instructions = tk.Text(setup, height=2, width=35, wrap="word", font=("Segoe UI", 9))
        style_focusable_widget(self.instructions)
        self.instructions.pack(fill="x", pady=2)
        ttk.Label(setup, text="Use commas between names. Choose where to save your project config.", style="Muted.TLabel", wraplength=345).pack(anchor="w", pady=6)
        self.pose_status = tk.StringVar(value=self.setup_error)
        ttk.Label(setup_footer, textvariable=self.pose_status, style="Status.TLabel", wraplength=345).pack(anchor="w")
        ttk.Button(setup_footer, text="Create project", style="Accent.TButton", command=self.create_project).pack(fill="x")

    def browse_images(self):
        path = filedialog.askdirectory(parent=self.root)
        if path:
            self.folder.set(path)

    def browse_image(self):
        from .annotation_project import IMAGE_SUFFIXES
        formats = " ".join("*" + ext for ext in sorted(IMAGE_SUFFIXES))
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("Images", formats), ("All files", "*")])
        if path:
            self.folder.set(path)

    def choose_project(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("Annotation project", "*.json")])
        if path:
            self.try_load(path)

    def try_load(self, path):
        try:
            self.load_keypoints(path)
        except Exception as exc:
            self.pose_status.set(str(exc))

    def create_project(self):
        try:
            from .annotation_project import _names, _classes, IMAGE_SUFFIXES
            source = Path(self.folder.get()).expanduser().resolve()
            if not self.folder.get().strip() or not source.exists():
                raise AnnotationError("Choose an image or an image folder first.")
            image_file = source.name if source.is_file() else None
            folder = source.parent if image_file else source
            names = _names(self.names.get())
            classes = _classes(self.classes.get())
            limit = self.max_instances.get().strip()
            if limit and (not limit.isascii() or not limit.isdecimal() or not 1 <= int(limit) <= 32):
                raise AnnotationError("Max instances per image must be an integer from 1 to 32.")
            if not any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in ((source,) if image_file else folder.iterdir())):
                raise AnnotationError("No supported images in the selected folder.")
            selected = filedialog.asksaveasfilename(parent=self.root, initialdir=folder, defaultextension=".json",
                initialfile=(source.stem + ".annotator.json") if image_file else "annotator.json",
                filetypes=[("Keypoint project", "*.json")])
            if not selected:
                return
            from os.path import relpath
            config = Path(selected).resolve()
            try:
                image_dir = relpath(folder, config.parent)
            except ValueError:
                image_dir = str(folder)
            label_dir = "labels" if config.name == "annotator.json" else f"{config.stem}.labels"
            data = dict(kind="qwarf.annotator.project", schema_version=1, image_dir=image_dir,
                        label_dir=label_dir, keypoint_names=list(names), classes=classes,
                        instructions=self.instructions.get("1.0", "end-1c").strip())
            if image_file:
                data["image_file"] = image_file
            if limit:
                data["max_animals"] = int(limit)
            write_config(config, data)
            self.load_keypoints(config)
        except Exception as exc:
            self.pose_status.set(str(exc))

    def load_keypoints(self, path):
        from .annotation_gui import run
        project = Project.load(path)
        if self.keypoint and not self.switch_keypoint_project():
            return
        import_project_model = (not self.has_saved_models and not self.connections[MODEL_SLOTS[0]].endpoint
                                and project.model.endpoint)
        if import_project_model:
            try:
                create_client(project.model, project)
            except AnnotationError:
                self.pose_status.set("The project's model connection is invalid. Configure a local server in Models & downloads.")
            else:
                self.connections[MODEL_SLOTS[0]] = project.model
        handle = run(
            path,
            project=project,
            model=self.current_connection,
            parent=self.pose_host,
            model_slot=lambda: self.selected_model,
            runtime_profile=self.runtime_profile_for,
            switch_project_command=self.switch_keypoint_project,
            on_context_change=self.update_header_context,
        )
        self.keypoint = handle
        self.switch_project_btn = handle.switch_button
        self.welcome.pack_forget()
        self.update_header_context()

    def switch_keypoint_project(self):
        if not self.keypoint:
            return True
        if self.keypoint.busy():
            messagebox.showwarning("Keypoint request active", "Wait for or stop the current model request before switching projects.", parent=self.root)
            return False
        if any(frame.dirty for frame in self.keypoint.session.frames.values()) and not messagebox.askyesno(
                "Unsaved keypoint work", "Some keypoint edits have not been saved. Close this project and discard them?", parent=self.root):
            return False
        self.keypoint.close()
        self.keypoint = None
        self.switch_project_btn = None
        self.welcome.pack(fill="both", expand=True)
        self.update_header_context()
        return True

    @staticmethod
    def portable_settings(settings):
        data = asdict(settings)
        data.pop("api_key", None)
        return data

    def load_connections(self):
        path = self.state_dir / "connections.json"
        if not path.exists() and self.state_dir == default_state_dir():
            path = legacy_state_dir() / "connections.json"
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            slots = data.get("models", {MODEL_SLOTS[0]: data.get("Keypoints", {})})
            for slot in MODEL_SLOTS:
                settings = ModelSettings(**slots.get(slot, {}))
                create_client(settings, None)
                self.connections[slot] = settings
            active = data.get("active_model", MODEL_SLOTS[0])
            if active in (*MODEL_SLOTS, "Manual"):
                self.selected_model = active
                self.active_model.set(active)
            self.has_saved_models = "models" in data or bool(self.connections[MODEL_SLOTS[0]].endpoint)
        except (AnnotationError, AttributeError, OSError, ValueError, TypeError):
            self.setup_error = "A saved connection could not be loaded. Open Models & downloads to check the model settings."

    def save_connections(self, connections, active):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        temp = self.state_dir / "connections.pending"
        temp.write_text(json.dumps({
            "active_model": active,
            "models": {slot: self.portable_settings(settings) for slot, settings in connections.items()},
        }, indent=2), encoding="utf-8")
        temp.replace(self.state_dir / "connections.json")
        self.has_saved_models = True

    def select_model(self):
        selected = self.active_model.get()
        if selected == self.selected_model:
            return
        try:
            if self.keypoint and self.keypoint.busy():
                raise AnnotationError("Wait for the current preview or batch before switching models.")
            self.save_connections(self.connections, selected)
            self.selected_model = selected
            if self.keypoint:
                self.keypoint.set_model(self.current_connection)
            self.update_header_context()
        except (AnnotationError, OSError) as exc:
            self.active_model.set(self.selected_model)
            self.model_context.set(str(exc))

    def apply_model(self, target, settings):
        create_client(settings, None)
        if target == self.selected_model and self.keypoint and self.keypoint.busy():
            raise AnnotationError("Wait for the current model request before changing this connection.")
        updated = self.connections | {target: settings}
        self.save_connections(updated, self.selected_model)
        self.connections = updated
        if target == self.selected_model and self.keypoint:
            self.keypoint.set_model(settings)
        self.update_header_context()

    def runtime_profile_for(self, slot):
        if self.dialog and self.dialog.winfo_exists():
            return self.dialog.active_profiles.get(slot)
        return None

    def models(self):
        if self.dialog and self.dialog.winfo_exists():
            self.dialog.deiconify()
            self.dialog.lift()
            return
        self.dialog = ModelDialog(
            self.root, self.state_dir, self.connections, self.apply_model,
            workflow_busy=lambda: bool(self.keypoint and self.keypoint.busy()),
            active_slot=self.selected_model if self.selected_model in MODEL_SLOTS else MODEL_SLOTS[0],
        )

    def close(self):
        if self.dialog and self.dialog.winfo_exists() and self.dialog.python_installing:
            self.dialog.deiconify()
            self.dialog.lift()
            self.dialog.status.set("Transformers installation is in progress. Wait for verification before closing.")
            return
        if self.dialog and self.dialog.winfo_exists() and (self.dialog.process or self.dialog.installing):
            self.dialog.lift()
            self.dialog.status.set("Cancel the active download before closing the application.")
            return
        if self.keypoint and any(frame.dirty for frame in self.keypoint.session.frames.values()) and not messagebox.askyesno(
                "Unsaved keypoint work", "Some keypoint edits have not been saved. Close and discard them?", parent=self.root):
            return
        if self.keypoint:
            self.keypoint.close()
        def finish():
            if self.keypoint and self.keypoint.widget.winfo_exists():
                self.root.after(150, finish)
            elif self.dialog and self.dialog.winfo_exists() and self.dialog.managed_running():
                self.dialog.stop_managed()
                self.root.after(150, finish)
            else:
                self.root.destroy()
        finish()


def run(project=None, state_dir=None):
    root = tk.Tk()
    Workspace(root, project, state_dir)
    root.mainloop()
