"""Nonmodal model connection, capability readiness, and verified download controls."""
from dataclasses import replace
from pathlib import Path
import json
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import uuid

from . import STUDIO_TITLE
from .annotation_agent import LocalVision
from .annotation_project import ModelSettings
from .model_factory import ADAPTER_LABELS
from .model_download import inspect_repository, select_manifest
from . import llama_install
from .runtime import (
    CURATED_REPOSITORIES,
    PROFILE_NAMES,
    PYTORCH_BUILDS,
    ManagedRuntime,
    assess_profile_readiness,
    detect_runtime_defaults,
    discover_local_models,
    probe_python_environment,
    pytorch_build_options,
    pytorch_source,
    runtime_command,
    save_runtime_profile,
    transformers_install_commands,
    validate_windows_rocm_python,
)
from .ui_theme import ScrollablePanel, apply_studio_theme, style_focusable_widget

MODEL_SLOTS = ("Model A", "Model B")


class ModelDialog(tk.Toplevel):
    def __init__(self, parent, state_dir, connections, apply,
                 workflow_busy=lambda: False, active_slot="Model A"):
        super().__init__(parent)
        self.title(f"Models & downloads · {STUDIO_TITLE}")
        self.geometry("850x760")
        self.minsize(720, 610)
        apply_studio_theme(self)
        self.state_dir = Path(state_dir)
        self.apply = apply
        self.workflow_busy = workflow_busy
        self.runtimes = {name: ManagedRuntime() for name in MODEL_SLOTS}
        self.runtime_errors = set()
        self.pending_connections = {}
        self.pending_profiles = {}
        self.active_profiles = {}
        self.runtime_target = tk.StringVar(value=active_slot)
        self.runtime_states = {name: tk.StringVar() for name in MODEL_SLOTS}
        self.settings = dict(connections)
        self.discovered = discover_local_models(self.state_dir)
        self.target = tk.StringVar(value=active_slot)
        self.endpoint = tk.StringVar()
        self.alias = tk.StringVar()
        self.adapter = tk.StringVar(value="openai")
        self.key_env = tk.StringVar()
        self.structured = tk.BooleanVar(value=False)
        self.tokens = tk.StringVar(value="2048")
        self.repo = tk.StringVar(value="tencent/WeVisOne-VL-4B")
        self.format = tk.StringVar(value="Transformers")
        self.destination = tk.StringVar(value=str(self.state_dir / "models"))
        self.status = tk.StringVar(value="Connect a running local vision server, load a local model, or download weights.")
        self.connection_summaries = {name: tk.StringVar() for name in MODEL_SLOTS}
        self.capability_status = tk.StringVar()
        self.py_env_status = tk.StringVar(value="Check that your selected interpreter can load Transformers models.")
        self.pytorch_build = tk.StringVar()
        self.pytorch_hint = tk.StringVar(value="Detecting available GPUs…")
        self.python_installing = False
        self.info = None
        self.inspected_repo = None
        self.process = None
        self.inspection = False
        self.queue = queue.Queue()
        self.download_status = None
        self.log = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        summary_bar = ttk.Frame(self, padding=(14, 10), style="AppHeader.TFrame")
        summary_bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(summary_bar, text="Model connections", style="AppTitle.TLabel").pack(anchor="w", pady=(0, 8))
        slots = ttk.Frame(summary_bar)
        slots.pack(fill="x")
        slots.columnconfigure((0, 1), weight=1, uniform="slots")
        for index, name in enumerate(MODEL_SLOTS):
            slot = ttk.Frame(slots, padding=(10, 8), style="Card.TFrame")
            slot.grid(row=0, column=index, sticky="nsew", padx=(0, 6) if index == 0 else (6, 0))
            ttk.Label(slot, text=name, style="Section.TLabel").pack(anchor="w")
            ttk.Label(slot, textvariable=self.connection_summaries[name], style="Muted.TLabel", wraplength=300).pack(anchor="w")
            ttk.Label(slot, textvariable=self.runtime_states[name], style="Muted.TLabel", wraplength=300).pack(anchor="w")

        tabs = ttk.Notebook(self)
        tabs.grid(row=1, column=0, sticky="nsew", padx=12, pady=8)
        connect_host = ttk.Frame(tabs)
        connect_footer = ttk.Frame(connect_host, padding=(14, 6))
        connect_footer.pack(side="bottom", fill="x")
        connect_panel = ScrollablePanel(connect_host, padding=14)
        connect_panel.pack(fill="both", expand=True)
        connect = connect_panel.body
        acquire = ttk.Frame(tabs, padding=14)
        local_host = ttk.Frame(tabs)
        local_footer = ttk.Frame(local_host, padding=(14, 6))
        local_footer.pack(side="bottom", fill="x")
        local_panel = ScrollablePanel(local_host, padding=14)
        local_panel.pack(fill="both", expand=True)
        local = local_panel.body
        install_panel = ScrollablePanel(tabs, padding=14)
        install_tab = install_panel.body
        tabs.add(connect_host, text="Connect server")
        tabs.add(local_host, text="Run local model")
        tabs.add(acquire, text="Download models")
        tabs.add(install_panel, text="Install runtime")

        self.installing = False
        self.install_cancel = threading.Event()
        existing = self.discovered[PROFILE_NAMES[0]]["executable"]
        self.variant = tk.StringVar(value=llama_install.known_variant(existing) or "CPU")
        ttk.Label(install_tab, text="Install llama.cpp runtime for Windows x64", style="PanelHeading.TLabel").pack(anchor="w")
        if existing:
            ttk.Label(
                install_tab,
                text=f"Existing runtime identified: {existing} ({llama_install.known_variant(existing) or 'Custom build'}). Ready for use in Run local model.",
                style="Body.TLabel",
                wraplength=700,
            ).pack(anchor="w", pady=(6, 0))
        else:
            ttk.Label(
                install_tab,
                text="No llama-server executable detected yet. Choose a hardware variant below or browse to an existing binary in Run local model.",
                style="Muted.TLabel",
                wraplength=700,
            ).pack(anchor="w", pady=(6, 0))
        ttk.Label(
            install_tab,
            text=f"Official build {llama_install.RELEASE}. Choose Vulkan for AMD, CUDA for supported NVIDIA drivers, or CPU.",
            style="Body.TLabel",
            wraplength=700,
        ).pack(anchor="w", pady=8)
        self.llama_variant_picker = ttk.Combobox(install_tab, values=tuple(llama_install.BUNDLES),
                                                textvariable=self.variant, state="readonly", width=24)
        self.llama_variant_picker.pack(anchor="w")
        self.llama_variant_changed = False
        self.llama_variant_picker.bind("<<ComboboxSelected>>", self.mark_llama_variant_changed)
        row = ttk.Frame(install_tab)
        row.pack(anchor="w", pady=8)
        self.install_button = ttk.Button(row, text="Review runtime download…", command=self.install_runtime)
        self.install_button.pack(side="left")
        self.stop_install = ttk.Button(row, text="Cancel installation", command=self.install_cancel.set, state="disabled")
        self.stop_install.pack(side="left", padx=8)

        ttk.Separator(install_tab).pack(fill="x", pady=12)
        ttk.Label(install_tab, text="Transformers environment", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            install_tab,
            text="Choose a CPU, NVIDIA CUDA, or AMD ROCm build. You can also use an existing PyTorch installation.",
            style="Muted.TLabel",
            wraplength=700,
        ).pack(anchor="w", pady=(4, 6))
        py_row = ttk.Frame(install_tab)
        py_row.pack(fill="x", pady=4)
        ttk.Label(py_row, text="PyTorch build").pack(side="left", padx=(0, 8))
        builds = pytorch_build_options()
        self.pytorch_picker = ttk.Combobox(py_row, textvariable=self.pytorch_build, values=builds,
                                          state="readonly", width=22)
        self.pytorch_picker.pack(side="left")
        ttk.Label(install_tab, textvariable=self.pytorch_hint, style="Muted.TLabel", wraplength=650).pack(anchor="w")
        py_actions = ttk.Frame(install_tab)
        py_actions.pack(fill="x", pady=4)
        self.py_check_button = ttk.Button(py_actions, text="Check Python environment", command=self.check_python_env)
        self.py_check_button.pack(side="left")
        self.py_install_button = ttk.Button(py_actions, text="Install Transformers extra…", command=self.install_transformers_deps)
        self.py_install_button.pack(side="left", padx=8)
        ttk.Label(install_tab, textvariable=self.py_env_status, style="Body.TLabel", wraplength=700).pack(anchor="w", pady=6)

        self.runtime_profile = tk.StringVar(value="Custom")
        self.runtime_kind = tk.StringVar(value="llama.cpp")
        self.runtime_exe = tk.StringVar()
        self.runtime_model = tk.StringVar()
        self.runtime_projector = tk.StringVar()
        self.runtime_alias = tk.StringVar(value="local-vision")
        self.runtime_port = tk.StringVar(value="8081")
        self.runtime_device = tk.StringVar(value="cuda:0")
        self.runtime_adapter = tk.StringVar(value="openai")
        self.runtime_status = tk.StringVar(value="No managed model loaded.")

        ttk.Label(local, text="Run a model on this computer", style="PanelHeading.TLabel").pack(anchor="w", pady=(0, 6))
        profile_row = ttk.Frame(local)
        profile_row.pack(fill="x", pady=(0, 6))
        ttk.Label(profile_row, text="Model profile", width=18).pack(side="left")
        self.profile_picker = ttk.Combobox(profile_row, textvariable=self.runtime_profile, values=tuple(self.discovered), state="readonly")
        self.profile_picker.pack(side="left", fill="x", expand=True)
        self.profile_picker.bind("<<ComboboxSelected>>", lambda e: self.apply_runtime_profile())
        ttk.Button(profile_row, text="Detect local files", command=self.detect_local_files).pack(side="left", padx=(6, 0))
        ttk.Button(profile_row, text="Save profile", command=self.persist_current_profile).pack(side="left", padx=(6, 0))
        ttk.Button(profile_row, text="Save as…", command=self.save_profile_as).pack(side="left", padx=(6, 0))

        grid_top = ttk.Frame(local)
        grid_top.pack(fill="x", pady=2)
        grid_top.columnconfigure(1, weight=1)
        grid_top.columnconfigure(3, weight=1)
        ttk.Label(grid_top, text="Runtime", width=18).grid(row=0, column=0, sticky="w", pady=2)
        rt_cb = ttk.Combobox(grid_top, textvariable=self.runtime_kind, values=("llama.cpp", "Transformers"), state="readonly")
        rt_cb.grid(row=0, column=1, sticky="ew", padx=(0, 12), pady=2)
        ttk.Label(grid_top, text="Output adapter").grid(row=0, column=2, sticky="w", pady=2)
        self.adapter_picker(grid_top, self.runtime_adapter).grid(row=0, column=3, sticky="ew", padx=(6, 0), pady=2)
        self.runtime_kind.trace_add("write", self.runtime_kind_changed)

        for label, var in (
            ("Runtime executable (llama-server / python.exe)", self.runtime_exe),
            ("Model GGUF file / Transformers checkpoint folder", self.runtime_model),
            ("Matching mmproj GGUF (llama.cpp only)", self.runtime_projector),
        ):
            ttk.Label(local, text=label).pack(anchor="w", pady=(3, 0))
            row = ttk.Frame(local)
            row.pack(fill="x", pady=(1, 3))
            ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)
            ttk.Button(row, text="Browse", command=lambda v=var: self.browse_runtime(v)).pack(side="left", padx=(6, 0))

        meta_grid = ttk.Frame(local)
        meta_grid.pack(fill="x", pady=3)
        meta_grid.columnconfigure(1, weight=1)
        meta_grid.columnconfigure(3, weight=1)
        meta_grid.columnconfigure(5, weight=1)
        ttk.Label(meta_grid, text="Served alias", width=18).grid(row=0, column=0, sticky="w")
        ttk.Entry(meta_grid, textvariable=self.runtime_alias, width=22).grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Label(meta_grid, text="Port").grid(row=0, column=2, sticky="w")
        ttk.Entry(meta_grid, textvariable=self.runtime_port, width=8).grid(row=0, column=3, sticky="ew", padx=(4, 8))
        ttk.Label(meta_grid, text="Device").grid(row=0, column=4, sticky="w")
        ttk.Entry(meta_grid, textvariable=self.runtime_device, width=10).grid(row=0, column=5, sticky="ew", padx=(4, 0))

        self.runtime_thinking = self.thinking_picker(local, self.runtime_adapter)
        autofit_row = ttk.Frame(local)
        autofit_row.pack(fill="x", pady=2)
        ttk.Label(autofit_row, text="Hardware allocation", width=24).pack(side="left")
        ttk.Label(autofit_row, text="llama.cpp fits the model to available hardware automatically.", style="Muted.TLabel").pack(side="left")

        row = local_footer
        ttk.Label(row, text="Connect to slot").pack(side="left", padx=(0, 8))
        ttk.Combobox(row, textvariable=self.runtime_target, values=MODEL_SLOTS, state="readonly", width=10).pack(side="left")
        ttk.Button(row, text="Load & connect", style="Accent.TButton", command=self.start_runtime).pack(side="left", padx=8)
        ttk.Button(row, text="Unload slot runtime", command=self.stop_runtime).pack(side="left")
        ttk.Label(local, textvariable=self.runtime_status, style="Status.TLabel", wraplength=740).pack(anchor="w", pady=(2, 4))

        cap_box = ttk.Frame(local, style="Card.TFrame")
        cap_box.pack(fill="x", pady=4)
        ttk.Label(cap_box, text="Profile readiness & task compatibility", style="Section.TLabel").pack(anchor="w")
        ttk.Label(cap_box, textvariable=self.capability_status, style="Muted.TLabel", wraplength=720).pack(anchor="w", pady=(2, 0))

        for v in (self.runtime_kind, self.runtime_adapter, self.runtime_exe, self.runtime_model, self.runtime_projector, self.runtime_alias):
            v.trace_add("write", lambda *_: self.refresh_capability_summary())

        ttk.Label(connect, text="Connect a running vision server", style="PanelHeading.TLabel").pack(anchor="w", pady=(0, 6))
        preset_row = ttk.Frame(connect)
        preset_row.pack(fill="x", pady=(0, 8))
        ttk.Label(preset_row, text="Presets", width=12).pack(side="left")
        ttk.Button(preset_row, text="Qwen 27B", command=lambda: self.apply_connection_preset(PROFILE_NAMES[0])).pack(side="left", padx=(0, 6))
        ttk.Button(preset_row, text="WeVisOne", command=lambda: self.apply_connection_preset(PROFILE_NAMES[1])).pack(side="left")

        row = ttk.Frame(connect)
        row.pack(fill="x", pady=(2, 6))
        for name in MODEL_SLOTS:
            ttk.Radiobutton(row, text=name, value=name, variable=self.target, command=self.load_settings,
                            style="Model.TRadiobutton").pack(side="left", padx=(0, 4))

        for label, variable in (
            ("Local server URL", self.endpoint),
            ("Served model alias", self.alias),
        ):
            ttk.Label(connect, text=label).pack(anchor="w")
            ttk.Entry(connect, textvariable=variable).pack(fill="x", pady=(2, 6))

        row = ttk.Frame(connect)
        row.pack(fill="x", pady=4)
        for col in range(3):
            row.columnconfigure(col, weight=1, uniform="connection")
        for col, label, field in (
            (0, "Output adapter", self.adapter_picker(row, self.adapter)),
            (1, "Output token allowance", ttk.Entry(row, textvariable=self.tokens, width=12)),
            (2, "API key environment variable (optional)", ttk.Entry(row, textvariable=self.key_env, width=20)),
        ):
            ttk.Label(row, text=label).grid(row=0, column=col, sticky="w", padx=(0, 6))
            field.grid(row=1, column=col, sticky="ew", padx=(0, 6), pady=(2, 0))
        self.thinking = self.thinking_picker(connect, self.adapter)
        ttk.Checkbutton(connect, text="Request JSON schema enforcement", variable=self.structured).pack(anchor="w", pady=2)
        row = connect_footer
        ttk.Button(row, text="List served models", command=self.probe).pack(side="left")
        ttk.Button(row, text="Save connection", style="Accent.TButton", command=self.save_connection).pack(side="left", padx=8)
        ttk.Button(row, text="Clear connection", command=self.clear_connection).pack(side="left")
        self.aliases = tk.Listbox(connect, height=3, exportselection=False)
        style_focusable_widget(self.aliases)
        self.aliases.pack(fill="x")
        self.aliases.bind("<<ListboxSelect>>", self.choose_alias)
        ttk.Label(
            connect,
            text="Use Generic vision for other models that accept images and can return keypoint JSON. Run a frame preview to verify the model.",
            style="Muted.TLabel",
            wraplength=720,
        ).pack(anchor="w", pady=8)

        ttk.Label(acquire, text="Download a complete model bundle", style="PanelHeading.TLabel").pack(anchor="w")
        ttk.Label(acquire, text="Repository ID · owner/name (select a starter or type any Hugging Face repo)").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(acquire, textvariable=self.repo, values=CURATED_REPOSITORIES).pack(fill="x", pady=3)
        row = ttk.Frame(acquire)
        row.pack(fill="x", pady=4)
        ttk.Combobox(row, textvariable=self.format, values=("Transformers", "GGUF"), state="readonly", width=18).pack(side="left")
        ttk.Button(row, text="Inspect repository", command=self.inspect).pack(side="left", padx=8)
        ttk.Label(acquire, text="Transformers downloads the full snapshot. For GGUF, Ctrl-click to select the model, all shards and its matching vision projector.", style="Muted.TLabel", wraplength=660).pack(anchor="w", pady=4)
        self.file_list = tk.Listbox(acquire, selectmode="extended", exportselection=False, height=11)
        style_focusable_widget(self.file_list)
        self.file_list.pack(fill="both", expand=True)
        self.repo_info = tk.StringVar(value="Inspect first to see file sizes, license, and a pinned revision.")
        ttk.Label(acquire, textvariable=self.repo_info, wraplength=720).pack(anchor="w", pady=4)
        ttk.Label(acquire, text="Model storage folder").pack(anchor="w")
        row = ttk.Frame(acquire)
        row.pack(fill="x", pady=3)
        ttk.Entry(row, textvariable=self.destination).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse", command=self.browse).pack(side="left", padx=6)
        row = ttk.Frame(acquire)
        row.pack(fill="x", pady=6)
        self.download_button = ttk.Button(row, text="Download selected bundle", style="Accent.TButton", command=self.download)
        self.download_button.pack(side="left")
        self.cancel_button = ttk.Button(row, text="Cancel download", command=self.cancel_download, state="disabled")
        self.cancel_button.pack(side="left", padx=8)
        ttk.Label(acquire, text="Uses your Hugging Face login or HF_TOKEN for gated repositories. No images are uploaded. Interrupted downloads reuse their partial cache.", style="Muted.TLabel", wraplength=720).pack(anchor="w")

        ttk.Label(self, textvariable=self.status, style="Status.TLabel", wraplength=690, padding=(12, 4, 12, 10)).grid(row=2, column=0, sticky="w")
        self.apply_runtime_profile()
        self.load_settings()
        self.refresh_effective_summary()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(200, self.poll)
        events = self.queue
        threading.Thread(target=lambda: events.put(("runtime_defaults", detect_runtime_defaults())), daemon=True).start()

    def mark_llama_variant_changed(self, _event):
        self.llama_variant_changed = True

    def adapter_picker(self, parent, adapter):
        labels = {label: key for key, label in ADAPTER_LABELS.items()}
        display = tk.StringVar(value=ADAPTER_LABELS[adapter.get()])
        picker = ttk.Combobox(parent, textvariable=display, values=tuple(labels), state="readonly", width=21)
        picker.bind("<<ComboboxSelected>>", lambda _event: adapter.set(labels[display.get()]))
        adapter.trace_add("write", lambda *_: display.set(ADAPTER_LABELS.get(adapter.get(), "")))
        return picker

    def runtime_kind_changed(self, *_):
        if self.runtime_kind.get() == "Transformers" and (not self.runtime_exe.get() or "llama" in Path(self.runtime_exe.get()).name.lower()):
            self.runtime_exe.set(self.discovered[PROFILE_NAMES[1]]["executable"] or sys.executable)
        elif self.runtime_kind.get() == "llama.cpp" and "python" in Path(self.runtime_exe.get()).name.lower():
            self.runtime_exe.set(self.discovered[PROFILE_NAMES[0]]["executable"])

    def thinking_picker(self, parent, adapter):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Qwen thinking · Off / Low", width=24).pack(side="left")
        value = tk.StringVar(value="Off")
        picker = ttk.Combobox(row, values=("Off", "Low"), textvariable=value, state="readonly", width=10)
        picker.pack(side="left")
        note = ttk.Label(row, text="", style="Muted.TLabel")
        note.pack(side="left", padx=8)

        def refresh(*_):
            if adapter.get() == "json":
                row.pack(fill="x", pady=3, before=following[0]) if following else row.pack(fill="x", pady=3)
                note.configure(text="Off: direct answer · Low: up to 128 reasoning tokens")
            else:
                siblings = parent.pack_slaves()
                if row in siblings and siblings.index(row) + 1 < len(siblings):
                    following[:] = [siblings[siblings.index(row) + 1]]
                row.pack_forget()
                value.set("Off")

        following = []
        adapter.trace_add("write", refresh)
        if adapter.get() != "json":
            row.after_idle(refresh)
        return value

    def refresh_effective_summary(self):
        for slot, settings in self.settings.items():
            summary = f"{settings.model}\n{settings.endpoint}" if settings.endpoint and settings.model else "No connection"
            self.connection_summaries[slot].set(summary)

    def current_profile_dict(self):
        return dict(
            kind=self.runtime_kind.get(),
            adapter=self.runtime_adapter.get(),
            executable=self.runtime_exe.get(),
            model=self.runtime_model.get(),
            projector=self.runtime_projector.get(),
            alias=self.runtime_alias.get(),
            port=self.runtime_port.get(),
            device=self.runtime_device.get(),
        )

    def refresh_capability_summary(self):
        info = assess_profile_readiness(self.current_profile_dict())
        self.capability_status.set(
            f"{info['assets_summary']} · {info['runtime_summary']}\n"
            "Run a preview to check keypoint output with your own images."
        )

    def persist_current_profile(self):
        name = self.runtime_profile.get()
        data = self.current_profile_dict()
        try:
            save_runtime_profile(self.state_dir, name, data)
        except OSError as exc:
            self.runtime_status.set(str(exc))
            return
        self.discovered[name] = data
        self.profile_picker.configure(values=tuple(self.discovered))
        self.refresh_capability_summary()
        self.runtime_status.set(f"Saved profile settings for '{name}' in {self.state_dir / 'runtime_profiles.json'}.")

    def save_profile_as(self):
        value = simpledialog.askstring("Save model profile", "Profile name", parent=self)
        if value and value.strip():
            name = value.strip()
            if name in self.discovered:
                self.runtime_status.set("That profile already exists. Use another name or select it and choose Save profile.")
                return
            self.runtime_profile.set(name)
            self.persist_current_profile()

    def check_python_env(self):
        py_exe = self.runtime_exe.get() if self.runtime_kind.get() == "Transformers" else sys.executable
        self.py_env_status.set(f"Checking {py_exe}…")
        def work():
            res = probe_python_environment(py_exe)
            self.queue.put(("py_env", res["summary"]))
        threading.Thread(target=work, daemon=True).start()

    def install_transformers_deps(self):
        if self.python_installing:
            return
        py_exe = self.runtime_exe.get() if self.runtime_kind.get() == "Transformers" else sys.executable
        if not py_exe or not Path(py_exe).expanduser().is_file():
            self.py_env_status.set("Select a valid Python executable in Run local model first.")
            return
        build = self.pytorch_build.get()
        if build not in pytorch_build_options():
            self.py_env_status.set("Choose a PyTorch build first.")
            return
        py_exe = Path(py_exe).expanduser().resolve()
        for slot, runtime in self.runtimes.items():
            pending = self.pending_profiles.get(slot)
            profile = pending[1] if pending else self.active_profiles.get(slot, {})
            if ((runtime.running or pending) and profile.get("kind") == "Transformers"
                    and Path(profile["executable"]).expanduser().resolve() == py_exe):
                self.py_env_status.set(f"Unload {slot} before updating its Python environment.")
                return
        backend = PYTORCH_BUILDS[build]
        source = pytorch_source(build)
        if source:
            plan = (f"Source: {source}\n\n"
                    "This can replace the current PyTorch and torchvision builds and download several gigabytes.")
        else:
            plan = "Studio will keep your PyTorch installation and install the Transformers libraries."
        if backend == "rocm7.2.1":
            plan += "\n\nRequires Windows 11, 64-bit Python 3.12, and a GPU and graphics driver supported by AMD ROCm 7.2.1."
        if not messagebox.askyesno(
            "Install Transformers dependencies?",
            f"Interpreter: {py_exe}\n\nPyTorch build: {build}\n\n{plan}",
            parent=self,
            default=messagebox.NO,
        ):
            return
        self.python_installing = True
        self.install_python = py_exe
        self.py_check_button.configure(state="disabled")
        self.py_install_button.configure(state="disabled")
        self.pytorch_picker.configure(state="disabled")
        self.py_env_status.set("Preparing Transformers installation…")
        log_path = self.state_dir / "runtime" / f"transformers-install-{uuid.uuid4().hex[:10]}.log"

        def work():
            try:
                if backend == "rocm7.2.1":
                    self.queue.put(("py_install_progress", "Checking the Windows ROCm Python requirements…"))
                    validate_windows_rocm_python(py_exe)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("w", encoding="utf-8") as log:
                    for phase, command in transformers_install_commands(py_exe, build):
                        self.queue.put(("py_install_progress", phase))
                        log.write(phase + "\n")
                        log.flush()
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.queue.put(("py_install_progress", "Verifying the Python environment…"))
                probe = probe_python_environment(py_exe)
                expected_gpu = "ROCm" if backend and backend.startswith("rocm") else "CUDA" if backend and backend.startswith("cu") else None
                if not probe["ok"]:
                    result = "Installation finished. " + probe["summary"]
                elif expected_gpu and (probe["gpu_backend"] != expected_gpu or not probe["gpu_ready"]):
                    result = f"Installation finished. {expected_gpu} verification failed. " + probe["summary"]
                else:
                    result = "Installed successfully. " + probe["summary"]
            except subprocess.CalledProcessError as exc:
                result = f"Installation failed (pip exit {exc.returncode}). Log: {log_path}"
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                result = f"Installation failed: {exc}"
            self.queue.put(("py_install_done", result))
        threading.Thread(target=work, daemon=True).start()

    def detect_local_files(self):
        self.discovered = discover_local_models(self.state_dir)
        self.profile_picker.configure(values=tuple(self.discovered))
        self.apply_runtime_profile()
        self.runtime_status.set("Scanned local model directories and updated profile paths.")

    def install_runtime(self):
        if self.installing:
            return
        variant = self.variant.get()
        existing = self.discovered[PROFILE_NAMES[0]]["executable"]
        if llama_install.known_variant(existing) == variant:
            self.use_installed_runtime(Path(existing))
            return
        dest = llama_install.install_dir(self.state_dir, variant)
        exe = dest / "llama-server.exe"
        if exe.is_file():
            self.use_installed_runtime(exe)
            return
        size = sum(asset[1] for asset in llama_install.BUNDLES[variant]) / 1e6
        if not messagebox.askyesno("Download and install llama.cpp?",
                f"Install llama.cpp {llama_install.RELEASE} for Windows x64 ({variant})?\n\n"
                f"Download: {size:.1f} MB\nSource: {llama_install.SOURCE}\nInstall folder: {dest}\n\n"
                "Studio will verify the archives and run llama-server --version. Model weights are a separate download.",
                parent=self, default=messagebox.NO):
            return
        self.installing = True
        self.install_cancel.clear()
        self.install_button.configure(state="disabled")
        self.stop_install.configure(state="normal")
        def work():
            try:
                exe = llama_install.install(self.state_dir, variant,
                    lambda status: self.queue.put(("install_progress", status)), self.install_cancel)
                self.queue.put(("installed", exe))
            except Exception as exc:
                self.queue.put(("error", str(exc)))
            finally:
                self.queue.put(("install_done", None))
        threading.Thread(target=work, daemon=True).start()

    def use_installed_runtime(self, exe):
        self.discovered[PROFILE_NAMES[0]]["executable"] = str(exe)
        if self.runtime_kind.get() == "llama.cpp":
            self.runtime_exe.set(str(exe))
        self.refresh_capability_summary()
        self.status.set(f"Runtime available at {exe}. Select the GGUF and projector in Run local model.")

    def apply_runtime_profile(self):
        profile = self.discovered.get(self.runtime_profile.get())
        if not profile:
            return
        self.runtime_kind.set(profile["kind"])
        self.runtime_adapter.set(profile["adapter"])
        self.runtime_exe.set(profile["executable"])
        self.runtime_model.set(profile["model"])
        self.runtime_projector.set(profile["projector"])
        self.runtime_alias.set(profile["alias"])
        self.runtime_port.set(profile["port"])
        self.runtime_device.set(profile["device"])
        self.runtime_thinking.set("Off")
        self.refresh_capability_summary()

    def apply_connection_preset(self, profile_name):
        profile = self.discovered.get(profile_name)
        if not profile:
            return
        self.endpoint.set(f"http://127.0.0.1:{profile['port']}")
        self.alias.set(profile["alias"])
        self.adapter.set(profile["adapter"])
        self.thinking.set("Off")
        self.key_env.set("")
        self.structured.set(profile["adapter"] == "json")
        self.status.set(f"Preset filled in. Check the server URL and save to {self.target.get()}.")

    def assign_connection(self, slot, settings, profile=None):
        self.apply(slot, settings)
        self.settings[slot] = settings
        if profile is None:
            self.active_profiles.pop(slot, None)
        else:
            self.active_profiles[slot] = profile
        if self.target.get() == slot:
            self.load_settings()
        self.refresh_effective_summary()

    def load_settings(self):
        settings = self.settings[self.target.get()]
        self.endpoint.set(settings.endpoint or "http://127.0.0.1:8081")
        self.alias.set(settings.model)
        self.adapter.set(settings.adapter if settings.endpoint else "openai")
        self.tokens.set(str(settings.max_tokens if settings.endpoint else 2048))
        self.structured.set(bool(settings.endpoint and settings.structured_output))
        self.key_env.set(settings.api_key_env)
        self.thinking.set(settings.qwen_thinking.title())
        self.aliases.delete(0, "end")

    def browse_runtime(self, variable):
        folder = variable is self.runtime_model and self.runtime_kind.get() == "Transformers"
        path = filedialog.askdirectory(parent=self) if folder else filedialog.askopenfilename(parent=self)
        if path:
            variable.set(path)

    def start_runtime(self):
        try:
            if (self.python_installing and self.runtime_kind.get() == "Transformers"
                    and Path(self.runtime_exe.get()).expanduser().resolve() == self.install_python):
                raise ValueError("Wait for the Transformers installation in this Python environment to finish.")
            slot = self.runtime_target.get()
            runtime = self.runtimes[slot]
            if runtime.running or slot in self.pending_connections:
                raise ValueError(f"Unload the {slot} runtime before starting another.")
            port = int(self.runtime_port.get())
            alias = self.runtime_alias.get().strip()
            profile = self.current_profile_dict()
            settings = ModelSettings(endpoint=f"http://127.0.0.1:{port}", model=alias,
                                     adapter=profile["adapter"], max_tokens=2048,
                                     structured_output=profile["adapter"] == "json",
                                     qwen_thinking=self.runtime_thinking.get().lower())
            self.runtime_errors.discard(slot)
            self.pending_connections[slot] = settings
            self.pending_profiles[slot] = (settings, profile)
            self.runtime_states[slot].set("Checking runtime…")
            log = self.state_dir / "runtime" / (uuid.uuid4().hex[:12] + ".log")

            def work():
                try:
                    command = runtime_command(profile["kind"], profile["executable"], profile["model"],
                        profile["projector"], alias, port, profile["adapter"], profile["device"])
                    assets = {}
                    for role in ("model", "projector", "executable"):
                        if profile[role]:
                            path = Path(profile[role]).expanduser()
                            stat = path.stat()
                            assets[role] = dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
                    provenance = profile | dict(command=command, log=str(log), assets=assets)
                    self.queue.put(("runtime_command", (slot, settings, command, port, alias, log, provenance)))
                except Exception as exc:
                    self.queue.put(("runtime_error", (slot, settings, str(exc))))

            threading.Thread(target=work, daemon=True).start()
        except Exception as exc:
            self.runtime_status.set(str(exc))

    def stop_runtime(self):
        if self.workflow_busy():
            self.runtime_status.set("Stop running previews before unloading their model.")
            return
        slot = self.runtime_target.get()
        if self.runtimes[slot].running:
            self.runtimes[slot].stop()
            self.runtime_states[slot].set("Unloading…")
        elif slot in self.pending_connections:
            self.pending_connections.pop(slot)
            self.pending_profiles.pop(slot, None)
            self.runtime_states[slot].set("Unloaded")

    def managed_running(self):
        return any(runtime.running for runtime in self.runtimes.values())

    def stop_managed(self):
        self.pending_connections.clear()
        self.pending_profiles.clear()
        for runtime in self.runtimes.values():
            runtime.stop()

    def key_variable(self):
        key_env = self.key_env.get().strip()
        if key_env and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env):
            raise ValueError("Enter the environment variable name, such as LOCAL_MODEL_TOKEN.")
        if key_env and not ModelSettings(api_key_env=key_env).resolved_api_key():
            raise ValueError(f"Set {key_env} in the environment before launching Keypoint Studio.")
        return key_env

    def save_connection(self):
        try:
            tokens = int(self.tokens.get())
            if not 64 <= tokens <= 16384:
                raise ValueError("Output tokens must be 64..16384.")
            client = LocalVision(self.endpoint.get(), self.alias.get())
            settings = replace(self.settings[self.target.get()], endpoint=client.endpoint, model=self.alias.get().strip(),
                adapter=self.adapter.get(), max_tokens=tokens, structured_output=self.structured.get(),
                api_key_env=self.key_variable(), api_key="", qwen_thinking=self.thinking.get().lower())
            self.assign_connection(self.target.get(), settings)
            self.status.set(f"Saved to {self.target.get()}. Select that slot in the workspace and run Preview this frame.")
        except Exception as exc:
            self.status.set(str(exc))

    def clear_connection(self):
        try:
            self.assign_connection(self.target.get(), ModelSettings())
            self.status.set("Connection cleared for " + self.target.get())
        except Exception as exc:
            self.status.set(str(exc))

    def probe(self):
        endpoint = self.endpoint.get()
        target = self.target.get()
        try:
            key = ModelSettings(api_key_env=self.key_variable()).resolved_api_key()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        def work():
            try:
                self.queue.put(("models", (target, endpoint, LocalVision(endpoint, "probe", api_key=key).models())))
            except Exception as exc:
                self.queue.put(("error", str(exc)))
        threading.Thread(target=work, daemon=True).start()
        self.status.set("Querying local server…")

    def choose_alias(self, event):
        if self.aliases.curselection():
            self.alias.set(self.aliases.get(self.aliases.curselection()[0]))

    def inspect(self):
        if self.inspection:
            return
        repo = self.repo.get().strip()
        self.inspection = True
        def work():
            try:
                self.queue.put(("repository", inspect_repository(repo)))
            except Exception as exc:
                self.queue.put(("error", str(exc)))
            finally:
                self.queue.put(("inspection_done", None))
        threading.Thread(target=work, daemon=True).start()
        self.status.set("Inspecting repository metadata. No weights are being downloaded.")

    def browse(self):
        folder = filedialog.askdirectory(parent=self)
        if folder:
            self.destination.set(folder)

    def download(self):
        try:
            if self.process:
                raise ValueError("A download is already running.")
            if not self.info or self.repo.get().strip() != self.inspected_repo:
                raise ValueError("Inspect this repository before downloading.")
            selected = [self.info["files"][i]["name"] for i in self.file_list.curselection()]
            manifest = select_manifest(self.info, self.format.get(), selected)
            # Revision-specific location allows resumption without mixing checkpoints.
            destination = Path(self.destination.get()).expanduser().resolve() / self.info["repo_id"].replace("/", "--") / self.info["revision"][:12]
            job = self.state_dir / "downloads" / uuid.uuid4().hex[:12]
            job.mkdir(parents=True)
            self.download_status = job / "status.json"
            request = job / "request.json"
            request.write_text(json.dumps(dict(manifest=manifest, destination=str(destination), status=str(self.download_status))), encoding="utf-8")
            self.log = (job / "download.log").open("w", encoding="utf-8")
            self.process = subprocess.Popen([sys.executable, "-m", "annotator.model_download", str(request)],
                cwd=Path(__file__).resolve().parents[1], stdout=self.log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.cancel_button.configure(state="normal")
            self.download_button.configure(state="disabled")
            self.status.set("Download started. Integrity checks run before installation is marked complete.")
        except Exception as exc:
            self.status.set(str(exc))

    def cancel_download(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
        self.status.set("Download cancelled. Select the same revision/destination to reuse partial files.")

    def poll(self):
        for slot, runtime in self.runtimes.items():
            while not runtime.events.empty():
                kind, value = runtime.events.get_nowait()
                if kind == "error":
                    self.runtime_errors.add(slot)
                    self.runtime_states[slot].set("Load failed")
                    self.runtime_status.set(f"{slot}: {value}")
                elif kind == "ready" and slot in self.pending_connections and not runtime.cancel.is_set():
                    self.runtime_states[slot].set("Ready")
                elif kind == "starting":
                    self.runtime_states[slot].set("Loading weights…")
                    self.runtime_status.set(f"{slot} log: {value}")
                elif kind == "stopped":
                    self.pending_connections.pop(slot, None)
                    self.pending_profiles.pop(slot, None)
                    if slot not in self.runtime_errors:
                        self.runtime_states[slot].set("Unloaded")
            if self.runtime_states[slot].get() == "Ready" and slot in self.pending_connections and not self.workflow_busy():
                try:
                    self.assign_connection(slot, self.pending_connections.pop(slot), self.pending_profiles.pop(slot)[1])
                    self.runtime_status.set(f"{slot} is ready and connected. Select it in the workspace to preview.")
                except Exception as exc:
                    self.runtime_status.set(str(exc))
        while not self.queue.empty():
            kind, value = self.queue.get_nowait()
            if kind == "models":
                slot, endpoint, names = value
                if slot != self.target.get() or endpoint != self.endpoint.get():
                    continue
                self.aliases.delete(0, "end")
                for name in names:
                    self.aliases.insert("end", name)
                self.status.set(f"{len(names)} served models. Select an alias and save the connection.")
            elif kind == "runtime_command":
                slot, connection, command, port, alias, log, provenance = value
                if self.pending_connections.get(slot) is connection:
                    try:
                        self.runtimes[slot].start(command, port, alias, log)
                        self.pending_profiles[slot] = (connection, provenance)
                    except (OSError, ValueError) as exc:
                        self.pending_connections.pop(slot, None)
                        self.pending_profiles.pop(slot, None)
                        self.runtime_states[slot].set("Load failed")
                        self.runtime_status.set(f"{slot}: {exc}")
            elif kind == "runtime_error":
                slot, connection, error = value
                if self.pending_connections.get(slot) is connection:
                    self.pending_connections.pop(slot, None)
                    self.pending_profiles.pop(slot, None)
                    self.runtime_states[slot].set("Load failed")
                    self.runtime_status.set(f"{slot}: {error}")
            elif kind == "repository":
                self.info = value
                self.inspected_repo = value["repo_id"]
                self.file_list.delete(0, "end")
                for row in value["files"]:
                    size = f"{row['size'] / 1e9:.3f} GB" if row["size"] is not None else "size unknown"
                    self.file_list.insert("end", f"{row['name']}   ({size})")
                size = sum(row["size"] or 0 for row in value["files"]) / 1e9
                self.repo_info.set(f"Revision: {value['revision']}\nLicense: {value.get('license') or 'See repository license'} · Full repository: {size:.2f} GB")
                self.status.set("Repository inspected. Review the bundle and destination, then choose Download.")
            elif kind == "inspection_done":
                self.inspection = False
            elif kind == "installed":
                self.use_installed_runtime(value)
            elif kind == "install_done":
                self.installing = False
                self.install_button.configure(state="normal")
                self.stop_install.configure(state="disabled")
            elif kind == "runtime_defaults":
                build, llama_variant = value
                choices = pytorch_build_options()
                if not self.pytorch_build.get():
                    self.pytorch_build.set(build or ("CPU only" if "CPU only" in choices else choices[0]))
                hint = f"Detected a GPU. Suggested build: {build}." if build else "CPU is available. You can also choose your own PyTorch build."
                if build == "AMD ROCm 7.2.1 (Windows)":
                    hint += " Check AMD's GPU list and select a Python 3.12 interpreter before installing."
                self.pytorch_hint.set(hint)
                existing = self.discovered[PROFILE_NAMES[0]]["executable"]
                if llama_variant and not self.llama_variant_changed and not self.installing and not llama_install.known_variant(existing):
                    self.variant.set(llama_variant)
            elif kind == "py_install_progress":
                self.py_env_status.set(value)
            elif kind == "py_install_done":
                self.python_installing = False
                self.py_env_status.set(value)
                self.py_check_button.configure(state="normal")
                self.py_install_button.configure(state="normal")
                self.pytorch_picker.configure(state="readonly")
            elif kind == "py_env":
                if not self.python_installing:
                    self.py_env_status.set(value)
            else:
                self.status.set(value)
        if self.process:
            status = None
            if self.download_status.exists():
                try:
                    status = json.loads(self.download_status.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    pass
            if status:
                if status["state"] == "complete":
                    self.status.set("Assets verified (not loaded): " + status["destination"])
                elif status["state"] == "error":
                    self.status.set(status["error"])
                else:
                    self.status.set(f"{status['state'].title()} {status['file']} · {status['completed']}/{status['total']} files complete")
            if self.process.poll() is not None:
                if self.process.returncode and (not status or status["state"] != "error"):
                    self.status.set("Download stopped. Partial cache retained; inspect download.log for details.")
                self.log.close()
                self.process = None
                self.cancel_button.configure(state="disabled")
                self.download_button.configure(state="normal")
        self.after(200, self.poll)

    def close(self):
        if self.python_installing:
            self.status.set("Transformers installation is in progress. Wait for verification before closing.")
            return
        if self.installing:
            self.status.set("Cancel the runtime installation or wait for it to finish before closing.")
            return
        if self.process and self.process.poll() is None:
            self.status.set("Cancel the active download before closing this window.")
            return
        if self.managed_running() or self.pending_connections:
            self.withdraw()
            return
        self.destroy()
