"""Shared desktop UI styling, focus indicators, and responsive scrolling."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

CHARCOAL_BG = "#182222"
ACCENT_BLUE = "#166b61"
ACCENT_BG = "#d8eee9"
BORDER_MUTED = "#c1ceca"
TEXT_MUTED = "#4b5d59"
TEXT_DARK = "#192826"
BACKGROUND = "#f2f6f4"
SURFACE = "#ffffff"


def apply_studio_theme(root: tk.Misc) -> ttk.Style:
    """Configure named ttk styles for a quiet scientific workspace."""
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    root.configure(background=BACKGROUND)

    style.configure("TFrame", background=BACKGROUND, padding=0)
    style.configure("AppHeader.TFrame", padding=(18, 12))
    style.configure("Card.TFrame", padding=10, relief="solid", borderwidth=1, bordercolor=BORDER_MUTED)
    style.configure("TLabel", background=BACKGROUND, foreground=TEXT_DARK, font=("Segoe UI", 9))

    # Single heading tier per panel + regular body text + muted helper text
    style.configure("AppTitle.TLabel", font=("Segoe UI", 18, "bold"), foreground=TEXT_DARK)
    style.configure("AppContext.TLabel", font=("Segoe UI", 9), foreground=TEXT_MUTED, padding=(12, 0))
    style.configure("ActiveTabBadge.TLabel", font=("Segoe UI", 9, "bold"), foreground=ACCENT_BLUE, padding=(8, 2))
    style.configure("PanelHeading.TLabel", font=("Segoe UI", 12, "bold"), foreground=TEXT_DARK)
    style.configure("Section.TLabel", font=("Segoe UI", 9, "bold"), foreground=TEXT_DARK)
    style.configure("Body.TLabel", font=("Segoe UI", 9), foreground=TEXT_DARK)
    style.configure("Muted.TLabel", font=("Segoe UI", 9), foreground=TEXT_MUTED)
    style.configure("Status.TLabel", font=("Segoe UI", 9), foreground=TEXT_DARK)
    style.configure("Readout.TLabel", font=("Segoe UI", 9), foreground="#e2e8f0", background="#161b22", padding=(8, 3))

    # Consistent button sizing and one restrained accent treatment for Preview
    style.configure("TButton", font=("Segoe UI", 9), padding=(9, 4), background=SURFACE,
                    foreground=TEXT_DARK, bordercolor=BORDER_MUTED, lightcolor=SURFACE, darkcolor=SURFACE)
    style.map("TButton", background=[("disabled", BACKGROUND), ("pressed", ACCENT_BG), ("active", "#e8f2ee")],
              bordercolor=[("focus", ACCENT_BLUE), ("!focus", BORDER_MUTED)])
    style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"), padding=(10, 5),
                    background=ACCENT_BLUE, bordercolor=ACCENT_BLUE, darkcolor=ACCENT_BLUE, lightcolor=ACCENT_BLUE)
    style.map(
        "Accent.TButton",
        background=[("disabled", "#e3ebe7"), ("pressed", "#0a483f"), ("active", "#10584f"), ("!disabled", ACCENT_BLUE)],
        foreground=[("disabled", TEXT_MUTED), ("!disabled", SURFACE)],
        bordercolor=[("focus", "#082c27"), ("disabled", BORDER_MUTED), ("!disabled", ACCENT_BLUE)],
    )

    style.layout("Model.TRadiobutton", style.layout("TButton"))
    style.configure("Model.TRadiobutton", background=SURFACE, foreground=TEXT_DARK, bordercolor=BORDER_MUTED,
                    lightcolor=SURFACE, darkcolor=SURFACE, font=("Segoe UI", 9), padding=(10, 4))
    style.map("Model.TRadiobutton", background=[("disabled", BACKGROUND), ("selected", ACCENT_BG), ("active", "#e8f2ee")],
              foreground=[("disabled", "#687772"), ("selected", "#104b43")],
              bordercolor=[("focus", ACCENT_BLUE), ("selected", ACCENT_BLUE)])

    # Notebook tabs with clear selection indicator
    style.configure("TNotebook", background=BACKGROUND, bordercolor=BORDER_MUTED)
    style.configure("TNotebook.Tab", font=("Segoe UI", 9, "bold"), padding=(14, 7), background=BACKGROUND)
    style.map(
        "TNotebook.Tab",
        foreground=[("selected", ACCENT_BLUE), ("!selected", TEXT_MUTED)],
        background=[("selected", SURFACE), ("active", ACCENT_BG)],
    )

    # Object and landmark tables
    style.configure("Treeview", font=("Segoe UI", 9), rowheight=23, fieldbackground=SURFACE,
                    bordercolor=BORDER_MUTED, foreground=TEXT_DARK)
    style.map("Treeview", background=[("selected", ACCENT_BG)], foreground=[("selected", TEXT_DARK)])
    style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"), background="#e7efeb", foreground=TEXT_DARK)
    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(name, fieldbackground=SURFACE, foreground=TEXT_DARK, bordercolor=BORDER_MUTED, padding=(4, 3))
        style.map(name, bordercolor=[("focus", ACCENT_BLUE)], fieldbackground=[("readonly", SURFACE)])
    return style


def style_focusable_widget(widget: tk.Widget) -> None:
    """Ensure keyboard focus is clearly visible on non-ttk widgets (Text, Listbox, Canvas)."""
    try:
        widget.configure(
            highlightthickness=2,
            highlightbackground=BORDER_MUTED,
            highlightcolor=ACCENT_BLUE,
        )
    except tk.TclError:
        pass


class ScrollablePanel(ttk.Frame):
    """Vertical scroll container so secondary controls scroll at 125%/150% scaling before primary actions clip."""

    def __init__(self, parent: tk.Widget, padding: int | tuple = 0, **kwargs):
        super().__init__(parent, **kwargs)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        bg = ttk.Style(self).lookup("TFrame", "background") or "#f0f0f0"
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0, background=bg)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.body = ttk.Frame(self.canvas, padding=padding)

        self._window_id = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.canvas.configure(yscrollcommand=self._on_scroll_set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self._scrollbar_shown = False

        self.body.bind("<Configure>", self._on_body_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<MouseWheel>", self._scroll_wheel)
        self.body.bind("<MouseWheel>", self._scroll_wheel)

    def _scroll_wheel(self, event):
        if self._scrollbar_shown:
            self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
            return "break"

    def _on_scroll_set(self, first: str, last: str) -> None:
        self.scrollbar.set(first, last)
        try:
            need_scroll = float(first) > 0.001 or float(last) < 0.999
        except ValueError:
            need_scroll = False
        if need_scroll and not self._scrollbar_shown:
            self.scrollbar.grid(row=0, column=1, sticky="ns")
            self._scrollbar_shown = True
        elif not need_scroll and self._scrollbar_shown:
            self.scrollbar.grid_remove()
            self._scrollbar_shown = False

    def _on_body_configure(self, _event=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event) -> None:
        self.canvas.itemconfigure(self._window_id, width=max(1, event.width))
