"""Dependency-aware desktop entry point; no installation or model load on startup."""
import importlib
from importlib import metadata
import sys

DEPENDENCIES = (
    ("tkinter", None), ("PIL.Image", "Pillow"), ("PIL.ImageTk", "Pillow"),
    ("huggingface_hub", "huggingface-hub"),
)


def check_environment():
    """Import the app's dependencies, reporting broken binaries as well as missing packages."""
    problems = []
    print(f"Python: {sys.executable}")
    print(f"Version: {sys.version.split()[0]}")
    if sys.version_info < (3, 11):
        problems.append("Python 3.11 or newer is required.")
    for module, distribution in DEPENDENCIES:
        try:
            imported = importlib.import_module(module)
            version = metadata.version(distribution) if distribution else str(imported.TkVersion)
            print(f"  OK  {distribution or module} {version}")
        except Exception as exc:
            problems.append(f"{distribution or module}: {exc}")
    if problems:
        print("\nThe desktop environment is not ready:")
        for problem in problems:
            print("  - " + problem)
        print('\nFrom the standalone-annotator folder, run with this Python:')
        print(f'  "{sys.executable}" -m pip install -e .')
        print("Or run setup-studio.cmd to create a separate project .venv.")
        print("Missing Tk: install Conda's tk package or a Python distribution with Tcl/Tk.")
        return False
    print("Desktop dependencies ready. Model runtimes and weights are checked separately.")
    return True


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--check"]:
        return 0 if check_environment() else 2
    if not any(arg in ("--help", "-h", "--version") for arg in argv) and not check_environment():
        return 2
    from .cli import main as cli_main
    return cli_main(["studio", *argv])


if __name__ == "__main__":
    raise SystemExit(main())
