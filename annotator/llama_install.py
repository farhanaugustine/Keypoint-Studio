"""Install a pinned official Windows llama.cpp build after Studio obtains consent."""
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


RELEASE = "b11556"
SOURCE = f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}"
# Sizes and SHA-256 from the official release API. CUDA builds also need the DLL bundle.
BUNDLES = {
    "CPU": (
        ("llama-b11556-bin-win-cpu-x64.zip", 19496248, "04403613721ca3472bcb00f54b4c6b70205c6adaa8654132f9de32229d177227"),
    ),
    "Vulkan": (
        ("llama-b11556-bin-win-vulkan-x64.zip", 32078657, "0be4dcb7430d3917fb424d946501d28aa09aa3c0e565ee440bd60bb0c9ce412f"),
    ),
    "CUDA 12.4": (
        ("llama-b11556-bin-win-cuda-12.4-x64.zip", 265201662, "4d7d0a9f7ab8077862d9f5533d2beb6a4dadd24151838dd89509b05bacb4544e"),
        ("cudart-llama-bin-win-cuda-12.4-x64.zip", 391443627, "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),
    ),
    "CUDA 13.4": (
        ("llama-b11556-bin-win-cuda-13.4-x64.zip", 153440554, "3ad6fe641cd8ff627aff6d7683747f72c2c2d6b48698d23dcb0674a6ad1e3149"),
        ("cudart-llama-bin-win-cuda-13.4-x64.zip", 423535356, "738f8c251ac22b70c3ae6f83a10cf222725df0395246a2cf58f32bdb85fbe668"),
    ),
}


def install_dir(state_dir, variant):
    if variant not in BUNDLES:
        raise ValueError("Choose a supported Windows x64 runtime.")
    return Path(state_dir) / "runtimes" / f"{RELEASE}-{variant.lower().replace(' ', '-')}"


def installed_server(state_dir):
    if state_dir:
        paths = [install_dir(state_dir, variant) / "llama-server.exe" for variant in BUNDLES]
        return max((p for p in paths if p.is_file()), key=lambda p: p.parent.stat().st_mtime, default=None)


def known_variant(exe):
    """Recognize Studio and Qwarf's versioned directories without running a binary."""
    path = Path(exe)
    if path.is_file():
        for variant in BUNDLES:
            suffix = variant.lower().replace(" ", "-")
            if path.parent.name.lower() in (f"{RELEASE}-{suffix}", f"{RELEASE}-{suffix.replace('cuda-', 'cu')}"):
                return variant


def install(state_dir, variant, progress, cancel):
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise ValueError("This installer supports Windows x64. Browse to a local llama-server on other platforms.")
    dest = install_dir(state_dir, variant)
    exe = dest / "llama-server.exe"
    if exe.is_file():
        return exe
    if dest.exists():
        raise ValueError(f"Incomplete runtime folder. Move it aside before retrying: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "bin"
        stage.mkdir()
        archive = Path(tmp) / "download.zip"
        for name, size, digest in BUNDLES[variant]:
            progress(f"Downloading {name}…")
            received = 0
            checksum = hashlib.sha256()
            with urlopen(f"{SOURCE}/{name}", timeout=30) as response, archive.open("wb") as out:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    if cancel.is_set():
                        raise ValueError("Runtime installation cancelled.")
                    received += len(chunk)
                    if received > size:
                        raise ValueError(f"Unexpected download size for {name}.")
                    checksum.update(chunk)
                    out.write(chunk)
                    progress(f"{name} · {received // 1000000}/{size // 1000000} MB")
            if received != size or checksum.hexdigest() != digest:
                raise ValueError(f"Runtime checksum or size mismatch for {name}. Retry the installation.")
            with ZipFile(archive) as bundle:
                for member in bundle.infolist():
                    leaf = Path(member.filename).name
                    if leaf != "llama-server.exe" and not leaf.lower().endswith(".dll"):
                        continue
                    if cancel.is_set():
                        raise ValueError("Runtime installation cancelled.")
                    target = stage / leaf
                    with bundle.open(member) as src:
                        if target.exists():
                            with target.open("rb") as existing:
                                if hashlib.file_digest(existing, "sha256").digest() != hashlib.file_digest(src, "sha256").digest():
                                    raise ValueError(f"Conflicting runtime libraries named {leaf}.")
                        else:
                            with target.open("xb") as out:
                                shutil.copyfileobj(src, out)
        progress("Checking llama-server and its companion libraries…")
        probe = subprocess.run([str(stage / exe.name), "--version"], capture_output=True, timeout=30,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if probe.returncode:
            raise ValueError("llama-server could not start. Check the graphics driver for the selected build or choose CPU.")
        if cancel.is_set():
            raise ValueError("Runtime installation cancelled.")
        stage.rename(dest)
    return exe
