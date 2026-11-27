"""Owned local server lifecycle, profile persistence, and capability readiness."""
from pathlib import Path
import importlib.util
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time

from .annotation_agent import LocalVision
from .llama_install import installed_server
from .model_factory import ADAPTERS

CURATED_REPOSITORIES = (
    "tencent/WeVisOne-VL-4B",
    "bottlecapai/ThinkingCap-Qwen3.8-27B-GGUF",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen3-VL-4B-Instruct",
)

PROFILE_NAMES = (
    "Qwen3.8 (llama.cpp GGUF)",
    "WeVisOne-VL-4B (Transformers)",
    "Custom",
)


def legacy_state_dir():
    return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "StandaloneAnnotator"


def default_state_dir():
    folder = Path(__file__).resolve().parents[1]
    if (folder / "start-studio.cmd").is_file():
        return folder / ".studio"
    return legacy_state_dir()  # A wheel's site-packages may be read-only.


def load_saved_profiles(state_dir=None):
    """Load persisted user profile overrides from state_dir / runtime_profiles.json."""
    if not state_dir:
        return {}
    path = Path(state_dir) / "runtime_profiles.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_runtime_profile(state_dir, profile_name, profile_data):
    """Atomically persist user-configured runtime profile paths and settings."""
    if not state_dir or not profile_name:
        return
    state_path = Path(state_dir)
    state_path.mkdir(parents=True, exist_ok=True)
    current = load_saved_profiles(state_path)
    allowed_keys = ("kind", "adapter", "executable", "model", "projector", "alias", "port", "device")
    current[profile_name] = {k: str(profile_data.get(k, "")) for k in allowed_keys if k in profile_data}
    pending = state_path / "runtime_profiles.pending"
    pending.write_text(json.dumps(current, indent=2), encoding="utf-8")
    pending.replace(state_path / "runtime_profiles.json")


def discover_local_models(state_dir=None, include_qwarf=None):
    """Best-effort local asset discovery for Qwen3.8 and WeVisOne-VL-4B without hardcoding errors."""
    scan_path = include_qwarf is not False
    if include_qwarf is None:
        include_qwarf = os.environ.get("ANNOTATOR_NO_QWARF", "").strip() not in ("1", "true", "yes")
    home = Path.home()
    models_root = Path(state_dir) / "models" if state_dir else None

    llama_exe = str(installed_server(state_dir) or "")
    qwarf_core = home / ".qwarf/core"
    if not llama_exe and include_qwarf and qwarf_core.is_dir():
        def _core_build_key(path):
            match = re.search(r"(?:^|[^0-9A-Za-z])b(\d+)", path.parent.name)
            return (1 if match else 0, int(match.group(1)) if match else -1, path.parent.name)

        found = sorted(qwarf_core.rglob("llama-server.exe"), key=_core_build_key)
        if found:
            llama_exe = str(found[-1])
    if not llama_exe and scan_path:
        llama_exe = shutil.which("llama-server") or ""

    qwen_model = ""
    qwen_mmproj = ""
    gguf_dirs = []
    if models_root and models_root.is_dir():
        gguf_dirs.extend(sorted(p for p in models_root.rglob("*") if p.is_dir()))
    previous_models = legacy_state_dir() / "models"
    legacy_folders = []
    if state_dir and Path(state_dir).resolve() == default_state_dir() and previous_models != models_root and previous_models.is_dir():
        legacy_folders = sorted(p for p in previous_models.rglob("*") if p.is_dir())
        gguf_dirs.extend(legacy_folders)
    if include_qwarf:
        for rel in (
            ".qwarf/models/gguf/thinkingcap-qwen38-27b/mtp",
            ".qwarf/models/gguf/qwen38-27b/mtp",
            ".qwarf/models/gguf/swift-qwen38-27b/mtp",
        ):
            candidate = home / rel
            if candidate.is_dir():
                gguf_dirs.append(candidate)
    for folder in gguf_dirs:
        ggufs = sorted(folder.glob("*.gguf"))
        weights = [p for p in ggufs if "qwen3.8" in p.name.lower().replace("qwen38", "qwen3.8")
                   and "mmproj" not in p.name.lower()]
        projs = [p for p in ggufs if "mmproj" in p.name.lower()]
        if weights and projs:
            qwen_model = str(weights[0])
            qwen_mmproj = str(projs[0])
            break

    wevisone_dir = ""
    checkpoint_candidates = []
    if models_root and models_root.is_dir():
        checkpoint_candidates.extend(sorted(p for p in models_root.rglob("*") if p.is_dir()))
    checkpoint_candidates.extend(legacy_folders)
    extra_models_dir = os.environ.get("ANNOTATOR_MODELS_DIR", "").strip()
    if extra_models_dir:
        extra_root = Path(extra_models_dir).expanduser()
        if extra_root.is_dir():
            checkpoint_candidates.append(extra_root)
            checkpoint_candidates.extend(sorted(p for p in extra_root.iterdir() if p.is_dir()))
    if include_qwarf:
        checkpoint_candidates.extend([home / "WeVisOne-VL-4B", home / "models/WeVisOne-VL-4B"])
        if sys.platform == "win32":
            for drive in "CDEFGHIJ":
                root_cand = Path(f"{drive}:/WeVisOne-VL-4B")
                if root_cand.is_dir():
                    checkpoint_candidates.append(root_cand)
    for folder in checkpoint_candidates:
        try:
            if "wevisone" in str(folder).lower() and (folder / "config.json").is_file() and list(folder.glob("*.safetensors")):
                wevisone_dir = str(folder)
                if (folder / "mask_decoder.pt").is_file():
                    break
        except OSError:
            continue

    tf_python = discover_transformers_python(checkpoint_dir=wevisone_dir or None, include_external=include_qwarf)

    profiles = {
        "Qwen3.8 (llama.cpp GGUF)": dict(
            kind="llama.cpp",
            adapter="json",
            executable=llama_exe,
            model=qwen_model,
            projector=qwen_mmproj,
            alias="qwarf-thinkingcap-qwen38-27b-q4",
            port="8091",
            device="cuda:0",
        ),
        "WeVisOne-VL-4B (Transformers)": dict(
            kind="Transformers",
            adapter="wevisone_native",
            executable=tf_python,
            model=wevisone_dir,
            projector="",
            alias="wevisone-vl-4b",
            port="8092",
            device="cuda:0",
        ),
        "Custom": dict(
            kind="llama.cpp",
            adapter="openai",
            executable=llama_exe,
            model="",
            projector="",
            alias="local-vision",
            port="8081",
            device="cuda:0",
        ),
    }
    saved = load_saved_profiles(state_dir)
    for name, overrides in saved.items():
        if not isinstance(overrides, dict):
            continue
        base = dict(profiles.get(name) or profiles["Custom"])
        for k in base.keys() & overrides.keys():
            if isinstance(overrides[k], str):
                base[k] = overrides[k]
        profiles[name] = base
    return profiles


def assess_profile_readiness(profile):
    """Evaluate asset completeness, runtime readiness, and task support for a profile dict."""
    kind = profile.get("kind", "llama.cpp")
    adapter = profile.get("adapter", "json")
    exe_str = profile.get("executable", "").strip()
    model_str = profile.get("model", "").strip()
    proj_str = profile.get("projector", "").strip()

    exe_ok = bool(exe_str and Path(exe_str).expanduser().is_file())
    if kind == "llama.cpp":
        model_ok = bool(model_str and Path(model_str).expanduser().is_file() and model_str.lower().endswith(".gguf"))
        proj_ok = bool(proj_str and Path(proj_str).expanduser().is_file() and proj_str.lower().endswith(".gguf"))
        assets_ready = model_ok and proj_ok
        assets_summary = (
            "GGUF + mmproj verified on disk"
            if assets_ready
            else "Missing GGUF weights or mmproj file"
        )
        runtime_summary = (
            f"llama-server ready ({Path(exe_str).name}, --fit on)"
            if exe_ok
            else "llama-server not selected (use Install runtime or Browse)"
        )
    else:
        folder = Path(model_str).expanduser() if model_str else None
        config_ok = bool(folder and folder.is_dir() and (folder / "config.json").is_file())
        weights_ok = bool(folder and folder.is_dir() and list(folder.glob("*.safetensors")))
        assets_ready = config_ok and weights_ok
        assets_summary = (
            "Transformers checkpoint found"
            if assets_ready
            else "Missing config.json or *.safetensors in checkpoint folder"
        )
        runtime_summary = (
            f"Python interpreter found ({Path(exe_str).name})"
            if exe_ok
            else "Python interpreter not found"
        )

    qwen_thinking_supported = adapter == "json"
    return dict(
        kind=kind,
        adapter=adapter,
        executable_ready=exe_ok,
        assets_ready=assets_ready,
        qwen_thinking_supported=qwen_thinking_supported,
        assets_summary=assets_summary,
        runtime_summary=runtime_summary,
    )


PYTORCH_BUILDS = {
    "Use installed PyTorch": None,
    "CPU only": "cpu",
    "NVIDIA CUDA 13.0": "cu130",
    "NVIDIA CUDA 12.6": "cu126",
    "AMD ROCm 7.2 (Linux)": "rocm7.2",
    "AMD ROCm 7.2.1 (Windows)": "rocm7.2.1",
}
WINDOWS_ROCM_SOURCE = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"


def pytorch_build_options():
    if sys.platform in ("win32", "linux"):
        amd_suffix = "(Windows)" if sys.platform == "win32" else "(Linux)"
        return tuple(build for build in PYTORCH_BUILDS
                     if not build.startswith("AMD") or build.endswith(amd_suffix))
    return ("Use installed PyTorch",)


def pytorch_source(build):
    backend = PYTORCH_BUILDS[build]
    if backend == "rocm7.2.1":
        return WINDOWS_ROCM_SOURCE
    return f"https://download.pytorch.org/whl/{backend}" if backend else None


def validate_windows_rocm_python(python_exe):
    """Check the target interpreter before attempting AMD's CPython 3.12 wheels."""
    check = ("import platform, sys; "
             "sys.exit(0 if sys.platform == 'win32' and sys.getwindowsversion().build >= 22000 "
             "and sys.version_info[:2] == (3, 12) and platform.machine().lower() in ('amd64', 'x86_64') "
             "and sys.maxsize > 2**32 else 1)")
    result = subprocess.run([str(python_exe), "-c", check], capture_output=True, timeout=10,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise ValueError("AMD ROCm on Windows requires 64-bit Python 3.12 on Windows 11. Select that interpreter in Run local model.")


def _parse_version_tuple(text):
    nums = [int(part) for part in re.findall(r"\d+", text)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def _site_packages_for_python(py_exe):
    exe_path = Path(py_exe).expanduser()
    if not exe_path.is_file():
        return [], False
    env_root = exe_path.parent.parent if exe_path.parent.name.lower() in ("scripts", "bin") else exe_path.parent
    sites = [env_root / "Lib/site-packages", *env_root.glob("lib/python*/site-packages")]
    inherits_system = False
    pyvenv = env_root / "pyvenv.cfg"
    if pyvenv.is_file():
        try:
            cfg_text = pyvenv.read_text(encoding="utf-8", errors="ignore")
            inherits_system = "include-system-site-packages = true" in cfg_text.lower()
            home_match = re.search(r"(?im)^home\s*=\s*(.+)$", cfg_text)
            ver_match = re.search(r"(?im)^version\s*=\s*(\d+)\.(\d+)", cfg_text)
            if inherits_system:
                if home_match:
                    base_root = Path(home_match.group(1).strip())
                    sites.extend([base_root / "Lib/site-packages", *base_root.glob("lib/python*/site-packages")])
                if ver_match:
                    major, minor = ver_match.groups()
                    if sys.platform == "win32":
                        appdata = os.environ.get("APPDATA")
                        if appdata:
                            sites.append(Path(appdata) / f"Python/Python{major}{minor}/site-packages")
                    else:
                        sites.append(Path.home() / f".local/lib/python{major}.{minor}/site-packages")
        except OSError:
            pass
    return [site for site in sites if site.is_dir()], inherits_system


def _inspect_python_packages(py_exe):
    """Fast filesystem inspection of a Python environment's PyTorch/Transformers readiness."""
    sites, inherits_system = _site_packages_for_python(py_exe)
    if not sites:
        return None
    has_torch = has_transformers = has_safetensors = False
    gpu_torch = False
    tf_version = (0, 0, 0)
    torch_version = (0, 0, 0)
    for site in sites:
        if (site / "torch").is_dir():
            has_torch = True
        if (site / "transformers").is_dir():
            has_transformers = True
        if (site / "safetensors").is_dir():
            has_safetensors = True
        try:
            for entry in site.iterdir():
                name = entry.name
                low = name.lower()
                if low.startswith("torch-") and low.endswith(".dist-info"):
                    has_torch = True
                    ver_str = name[len("torch-"):-len(".dist-info")]
                    torch_version = max(torch_version, _parse_version_tuple(ver_str))
                    if "+cu" in low or "+rocm" in low or (sys.platform == "darwin" and "cpu" not in low):
                        gpu_torch = True
                elif low.startswith("transformers-") and low.endswith(".dist-info"):
                    has_transformers = True
                    ver_str = name[len("transformers-"):-len(".dist-info")]
                    tf_version = max(tf_version, _parse_version_tuple(ver_str))
                elif low.startswith("safetensors-") and low.endswith(".dist-info"):
                    has_safetensors = True
        except OSError:
            continue
    # If torch is inherited from user/system site and version.py exists, check CUDA/HIP build.
    if has_torch and not gpu_torch:
        for site in sites:
            ver_file = site / "torch/version.py"
            if ver_file.is_file():
                try:
                    body = ver_file.read_text(encoding="utf-8", errors="ignore")
                    if re.search(r"cuda\s*=\s*['\"][^'\"]+['\"]", body) or re.search(r"hip\s*=\s*['\"][^'\"]+['\"]", body):
                        gpu_torch = True
                        break
                except OSError:
                    pass
    if not (has_transformers and (has_torch or inherits_system)):
        return None
    return dict(
        has_torch=has_torch,
        gpu_torch=gpu_torch,
        has_transformers=has_transformers,
        transformers_ok=tf_version == (0, 0, 0) or tf_version >= (4, 57, 0),
        transformers_version=tf_version,
        torch_version=torch_version,
        has_safetensors=has_safetensors,
    )


def _python_in_env(env_dir):
    env_dir = Path(env_dir)
    if sys.platform == "win32":
        candidates = (env_dir / "Scripts/python.exe", env_dir / "python.exe")
    else:
        candidates = (env_dir / "bin/python", env_dir / "bin/python3")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _candidate_python_executables(checkpoint_dir=None):
    """Dynamically gather local Python environments without hardcoded user paths."""
    home = Path.home()
    candidates = []  # list of (path, is_checkpoint_local)

    def add_py(path, local=False):
        if path:
            candidates.append((Path(path).expanduser(), local))

    def add_env(env_dir, local=False):
        py = _python_in_env(env_dir)
        if py:
            candidates.append((py, local))

    # 1. Explicit environment overrides
    if env_override := os.environ.get("ANNOTATOR_TRANSFORMERS_PYTHON", "").strip():
        add_py(env_override, local=True)

    # 2. Checkpoint-adjacent virtual environments (any drive or OS)
    if checkpoint_dir:
        wdir = Path(checkpoint_dir).expanduser()
        if wdir.is_dir():
            for rel in (".venv", "venv", "desktop_app/.venv"):
                add_env(wdir / rel, local=True)
            try:
                for child in sorted(wdir.iterdir()):
                    if child.is_dir() and not child.name.startswith("."):
                        for rel in (".venv", "venv", "desktop_app/.venv"):
                            add_env(child / rel, local=True)
            except OSError:
                pass
            if wdir.parent.is_dir():
                for rel in (".venv", "venv"):
                    add_env(wdir.parent / rel, local=True)

    # 3. Active virtualenv / Conda prefix from current shell
    for var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        if val := os.environ.get(var, "").strip():
            add_env(val)

    # 4. Conda / Mamba / Miniforge environments registered in ~/.conda/environments.txt
    env_list = home / ".conda/environments.txt"
    if env_list.is_file():
        try:
            for line in env_list.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line and Path(line).is_dir():
                    add_env(line)
        except OSError:
            pass

    # 5. Standard Conda / Miniconda / Miniforge roots (cross-platform)
    conda_roots = [
        home / "miniconda3", home / "anaconda3", home / "miniforge3", home / "mambaforge",
        home / ".conda",
    ]
    if conda_exe := os.environ.get("CONDA_EXE", "").strip():
        conda_roots.append(Path(conda_exe).expanduser().parent.parent)
    if sys.platform == "win32":
        for var in ("LOCALAPPDATA", "PROGRAMDATA"):
            base = os.environ.get(var, "").strip()
            if base:
                for name in ("anaconda3", "miniconda3", "miniforge3", "mambaforge"):
                    conda_roots.append(Path(base) / name)
    else:
        conda_roots.extend([Path("/opt/conda"), Path("/opt/miniconda3"), Path("/opt/anaconda3")])

    for root in conda_roots:
        envs_dir = root / "envs"
        if envs_dir.is_dir():
            try:
                for env_dir in sorted(envs_dir.iterdir()):
                    if env_dir.is_dir():
                        add_env(env_dir)
            except OSError:
                pass

    # 6. PATH & standard user Python installations
    for name in ("python", "python3"):
        found = shutil.which(name)
        if found:
            add_py(found)
    if sys.platform == "win32" and (local_app := os.environ.get("LOCALAPPDATA", "").strip()):
        py_root = Path(local_app) / "Programs/Python"
        if py_root.is_dir():
            for child in sorted(py_root.glob("Python3*"), reverse=True):
                add_py(child / "python.exe")

    seen = set()
    unique = []
    for path, local in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if not resolved.is_file():
            continue
        key = str(resolved).lower() if sys.platform == "win32" else str(resolved)
        if key not in seen:
            seen.add(key)
            unique.append((resolved, local))
    return unique


def discover_transformers_python(checkpoint_dir=None, include_external=True):
    """Find the best available local Python environment with PyTorch + Transformers."""
    current = Path(sys.executable)
    current_info = _inspect_python_packages(current)
    current_ready = (
        all(importlib.util.find_spec(pkg) is not None for pkg in ("torch", "transformers", "safetensors"))
        and (current_info is None or current_info["transformers_ok"])
    )
    if current_ready and (not include_external or (current_info and current_info["gpu_torch"])):
        return str(current)
    if not include_external:
        return str(current)

    best = None
    best_score = None
    if current_ready and current_info:
        best = str(current)
        best_score = (int(current_info["gpu_torch"]), int(current_info["transformers_ok"]), 2,
                      int(current_info["has_safetensors"]), current_info["transformers_version"], current_info["torch_version"])

    for cand, is_local in _candidate_python_executables(checkpoint_dir=checkpoint_dir):
        info = _inspect_python_packages(cand)
        if not info or not info["transformers_ok"]:
            continue
        score = (
            int(info["gpu_torch"]),
            int(info["has_torch"]),
            int(info["has_safetensors"]),
            int(is_local),
            info["transformers_version"],
            info["torch_version"],
        )
        if best_score is None or score > best_score:
            best_score = score
            best = str(cand)

    return best or str(current)


def _find_nvidia_smi():
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if sys.platform == "win32":
        for root_var, rel in (("SystemRoot", "System32/nvidia-smi.exe"), ("ProgramFiles", "NVIDIA Corporation/NVSMI/nvidia-smi.exe")):
            base = os.environ.get(root_var, "").strip()
            if base:
                cand = Path(base) / rel
                if cand.is_file():
                    return str(cand)
    return None


def recommended_pytorch_build():
    """Use a conservative NVIDIA wheel recommendation when the GPU is identifiable."""
    executable = _find_nvidia_smi()
    if executable and sys.platform in ("win32", "linux"):
        try:
            output = subprocess.run([executable, "--query-gpu=driver_version,compute_cap",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
            recommended = None
            for row in output.splitlines():
                driver, capability = row.split(",", 1)
                major = int(driver.split(".")[0])
                if major >= 581 and float(capability) >= 8:
                    return "NVIDIA CUDA 13.0"
                if major >= 561 and float(capability) >= 7.5:
                    recommended = "NVIDIA CUDA 12.6"
            return recommended
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def detect_runtime_defaults():
    """Suggest model runtimes from the installed display devices and driver."""
    nvidia = recommended_pytorch_build()
    if nvidia:
        if sys.platform != "win32":
            return nvidia, None
        try:
            result = subprocess.run([_find_nvidia_smi()], capture_output=True, text=True, check=True,
                                    timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            version = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", result.stdout)
            if version and tuple(map(int, version.groups())) >= (13, 4):
                return nvidia, "CUDA 13.4"
        except (OSError, TypeError, subprocess.SubprocessError):
            pass
        return nvidia, "Vulkan"
    amd = False
    if sys.platform == "win32":
        powershell = shutil.which("powershell.exe")
        if powershell:
            try:
                devices = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command",
                    "(Get-CimInstance Win32_VideoController).PNPDeviceID"], capture_output=True, text=True,
                    check=True, timeout=6, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
                amd = any("VEN_1002" in entry.upper() for entry in devices.splitlines())
            except (OSError, subprocess.SubprocessError):
                pass
    elif sys.platform == "linux":
        for vendor in Path("/sys/class/drm").glob("card[0-9]*/device/vendor"):
            try:
                if vendor.read_text().strip().lower() == "0x1002":
                    amd = True
                    break
            except OSError:
                continue

    if amd:
        if sys.platform == "win32":
            return "AMD ROCm 7.2.1 (Windows)", "Vulkan"
        return "AMD ROCm 7.2 (Linux)", None
    return "CPU only", "CPU" if sys.platform == "win32" else None


def transformers_install_commands(python_exe, build):
    """Install one matched PyTorch distribution before installing Transformers from PyPI."""
    backend = PYTORCH_BUILDS[build]
    pip = [str(python_exe), "-m", "pip", "--disable-pip-version-check", "install", "--only-binary=:all:"]
    source = pytorch_source(build)
    if backend == "rocm7.2.1":
        yield "Installing AMD ROCm components…", pip[:-1] + ["--no-cache-dir", *[f"{source}/{package}" for package in (
            "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl", "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
            "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl", "rocm-7.2.1.tar.gz",
        )]]
        yield f"Installing PyTorch ({build})…", pip + [
            f"{source}/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
            f"{source}/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
        ]
    elif source:
        yield f"Installing PyTorch ({build})…", pip + ["--index-url", source,
            f"torch==2.14.1+{backend}", f"torchvision==0.29.1+{backend}"]
    yield "Installing Transformers dependencies…", pip + ["transformers>=4.57", "safetensors>=0.4", "Pillow>=9.2"]


def probe_python_environment(python_exe):
    """Check that inference dependencies import in the selected interpreter."""
    exe = Path(python_exe).expanduser() if python_exe else None
    if not exe or not exe.is_file():
        return dict(ok=False, summary="Select a valid python.exe first.")
    script = (
        "import json, torch, safetensors, transformers\n"
        "from transformers import AutoModelForImageTextToText, AutoProcessor\n"
        "cuda_device = cuda_error = None\n"
        "if torch.version.cuda or torch.version.hip:\n"
        "    try:\n"
        "        torch.ones(1, device='cuda').add_(1).item()\n"
        "        cuda_device = torch.cuda.get_device_name(0)\n"
        "    except (AssertionError, RuntimeError) as exc:\n"
        "        cuda_error = str(exc)\n"
        "print(json.dumps({'torch': torch.__version__, 'transformers': transformers.__version__, "
        "'safetensors': safetensors.__version__, 'cuda_build': torch.version.cuda, "
        "'hip_build': torch.version.hip, 'cuda_device': cuda_device, 'cuda_error': cuda_error}))\n"
    )
    try:
        res = subprocess.run(
            [str(exe), "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=45,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0:
            return dict(ok=False, summary=f"Environment check failed: {(res.stderr or res.stdout).strip().splitlines()[-1][:260]}")
        payload = json.loads(res.stdout.strip().splitlines()[-1])
        backend = "ROCm" if payload["hip_build"] else "CUDA" if payload["cuda_build"] else None
        if payload["cuda_device"]:
            device = f"{backend} ready · {payload['cuda_device']}"
        elif backend:
            device = f"{backend} {payload['hip_build'] or payload['cuda_build']} installed, GPU check failed: {payload['cuda_error']}"
        else:
            device = "CPU available · CUDA and ROCm GPU acceleration unavailable"
        versions = " · ".join(f"{name} {payload[name]}" for name in ("torch", "transformers", "safetensors"))
        return dict(ok=True, cuda=backend == "CUDA" and bool(payload["cuda_device"]), cuda_build=payload["cuda_build"],
                    gpu_ready=bool(payload["cuda_device"]), gpu_backend=backend, summary=f"{device} · {versions}")
    except Exception as exc:
        return dict(ok=False, summary=f"Environment check error: {exc}")


def _llama_options(executable, gpu_layers, adapter):
    probe = subprocess.run([str(executable), "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace", timeout=10,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if probe.returncode:
        raise ValueError("llama-server --help failed. Check the runtime and its companion libraries.")
    flags = probe.stdout.split()
    options = []
    if gpu_layers is not None:
        options.extend(["-ngl", str(int(gpu_layers))])
    else:
        if "--fit" not in flags:
            raise ValueError("Automatic memory fitting requires a newer llama-server. Install the Studio runtime or select a build with --fit.")
        options.extend(["--fit", "on"])
        if adapter != "wevisone_native" and "--fit-ctx" in flags:
            # The landmark request sends both the overview and the crop.
            options.extend(["--fit-ctx", "8192"])
    if adapter != "wevisone_native" and "--image-min-tokens" in flags:
        # Match Qwarf and llama.cpp upstream guidance for Qwen-VL grounding accuracy.
        options.extend(["--image-min-tokens", "1024"])
    if "--reasoning" in flags:
        options.extend(["--reasoning", "off"])
    if "--reasoning-budget" in flags:
        options.extend(["--reasoning-budget", "0"])
    return options


def runtime_command(kind, executable, model, projector, alias, port, adapter="json", device="cuda:0", gpu_layers=None):
    executable, model = Path(executable).expanduser().resolve(), Path(model).expanduser().resolve()
    if not executable.is_file():
        raise ValueError("Choose an existing runtime executable (llama-server or python.exe).")
    if not alias.strip() or not 1024 <= port <= 65535:
        raise ValueError("Use a model alias and a port between 1024 and 65535.")
    if adapter not in ADAPTERS:
        raise ValueError("Choose an output adapter.")
    if kind == "llama.cpp":
        projector = Path(projector).expanduser().resolve()
        if not model.is_file() or model.suffix.lower() != ".gguf" or not projector.is_file() or projector.suffix.lower() != ".gguf":
            raise ValueError("Choose model and matching projector GGUF files.")
        return [str(executable), "-m", str(model), "--mmproj", str(projector), "--host", "127.0.0.1",
                "--port", str(port), "--alias", alias, "--parallel", "1", "--jinja",
                *_llama_options(executable, gpu_layers, adapter)]
    if kind == "Transformers":
        if not model.is_dir() or not (model / "config.json").is_file() or not list(model.glob("*.safetensors")):
            raise ValueError("Choose a Transformers checkpoint folder with config.json and safetensors weights.")
        return [str(executable), "-m", "annotator.transformers_server", "--checkpoint", str(model),
                "--alias", alias, "--port", str(port), "--adapter", adapter, "--device", device, "--serve"]
    raise ValueError("Unsupported runtime.")


class ManagedRuntime:
    def __init__(self):
        self.process = None
        self.thread = None
        self.cancel = threading.Event()
        self.events = queue.Queue()

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, command, port, alias, log_path, startup_timeout=600):
        if self.running:
            raise ValueError("Unload the current managed runtime first.")
        # Occupied ports are not permission to terminate another user's server.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
        self.cancel.clear()
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.events.put(("starting", str(log_path)))
        def work():
            try:
                with log_path.open("w", encoding="utf-8") as log:
                    self.process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], stdout=log,
                        stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    client = LocalVision(f"http://127.0.0.1:{port}", alias)
                    deadline = time.monotonic() + startup_timeout
                    ready = False
                    while not self.cancel.is_set():
                        if self.process.poll() is not None:
                            raise RuntimeError(
                                f"Runtime exited ({self.process.returncode}). "
                                f"Recovery: check device/VRAM or model paths and inspect log: {log_path}"
                            )
                        if not ready:
                            if time.monotonic() > deadline:
                                raise RuntimeError(
                                    f"Model startup timed out. "
                                    f"Recovery: verify hardware memory or choose a smaller quantization. Log: {log_path}"
                                )
                            try:
                                ready = alias in client.models()
                            except Exception:
                                pass
                            if ready:
                                self.events.put(("ready", client.endpoint))
                        self.cancel.wait(.3)
            except Exception as exc:
                self.events.put(("error", str(exc)))
            finally:
                if self.process is not None and self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=5)
                self.events.put(("stopped", "Managed runtime stopped."))
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def stop(self):
        self.cancel.set()


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Auto-detect GPU and PyTorch/Transformers runtime for Keypoint Studio")
    parser.add_argument("--check-pytorch", action="store_true",
                        help="Detect hardware GPU and locate or verify a PyTorch + Transformers Python environment")
    parser.add_argument("--install", action="store_true",
                        help="Install the auto-detected PyTorch + Transformers build into the current Python environment")
    parser.add_argument("--state-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if not args.check_pytorch and not args.install:
        parser.print_help()
        return 0
    state = args.state_dir or default_state_dir()
    profiles = discover_local_models(state)
    tf_profile = profiles["WeVisOne-VL-4B (Transformers)"]
    detected_py = tf_profile["executable"]
    build, llama_variant = detect_runtime_defaults()
    print(f"Detected GPU recommendation: PyTorch = {build or 'CPU only'}"
          + (f" · llama.cpp = {llama_variant}" if llama_variant else ""))
    probe = probe_python_environment(detected_py)
    if probe["ok"]:
        print(f"Transformers Python ready: {detected_py}")
        print(f"  {probe['summary']}")
        return 0
    print(f"No ready PyTorch + Transformers environment found yet (checked {detected_py}: {probe['summary']})")
    if not args.install:
        return 3
    target_build = build if build in pytorch_build_options() else "CPU only"
    print(f"Installing {target_build} + Transformers into {sys.executable} ...")
    try:
        if PYTORCH_BUILDS.get(target_build) == "rocm7.2.1":
            validate_windows_rocm_python(sys.executable)
        for label, command in transformers_install_commands(sys.executable, target_build):
            print("  " + label)
            subprocess.run(command, check=True)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"PyTorch/Transformers installation failed: {exc}")
        return 1
    verified = probe_python_environment(sys.executable)
    print("Verification:", verified["summary"])
    return 0 if verified["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
