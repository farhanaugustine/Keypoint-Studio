import socket
import time
from pathlib import Path

import pytest

from annotator.runtime import ManagedRuntime, runtime_command


def test_transformers_installer_replaces_cpu_torch_with_explicit_cuda_wheels():
    from annotator.runtime import transformers_install_commands

    steps = list(transformers_install_commands("studio/python.exe", "NVIDIA CUDA 13.0"))
    assert len(steps) == 2
    assert steps[0][1][:3] == ["studio/python.exe", "-m", "pip"]
    assert "https://download.pytorch.org/whl/cu130" in steps[0][1]
    assert "torch==2.14.1+cu130" in steps[0][1]
    assert "torchvision==0.29.1+cu130" in steps[0][1]
    assert "--index-url" not in steps[1][1]
    assert "transformers>=4.57" in steps[1][1]
    preserved = list(transformers_install_commands("studio/python.exe", "Use installed PyTorch"))
    assert len(preserved) == 1 and not any(part.startswith("torch") for part in preserved[0][1])
    cpu = list(transformers_install_commands("studio/python.exe", "CPU only"))
    assert "https://download.pytorch.org/whl/cpu" in cpu[0][1]
    assert "torch==2.14.1+cpu" in cpu[0][1]


def test_rocm_wheels_are_selected_by_platform(monkeypatch):
    from annotator import runtime

    monkeypatch.setattr(runtime.sys, "platform", "win32")
    assert "AMD ROCm 7.2 (Linux)" not in runtime.pytorch_build_options()
    windows = list(runtime.transformers_install_commands("python.exe", "AMD ROCm 7.2.1 (Windows)"))
    assert len(windows) == 3
    assert windows[0][1][-1].endswith("/rocm-7.2.1.tar.gz")
    assert windows[1][1][-2].endswith("torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl")
    monkeypatch.setattr(runtime.sys, "platform", "linux")
    assert "AMD ROCm 7.2.1 (Windows)" not in runtime.pytorch_build_options()
    linux = list(runtime.transformers_install_commands("python", "AMD ROCm 7.2 (Linux)"))
    assert "torch==2.14.1+rocm7.2" in linux[0][1]


def test_windows_amd_detection_suggests_rocm_and_vulkan(monkeypatch):
    from types import SimpleNamespace
    from annotator import runtime

    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.setattr(runtime.shutil, "which", lambda name: name if name == "powershell.exe" else None)
    monkeypatch.setattr(runtime.subprocess, "run", lambda *args, **kwargs:
                        SimpleNamespace(stdout="PCI\\VEN_1002&DEV_744C\n"))
    assert runtime.detect_runtime_defaults() == ("AMD ROCm 7.2.1 (Windows)", "Vulkan")


def test_rocm_diagnostic_distinguishes_hip_from_nvidia_cuda(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from annotator import runtime

    exe = tmp_path / "python.exe"
    exe.touch()
    response = {"torch": "2.9.1+rocm7.2.1", "transformers": "5.0", "safetensors": "0.7", "hip_build": "7.2.1",
                "cuda_build": None, "cuda_device": "AMD Radeon RX 9070 XT", "cuda_error": None}
    monkeypatch.setattr(runtime.subprocess, "run", lambda *args, **kwargs:
                        SimpleNamespace(returncode=0, stdout=json.dumps(response)))
    result = runtime.probe_python_environment(exe)
    assert result["ok"] and result["gpu_ready"] and result["gpu_backend"] == "ROCm"
    assert result["summary"].startswith("ROCm ready")


def test_runtime_commands_use_explicit_files_and_loopback(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr("annotator.runtime.subprocess.run", lambda *a, **kw:
                        SimpleNamespace(returncode=0, stdout="--fit [on|off] --fit-ctx N --image-min-tokens N --reasoning [on|off|auto] --reasoning-budget N"))
    exe = tmp_path / "runtime.exe"
    model, proj = tmp_path / "model.gguf", tmp_path / "mmproj.gguf"
    for path in (exe, model, proj):
        path.touch()
    command = runtime_command("llama.cpp", exe, model, proj, "my-model", 8093)
    assert command[0] == str(exe) and command[command.index("--host") + 1] == "127.0.0.1"
    assert set(command).isdisjoint({"-ngl", "--fit-target", "-c", "--ctx-size", "-t", "--threads"})
    assert command[command.index("--fit") + 1] == "on"
    assert command[command.index("--fit-ctx") + 1] == "8192"
    assert command[command.index("--image-min-tokens") + 1] == "1024"
    assert command[command.index("--reasoning") + 1] == "off"
    assert command[command.index("--reasoning-budget") + 1] == "0"
    native_command = runtime_command("llama.cpp", exe, model, proj, "native", 8093, "wevisone_native")
    assert "--fit-ctx" not in native_command
    assert "--image-min-tokens" not in native_command
    with pytest.raises(ValueError, match="projector"):
        runtime_command("llama.cpp", exe, model, tmp_path / "missing.gguf", "my-model", 8093)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").touch()
    command = runtime_command("Transformers", exe, checkpoint, "", "native", 8093, "wevisone_native")
    assert command[command.index("--adapter") + 1] == "wevisone_native"


def test_occupied_port_does_not_launch_or_kill_external_server(tmp_path, monkeypatch):
    import annotator.runtime as runtime
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *a, **k: pytest.fail("Must not launch on an occupied port"))
    manager = ManagedRuntime()
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        with pytest.raises(OSError):
            manager.start(["fake"], server.getsockname()[1], "alias", tmp_path / "runtime.log")
        assert not manager.running and server.fileno() >= 0


def test_manager_stops_only_owned_process(tmp_path, monkeypatch):
    import annotator.runtime as runtime
    class Process:
        returncode = None
        terminated = False
        def poll(self): return self.returncode
        def terminate(self): self.terminated = True; self.returncode = -1
        def wait(self, timeout=None): return self.returncode
    owned = Process()
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *a, **k: owned)
    monkeypatch.setattr(runtime.LocalVision, "models", lambda self: ["alias"])
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    manager = ManagedRuntime()
    manager.start(["fake"], port, "alias", tmp_path / "runtime.log")
    deadline = time.monotonic() + 2
    while manager.process is None and time.monotonic() < deadline:
        time.sleep(.01)
    manager.stop()
    manager.thread.join(timeout=2)
    assert owned.terminated and not manager.running


def test_transformers_low_reserves_answer_and_separates_reasoning(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import numpy as np
    from annotator import transformers_server as bridge

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        tokenizer = SimpleNamespace(get_vocab=lambda: {"</think>": 4},
                                    decode=lambda ids, **kw: ",".join(map(str, ids)))
        def apply_chat_template(self, messages, **kwargs):
            return "think" if kwargs["enable_thinking"] else "direct"
        def __call__(self, text, **kwargs):
            assert text == ["think"]
            return Inputs(input_ids=np.array([[0]]))

    def generate(logits_processor, **kwargs):
        scores = logits_processor[0](np.array([[0, 1, 2]]), np.ones((1, 8)))
        assert scores.argmax() == 4 and np.isfinite(scores).sum() == 1
        return np.array([[0, 1, 2, 4, 5, 7]])

    engine = bridge.Engine.__new__(bridge.Engine)
    engine.processor = Processor()
    engine.model = SimpleNamespace(generate=generate, generation_config=SimpleNamespace(eos_token_id=7))
    engine.args = SimpleNamespace(adapter="json", alias="qwen", device="cpu", context=64)
    engine.info = {}
    engine.torch = SimpleNamespace(inference_mode=nullcontext)
    monkeypatch.setattr(bridge, "decode_request", lambda *args: ([], [], 8))
    result = engine.infer({"reasoning_effort": "low"})
    assert result["choices"][0]["message"] == {"role": "assistant", "reasoning_content": "1,2", "content": "5"}
    engine.args.adapter = "wevisone_native"
    with pytest.raises(ValueError, match="WeVisOne"):
        engine.infer({"reasoning_effort": "low"})


def test_profile_persistence_and_capability_readiness_matrix(tmp_path):
    from annotator.runtime import (
        assess_profile_readiness,
        discover_local_models,
        load_saved_profiles,
        save_runtime_profile,
    )

    # Clean state directory without Qwarf fallback
    clean = discover_local_models(tmp_path, include_qwarf=False)
    assert clean["Qwen3.8 (llama.cpp GGUF)"]["executable"] == ""
    assert clean["Qwen3.8 (llama.cpp GGUF)"]["model"] == ""
    assert clean["WeVisOne-VL-4B (Transformers)"]["model"] == ""

    info_missing = assess_profile_readiness(clean["Qwen3.8 (llama.cpp GGUF)"])
    assert not info_missing["executable_ready"]
    assert not info_missing["assets_ready"]
    assert info_missing["qwen_thinking_supported"]

    # Create a mock WeVisOne checkpoint and persist its keypoint profile.
    chk = tmp_path / "wevisone_chk"
    chk.mkdir()
    (chk / "config.json").write_text("{}")
    (chk / "model.safetensors").touch()
    py_exe = tmp_path / "python.exe"
    py_exe.touch()

    profile = dict(
        kind="Transformers",
        adapter="wevisone_native",
        executable=str(py_exe),
        model=str(chk),
        projector="",
        alias="wevisone-vl-4b",
        port="8092",
        device="cuda:0",
    )
    save_runtime_profile(tmp_path, "WeVisOne-VL-4B (Transformers)", profile)
    assert "WeVisOne-VL-4B (Transformers)" in load_saved_profiles(tmp_path)

    rediscovered = discover_local_models(tmp_path, include_qwarf=False)
    assert rediscovered["WeVisOne-VL-4B (Transformers)"]["model"] == str(chk)
    info_wevis = assess_profile_readiness(rediscovered["WeVisOne-VL-4B (Transformers)"])
    assert info_wevis["executable_ready"] and info_wevis["assets_ready"]
    assert not info_wevis["qwen_thinking_supported"]


def test_discover_local_models_prefers_newest_numeric_qwarf_core_build(tmp_path, monkeypatch):
    from annotator import runtime

    fake_home = tmp_path / "home"
    for build in ("b9964-cu13.3", "b11556-cu13.4", "b12255-cu13.5"):
        exe = fake_home / ".qwarf/core" / build / "llama-server.exe"
        exe.parent.mkdir(parents=True)
        exe.touch()
    monkeypatch.setattr(runtime.Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(runtime, "installed_server", lambda _state_dir=None: None)
    profiles = runtime.discover_local_models(tmp_path / "state", include_qwarf=True)
    assert Path(profiles["Qwen3.8 (llama.cpp GGUF)"]["executable"]).parent.name == "b12255-cu13.5"


def test_discover_local_models_finds_wevisone_venv_when_studio_venv_lacks_torch(tmp_path, monkeypatch):
    from annotator import runtime

    state = tmp_path / "state"
    chk = state / "models" / "WeVisOne-VL-4B"
    chk.mkdir(parents=True)
    (chk / "config.json").write_text("{}")
    (chk / "model.safetensors").touch()
    (chk / "mask_decoder.pt").touch()
    venv_py = chk / "WeVisOne-VL-main/desktop_app/.venv/Scripts/python.exe"
    venv_py.parent.mkdir(parents=True)
    venv_py.touch()
    site = venv_py.parent.parent / "Lib/site-packages"
    (site / "torch").mkdir(parents=True)
    (site / "torch-2.11.0+cu130.dist-info").mkdir(parents=True)
    (site / "transformers").mkdir(parents=True)
    (site / "transformers-5.12.0.dist-info").mkdir(parents=True)
    (site / "safetensors").mkdir(parents=True)
    monkeypatch.setattr(runtime.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(runtime.Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))
    for var in ("PROGRAMDATA", "LOCALAPPDATA", "CONDA_EXE", "CONDA_PREFIX", "VIRTUAL_ENV", "ANNOTATOR_TRANSFORMERS_PYTHON"):
        monkeypatch.delenv(var, raising=False)
    profiles = runtime.discover_local_models(state, include_qwarf=True)
    assert Path(profiles["WeVisOne-VL-4B (Transformers)"]["executable"]) == venv_py


def test_discover_transformers_python_prefers_gpu_conda_env_dynamically(tmp_path, monkeypatch):
    from annotator import runtime

    fake_home = tmp_path / "home"
    cpu_env = fake_home / "miniconda3/envs/cpu_only"
    gpu_env = fake_home / "miniconda3/envs/ml_cuda"
    for env_dir, torch_dist in ((cpu_env, "torch-2.11.0+cpu.dist-info"), (gpu_env, "torch-2.11.0+cu130.dist-info")):
        py = env_dir / ("python.exe" if runtime.sys.platform == "win32" else "bin/python")
        py.parent.mkdir(parents=True)
        py.touch()
        site = env_dir / ("Lib/site-packages" if runtime.sys.platform == "win32" else "lib/python3.11/site-packages")
        (site / "torch").mkdir(parents=True)
        (site / torch_dist).mkdir(parents=True)
        (site / "transformers").mkdir(parents=True)
        (site / "transformers-5.1.0.dist-info").mkdir(parents=True)
        (site / "safetensors").mkdir(parents=True)
        (site / "safetensors-0.7.0.dist-info").mkdir(parents=True)
    conda_file = fake_home / ".conda/environments.txt"
    conda_file.parent.mkdir(parents=True)
    conda_file.write_text(f"{cpu_env}\n{gpu_env}\n", encoding="utf-8")

    monkeypatch.setattr(runtime.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(runtime.Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(runtime, "_candidate_python_executables", lambda checkpoint_dir=None: [
        (cpu_env / ("python.exe" if runtime.sys.platform == "win32" else "bin/python"), False),
        (gpu_env / ("python.exe" if runtime.sys.platform == "win32" else "bin/python"), False),
    ])
    chosen = Path(runtime.discover_transformers_python(include_external=True))
    assert chosen.parent == (gpu_env if runtime.sys.platform == "win32" else gpu_env / "bin")

