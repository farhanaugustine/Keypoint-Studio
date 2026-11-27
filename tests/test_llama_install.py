import hashlib
from io import BytesIO
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from annotator import llama_install
from annotator.model_dialog import ModelDialog


def test_cancel_at_confirmation_never_starts_installer(tmp_path, monkeypatch):
    dialog = SimpleNamespace(installing=False, variant=SimpleNamespace(get=lambda: "CPU"), state_dir=tmp_path,
                             discovered={"Qwen3.8 (llama.cpp GGUF)": {"executable": ""}})
    prompts = []
    def decline(title, text, **kwargs):
        prompts.append(text)
        assert kwargs["default"] == "no"
        return False
    monkeypatch.setattr("annotator.model_dialog.messagebox.askyesno", decline)
    monkeypatch.setattr("annotator.model_dialog.threading.Thread", lambda **kw: pytest.fail("Download started"))
    ModelDialog.install_runtime(dialog)
    assert len(prompts) == 1
    assert all(s in prompts[0] for s in ("b11556", "CPU", "19.5 MB", llama_install.SOURCE, str(tmp_path)))
    assert not list(tmp_path.iterdir())


def test_discovered_qwarf_build_is_reused_without_download(tmp_path, monkeypatch):
    exe = tmp_path / "b11556-cu13.4" / "llama-server.exe"
    exe.parent.mkdir()
    exe.touch()
    used = []
    dialog = SimpleNamespace(installing=False, variant=SimpleNamespace(get=lambda: "CUDA 13.4"),
                             discovered={"Qwen3.8 (llama.cpp GGUF)": {"executable": str(exe)}},
                             use_installed_runtime=used.append)
    monkeypatch.setattr("annotator.model_dialog.messagebox.askyesno", lambda *a, **k: pytest.fail("Unexpected download"))
    ModelDialog.install_runtime(dialog)
    assert used == [exe]


@pytest.mark.parametrize("corrupt", [True, False])
def test_verified_runtime_publication(tmp_path, monkeypatch, corrupt):
    raw = BytesIO()
    with ZipFile(raw, "w") as archive:
        archive.writestr("bin/llama-server.exe", b"test server")
        archive.writestr("bin/ggml.dll", b"test dll")
    data = raw.getvalue()
    digest = "0" * 64 if corrupt else hashlib.sha256(data).hexdigest()
    monkeypatch.setitem(llama_install.BUNDLES, "CPU", [("cpu.zip", len(data), digest)])
    monkeypatch.setattr(llama_install, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(llama_install.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(llama_install, "urlopen", lambda *a, **kw: BytesIO(data))
    def probe(*args, **kwargs):
        assert not corrupt and args[0][-1] == "--version"
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(llama_install.subprocess, "run", probe)
    if corrupt:
        with pytest.raises(ValueError, match="checksum"):
            llama_install.install(tmp_path, "CPU", lambda msg: None, Event())
        assert llama_install.installed_server(tmp_path) is None
    else:
        exe = llama_install.install(tmp_path, "CPU", lambda msg: None, Event())
        assert exe == llama_install.installed_server(tmp_path)
        assert exe.with_name("ggml.dll").read_bytes() == b"test dll"
