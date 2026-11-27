from annotator import launcher


def test_preflight_reports_broken_dependencies_and_exact_interpreter(monkeypatch, capsys):
    original = launcher.importlib.import_module
    def broken(module):
        if module == "PIL.ImageTk":
            raise ImportError("binary compatibility failure")
        return original(module)
    monkeypatch.setattr(launcher.importlib, "import_module", broken)
    assert launcher.main(["--check"]) == 2
    output = capsys.readouterr().out
    assert launcher.sys.executable in output
    assert "binary compatibility failure" in output
    assert "pip install -e ." in output


def test_help_does_not_require_desktop_dependencies(monkeypatch):
    import pytest
    monkeypatch.setattr(launcher, "check_environment", lambda: pytest.fail("Help should not import desktop dependencies"))
    with pytest.raises(SystemExit) as exit_info:
        launcher.main(["--help"])
    assert exit_info.value.code == 0

