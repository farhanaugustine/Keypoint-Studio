import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from annotator.model_download import select_manifest, verify_file, download


def entry(name, content=b"data"):
    return dict(name=name, size=len(content), sha256=hashlib.sha256(content).hexdigest())


def test_gguf_requires_projector_and_all_shards():
    names = ["model-00001-of-00002.gguf", "model-00002-of-00002.gguf", "mmproj.gguf"]
    info = dict(repo_id="owner/model", revision="a" * 40, files=[entry(n) for n in names])
    with pytest.raises(ValueError, match="mmproj"):
        select_manifest(info, "GGUF", names[:2])
    with pytest.raises(ValueError, match="shard"):
        select_manifest(info, "GGUF", [names[0], names[2]])
    assert len(select_manifest(info, "GGUF", names)["files"]) == 3


def test_manifest_paths_and_integrity(tmp_path):
    info = dict(repo_id="owner/model", revision="a" * 40, files=[entry("../outside.safetensors")])
    with pytest.raises(ValueError, match="unsafe"):
        select_manifest(info, "Transformers")
    path = tmp_path / "weights"
    path.write_bytes(b"data")
    verify_file(path, entry("weights"))
    path.write_bytes(b"fail")
    with pytest.raises(ValueError, match="checksum"):
        verify_file(path, entry("weights"))


def test_failed_download_does_not_publish_ready_installation(tmp_path, monkeypatch):
    import huggingface_hub
    def fetch(repo, name, revision, local_dir):
        path = Path(local_dir) / name
        path.write_bytes(b"fail")
        return path
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    manifest = dict(repo_id="owner/model", revision="a" * 40, files=[entry("model.safetensors")])
    destination = tmp_path / "model"
    with pytest.raises(ValueError, match="checksum"):
        download(manifest, destination, tmp_path / "status.json")
    assert not (destination / "installation.json").exists()


def test_complete_download_verifies_before_marking_assets_only(tmp_path, monkeypatch):
    import json
    import huggingface_hub
    def fetch(repo, name, revision, local_dir):
        assert revision == "a" * 40
        path = Path(local_dir) / name
        path.write_bytes(b"data")
        return path
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    manifest = dict(repo_id="owner/model", revision="a" * 40, files=[entry("model.safetensors"), entry("mask_decoder.pt")])
    destination = tmp_path / "model"
    download(manifest, destination, tmp_path / "status.json")
    result = json.loads((destination / "installation.json").read_text())
    assert result["status"] == "assets_verified" and result["runtime_status"] == "not_loaded"
