"""Hub acquisition worker. Importing this module never downloads or loads weights."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import shutil
import sys


def inspect_repository(repo_id):
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo_id, files_metadata=True)
    files = []
    for sibling in info.siblings:
        lfs = sibling.lfs
        files.append(dict(name=sibling.rfilename, size=sibling.size,
            sha256=(lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None,
            blob_id=sibling.blob_id))
    return dict(repo_id=repo_id, revision=info.sha,
                license=getattr(info.card_data, "license", None), files=files)


def select_manifest(info, format_name, selected=()):
    files = info["files"] if format_name == "Transformers" else [f for f in info["files"] if f["name"] in selected]
    if not files:
        raise ValueError("Select model files first.")
    for row in files:
        name = PurePosixPath(row["name"])
        if name.is_absolute() or ".." in name.parts or "\\" in row["name"] or ":" in row["name"]:
            raise ValueError("Repository contains an unsafe file path.")
    if format_name == "GGUF":
        names = [f["name"].lower() for f in files]
        if not any(n.endswith(".gguf") and "mmproj" not in n for n in names):
            raise ValueError("Select a GGUF model (all shards if split).")
        if not any(n.endswith(".gguf") and "mmproj" in n for n in names):
            raise ValueError("Select the matching mmproj GGUF for vision input.")
        # Reject incomplete split sets instead of publishing a broken installation.
        import re
        for name in names:
            match = re.search(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", name)
            if match:
                prefix, _, total = match.groups()
                required = {f"{prefix}-{i:05d}-of-{int(total):05d}.gguf" for i in range(1, int(total) + 1)}
                if not required.issubset(names):
                    raise ValueError("Select every shard in the split GGUF set.")
    elif format_name != "Transformers":
        raise ValueError("Unknown download format.")
    elif not any(f["name"].endswith(".safetensors") for f in files):
        raise ValueError("This Transformers download path requires safetensors weights.")
    return dict(repo_id=info["repo_id"], revision=info["revision"], license=info.get("license"),
                format=format_name, files=files)


def verify_file(path, record):
    path = Path(path)
    if record.get("size") is not None and path.stat().st_size != record["size"]:
        raise ValueError("Downloaded file size mismatch: " + record["name"])
    expected = record.get("sha256") or record.get("blob_id")
    if not expected:
        raise ValueError("No integrity metadata available for " + record["name"])
    digest = hashlib.sha256() if record.get("sha256") else hashlib.sha1()
    if not record.get("sha256"):
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError("Downloaded checksum mismatch: " + record["name"])


def write_status(path, **value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value), encoding="utf-8")
    temp.replace(path)


def download(manifest, destination, status):
    from huggingface_hub import hf_hub_download
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    required = sum(f["size"] or 0 for f in manifest["files"] if not (destination / f["name"]).exists())
    if shutil.disk_usage(destination).free < required:
        raise ValueError("Not enough free space for the selected files.")
    marker = destination / "installation.json"
    if marker.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous["revision"] != manifest["revision"] or previous["repo_id"] != manifest["repo_id"]:
            raise ValueError("Choose another folder: it contains a different installation.")
        marker.unlink()  # recreated only after the complete re-verification
    for index, entry in enumerate(manifest["files"]):
        write_status(status, state="downloading", file=entry["name"], completed=index, total=len(manifest["files"]))
        local = hf_hub_download(manifest["repo_id"], entry["name"], revision=manifest["revision"], local_dir=destination)
        write_status(status, state="verifying", file=entry["name"], completed=index, total=len(manifest["files"]))
        verify_file(local, entry)
    write_status(marker, **dict(manifest, status="assets_verified", runtime_status="not_loaded"))
    write_status(status, state="complete", completed=len(manifest["files"]), total=len(manifest["files"]), destination=str(destination))


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    status = Path(request["status"])
    try:
        download(request["manifest"], request["destination"], status)
    except Exception as exc:
        write_status(status, state="error", error=str(exc))
        raise
