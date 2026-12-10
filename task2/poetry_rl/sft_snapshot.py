"""Persist the final SFT update before validation, independent of Trainer's optimizer checkpoint."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from .training import _fsync_path, _write_json


_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_snapshot(output):
    directory = Path(output) / "final-snapshot"
    if not directory.exists():
        return None
    manifest = directory.parent / "manifest.json"
    record = json.loads((directory / "snapshot.json").read_bytes())
    if (record["version"] != 1 or record["manifest_sha256"] != _sha256(manifest)
            or record["step"] != json.loads(manifest.read_bytes())["config"]["max_steps"]):
        raise ValueError(f"SFT snapshot belongs to a different training run: {directory}")
    if record["files"] != {name: _sha256(directory / name) for name in _ADAPTER_FILES}:
        raise ValueError(f"SFT snapshot adapter checksum mismatch: {directory}")
    return record["report"]


def write_snapshot(output, model, step, report):
    output = Path(output)
    manifest = output / "manifest.json"
    if step != json.loads(manifest.read_bytes())["config"]["max_steps"]:
        raise ValueError("A final SFT snapshot requires the last optimizer update.")
    if read_snapshot(output) is not None:
        raise FileExistsError(f"A final SFT snapshot already exists in {output}")
    # Stage on the same filesystem so a single rename publishes both the weights and their receipt.
    pending = Path(tempfile.mkdtemp(prefix=".final-snapshot-", dir=output))
    try:
        model.save_pretrained(str(pending), safe_serialization=True)
        for name in _ADAPTER_FILES:
            path = pending / name
            if not path.stat().st_size:
                raise ValueError(f"Empty SFT snapshot file: {path}")
            _fsync_path(path)
        _write_json(pending / "snapshot.json", {
            "version": 1, "step": step, "manifest_sha256": _sha256(manifest),
            "files": {name: _sha256(pending / name) for name in _ADAPTER_FILES},
            "report": report,
        })
        pending.rename(output / "final-snapshot")
        _fsync_path(output)
    finally:
        if pending.exists():
            shutil.rmtree(pending)
