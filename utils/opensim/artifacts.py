"""Strict discovery for the explicit merged-model artifact contract."""
from __future__ import annotations

import json
from pathlib import Path


REQUIRED_KEYS = {
    "model", "marker_set", "scale_setup", "ik_setup", "scaled_model",
    "trc", "ik_motion", "ik_quality",
}


def load_artifact_manifest(location: str | Path) -> dict:
    path = Path(location).expanduser().resolve()
    roots = [path] if path.is_dir() else list(path.parents)
    candidates = []
    for root in roots:
        direct = root / "opensim_result.json"
        if direct.is_file():
            candidates.append(direct)
        candidates.extend(root.glob("*/opensim_result.json"))
        if candidates:
            break
    if not candidates:
        raise FileNotFoundError(f"No opensim_result.json artifact contract near {path}")
    manifest_path = max(set(candidates), key=lambda item: item.stat().st_mtime)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing = REQUIRED_KEYS - payload.keys()
    if missing:
        raise ValueError(f"Incomplete OpenSim artifact manifest {manifest_path}: {sorted(missing)}")
    for key in ("model", "marker_set", "scale_setup", "ik_setup", "scaled_model", "trc", "ik_motion"):
        artifact = Path(payload[key]).expanduser().resolve()
        if "LaiUhlrich" in str(artifact):
            raise ValueError(f"Legacy Lai artifact rejected for {key}: {artifact}")
        if not artifact.is_file():
            raise FileNotFoundError(artifact)
        payload[key] = str(artifact)
    payload["manifest"] = str(manifest_path)
    return payload
