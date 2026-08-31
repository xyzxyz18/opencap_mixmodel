"""Pure SMPL/SMPL-X geometry to merged-model marker contract."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


DEFAULT_MAPPING = Path(__file__).resolve().with_name("marker_mapping.json")


def mapped_markers_from_geometry(vertices_value, joints_value, mapping_path=DEFAULT_MAPPING):
    """Sample configured native joints and surface vertices without regressors."""
    mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))["markers"]

    def numpy_frames(value):
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        value = np.asarray(value)
        while value.ndim > 3 and value.shape[0] == 1:
            value = value[0]
        if value.ndim != 3 or value.shape[-1] != 3:
            raise ValueError(
                f"Expected frame geometry shaped (frames, points, 3), got {value.shape}"
            )
        return value

    vertices = numpy_frames(vertices_value)
    joints = numpy_frames(joints_value)
    if len(vertices) != len(joints):
        raise ValueError("SMPL-X vertices and native joints have different frame counts")
    names, columns = [], []
    for marker in mapping:
        source = marker["source"]
        if source["type"] == "joint":
            geometry = joints
        elif source["type"] == "vertex":
            geometry = vertices
        else:
            raise ValueError(
                f"Unsupported source type {source['type']!r} for {marker['name']}"
            )
        index = int(source["index"])
        if index < 0 or index >= geometry.shape[1]:
            raise IndexError(f"{marker['name']} source index {index} outside {geometry.shape}")
        names.append(marker["name"])
        columns.append(geometry[:, index, :])
    positions = np.stack(columns, axis=1)
    if not np.isfinite(positions).all():
        raise ValueError("Mapped markers contain NaN or infinite values")
    return names, positions
