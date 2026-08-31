#!/usr/bin/env python3
"""Run the bundled 118-muscle solver from explicit OpenCap artifacts.

OpenCap Monocular normally exports 24/25-node SMPL/OpenPose poses, while the
browser prototype in ``rgb_muscle`` was originally written around 33
MediaPipe landmarks.  This module keeps the official monocular kinematics and
describes the actual node layout in a small manifest instead of pretending the
pose has 33 nodes. Compatible merged-model IK is reused directly; no Lai MOT
retargeting or runtime dependency on the read-only reference projects exists.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


SMPL24_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee",
    "right_knee", "spine2", "left_ankle", "right_ankle", "spine3",
    "left_foot", "right_foot", "neck", "left_collar", "right_collar",
    "head", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "jaw", "head_top",
]

OPENPOSE25_NAMES = [
    "nose", "neck", "right_shoulder", "right_elbow", "right_wrist",
    "left_shoulder", "left_elbow", "left_wrist", "pelvis", "right_hip",
    "right_knee", "right_ankle", "left_hip", "left_knee", "left_ankle",
    "right_eye", "left_eye", "right_ear", "left_ear", "left_big_toe",
    "left_small_toe", "left_heel", "right_big_toe", "right_small_toe",
    "right_heel",
]

CANONICAL_EDGES = [
    ("pelvis", "spine1"), ("spine1", "spine2"), ("spine2", "spine3"),
    ("spine3", "neck"), ("neck", "head"),
    ("pelvis", "left_hip"), ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"), ("left_ankle", "left_foot"),
    ("pelvis", "right_hip"), ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"), ("right_ankle", "right_foot"),
    ("neck", "left_shoulder"), ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"), ("neck", "right_shoulder"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
]

OPENPOSE_EDGES = [
    ("neck", "nose"), ("neck", "left_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("neck", "right_shoulder"), ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"), ("neck", "pelvis"),
    ("pelvis", "left_hip"), ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"), ("left_ankle", "left_big_toe"),
    ("left_ankle", "left_heel"), ("pelvis", "right_hip"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("right_ankle", "right_big_toe"), ("right_ankle", "right_heel"),
]

MOTION_ALIASES = {
    "squat": "squats", "squatting": "squats", "squats": "squats",
    "sit_to_stand": "sit_to_stand", "sit-to-stand": "sit_to_stand",
    "sit to stand": "sit_to_stand", "sts": "sit_to_stand",
    "walk": "walking", "walking": "walking", "run": "running",
    "running": "running", "jump": "jumping", "jumping": "jumping",
    "other": "other",
}

FULLBODY_MODEL = Path(__file__).resolve().parent / "utils" / "opensim" / "Model" / "finalmodel" / "Gait2354_MoBL_ARMS_FullBody.osim"
FULLBODY_MARKERS = Path(__file__).resolve().parent / "utils" / "opensim" / "Model" / "Gait2354_MoBL_ARMS_FullBody_markers_SMPL.xml"
FULLBODY_IK_SETUP = Path(__file__).resolve().parent / "utils" / "opensim" / "IK" / "Setup_IK_Gait2354_MoBL_ARMS_FullBody_SMPL.xml"
PIPELINE_REVISION = "fullbody-smpl-joint-centres-wrap-v4"


@dataclass(frozen=True)
class OpenCapArtifacts:
    root: Path
    trc: Path
    ik: Path | None
    keypoints: Path | None
    scaled_model: Path | None = None


def _newest(paths: Sequence[Path]) -> Path | None:
    files = [path for path in paths if path.is_file()]
    return max(files, key=lambda path: path.stat().st_mtime) if files else None


def discover_artifacts(result_dir: Path) -> OpenCapArtifacts:
    """Find outputs below either a case directory or a single trial directory."""
    root = result_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"OpenCap result directory does not exist: {root}")
    for manifest_name in ("opensim_result.json", "gvhmr_opensim_manifest.json"):
        manifest_path = root / manifest_name
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            trc_value = manifest.get("trc") or manifest.get("trc_file")
            ik_value = manifest.get("ik_motion") or manifest.get("ik_file")
            if trc_value:
                trc = Path(trc_value).resolve()
                ik = Path(ik_value).resolve() if ik_value else None
                if trc.is_file() and (ik is None or ik.is_file()):
                    if any("LaiUhlrich" in str(value) for value in (trc, ik)):
                        raise ValueError("Legacy Lai artifacts are not valid full-body inputs")
                    keypoints = _newest(
                        list(root.glob("*_keypoints_3d_cam.pkl"))
                        + list(root.glob("*_optimized.pkl"))
                    )
                    scaled_value = manifest.get("scaled_model") or manifest.get("scaled_model_file")
                    scaled_model = Path(scaled_value).resolve() if scaled_value else None
                    return OpenCapArtifacts(
                        root=root, trc=trc, ik=ik, keypoints=keypoints,
                        scaled_model=scaled_model,
                    )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
    trc = _newest(list(root.glob("MarkerData/**/*.trc")) + list(root.glob("*.trc")))
    if trc is None:
        raise FileNotFoundError(f"No OpenCap TRC found below {root}")
    ik = _newest(list(root.glob("OpenSim/IK/**/*.mot")))
    keypoints = _newest(
        list(root.glob("*_keypoints_3d_cam.pkl"))
        + list(root.glob("*_optimized.pkl"))
    )
    return OpenCapArtifacts(root=root, trc=trc, ik=ik, keypoints=keypoints)


def _shape(value: Any) -> tuple[int, ...]:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return tuple(int(part) for part in shape)
    if isinstance(value, (list, tuple)):
        return (len(value),) + (_shape(value[0]) if value else ())
    return ()


def _extract_joint_array(value: Any) -> Any:
    if isinstance(value, dict):
        if "joints" in value:
            return value["joints"]
        if "0" in value:
            return _extract_joint_array(value["0"])
        for child in value.values():
            try:
                return _extract_joint_array(child)
            except ValueError:
                continue
        raise ValueError("pickle contains no joints array")
    shape = _shape(value)
    if len(shape) >= 2 and shape[-1] == 3:
        return value
    raise ValueError(f"unsupported joint array shape: {shape}")


def _load_joint_array(path: Path) -> Any:
    with path.open("rb") as stream:
        return _extract_joint_array(pickle.load(stream))


def inspect_nodes(path: Path | None) -> dict[str, Any]:
    """Return node metadata without hard-coding a 33-landmark layout."""
    if path is None:
        return {"count": 0, "names": [], "edges": [], "source": None}
    joints = _load_joint_array(path)
    shape = _shape(joints)
    count = shape[-2]
    if count == 25:
        names, named_edges, profile = OPENPOSE25_NAMES, OPENPOSE_EDGES, "openpose25"
    elif count >= 24:
        names = SMPL24_NAMES + [f"node_{index}" for index in range(24, count)]
        named_edges, profile = CANONICAL_EDGES, "smpl"
    else:
        names = [f"node_{index}" for index in range(count)]
        named_edges, profile = [], "generic"
    index = {name: position for position, name in enumerate(names)}
    edges = [[index[a], index[b]] for a, b in named_edges if a in index and b in index]
    return {
        "count": count,
        "names": names,
        "edges": edges,
        "profile": profile,
        "shape": list(shape),
        "source": str(path),
    }


def export_pose_frames(path: Path | None, target: Path, layout: dict[str, Any]) -> Path | None:
    """Write compact browser-readable frames while retaining the real node count."""
    if path is None:
        return None
    joints = _load_joint_array(path)
    values = joints.tolist() if hasattr(joints, "tolist") else joints
    shape = _shape(values)
    while len(shape) > 3 and shape[0] == 1:
        values = values[0]
        shape = _shape(values)
    if len(shape) == 2 and shape[-1] == 3:
        values = [values]
        shape = _shape(values)
    if len(shape) != 3 or shape[-2:] != (layout["count"], 3):
        raise ValueError(f"cannot export joint frames with shape {shape}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({
        "schema": "opencap-pose-nodes.v1",
        "node_count": layout["count"],
        "node_names": layout["names"],
        "edges": layout["edges"],
        "frames": values,
    }, separators=(",", ":")) + "\n", encoding="utf-8")
    return target


def trc_time_range(path: Path) -> tuple[float, float]:
    times: list[float] = []
    frame_header_seen = False
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        columns = line.strip().split()
        if columns and columns[0].lower() in {"frame#", "frame"}:
            frame_header_seen = True
            continue
        if not frame_header_seen:
            continue
        if len(columns) < 2:
            continue
        try:
            int(columns[0])
            times.append(float(columns[1]))
        except ValueError:
            continue
    if len(times) < 2 or times[-1] <= times[0]:
        raise ValueError(f"TRC has no valid increasing time range: {path}")
    return times[0], times[-1]


def is_fullbody_coordinate_motion(path: Path | None) -> bool:
    """Reject legacy Lai MOT files before the muscle solver can reuse them."""
    if path is None or not path.is_file():
        return False
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    try:
        end_header = next(i for i, line in enumerate(lines) if line.strip().lower() == "endheader")
        labels = set(lines[end_header + 1].split())
    except (StopIteration, IndexError):
        return False
    return {
        "pelvis_tx", "knee_angle_r", "shoulder_elv_r", "elbow_flexion_r",
    }.issubset(labels)


def load_ik_quality(root: Path) -> dict[str, Any] | None:
    for path in (root / "opensim_result.json", root / "gvhmr_opensim_manifest.json"):
        if path.is_file():
            try:
                quality = json.loads(path.read_text(encoding="utf-8")).get("ik_quality")
                if isinstance(quality, dict):
                    return quality
            except (OSError, TypeError, ValueError):
                pass
    return None


def normalize_motion_type(value: str | None) -> str:
    return MOTION_ALIASES.get((value or "other").strip().lower(), "other")


def _solver_script() -> Path:
    script = Path(__file__).resolve().parent / "scripts" / "run_finalmodel_pipeline.py"
    if not script.is_file():
        raise FileNotFoundError(
            "Bundled 118-muscle solver is missing from scripts/run_finalmodel_pipeline.py"
        )
    return script


def run_muscle_postprocess(
    result_dir: str | Path,
    *,
    mass: float,
    height: float,
    motion_type: str = "squats",
    rgb_muscle_root: str | Path | None = None,
    opensim_python: str | Path | None = None,
    skip_solver: bool = False,
) -> dict[str, Any]:
    artifacts = discover_artifacts(Path(result_dir))
    motion_type = normalize_motion_type(motion_type)
    project_root = Path(__file__).resolve().parent
    output = artifacts.root / "MuscleAnalysis"
    activation = output / "Dynamics" / "demo" / "finalmodel_activations.mot"
    manifest_path = output / "muscle_manifest.json"
    start, end = trc_time_range(artifacts.trc)
    ik_quality = load_ik_quality(artifacts.root)
    if ik_quality is not None and not ik_quality.get("passed", False):
        raise RuntimeError("Muscle analysis rejected because full-body IK quality did not pass")
    if not skip_solver and activation.is_file() and manifest_path.is_file():
        try:
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                cached.get("subject") == {"mass_kg": mass, "height_m": height}
                and cached.get("pipeline_revision") == PIPELINE_REVISION
                and cached.get("muscle_activation", {}).get("motion_type") == motion_type
                and cached.get("kinematics", {}).get("trc") == str(artifacts.trc)
            ):
                return {**cached, "manifest": str(manifest_path)}
        except (OSError, ValueError, TypeError):
            pass
    if not skip_solver:
        solver_python = (
            opensim_python
            or os.environ.get("OPENCAP_OPENSIM_PYTHON")
            or os.environ.get("RGB_MUSCLE_OPENSIM_PYTHON")
            or (
                "/opt/anaconda3/envs/opensim/bin/python"
                if Path("/opt/anaconda3/envs/opensim/bin/python").is_file()
                else sys.executable
            )
        )
        command = [
            str(Path(solver_python).expanduser().resolve()),
            str(_solver_script()), str(artifacts.trc),
            "--mass", str(mass), "--height", str(height),
            "--motion-type", motion_type, "--start", str(start),
            "--end", str(end), "--output", str(output),
            "--model", str(FULLBODY_MODEL),
            "--markers", str(FULLBODY_MARKERS),
            "--ik-setup", str(FULLBODY_IK_SETUP),
        ]
        # GVHMR has already solved the merged model directly. Reuse that exact
        # coordinate motion for muscle analysis instead of running a second IK
        # implementation or retargeting through Lai coordinates.
        if is_fullbody_coordinate_motion(artifacts.ik):
            command.extend(["--ik-input", str(artifacts.ik)])
            if artifacts.scaled_model and artifacts.scaled_model.is_file():
                command.extend(["--model", str(artifacts.scaled_model), "--model-is-scaled"])
        subprocess.run(command, cwd=project_root, check=True)
        if not activation.is_file():
            raise RuntimeError("118-muscle solver completed without an activation MOT")
    node_layout = inspect_nodes(artifacts.keypoints)
    pose_frames_path = export_pose_frames(
        artifacts.keypoints, output / "pose_nodes.json", node_layout,
    )
    node_layout["frames_file"] = str(pose_frames_path) if pose_frames_path else None
    manifest = {
        "schema": "opencap-monocular-muscle.v1",
        "pipeline_revision": PIPELINE_REVISION,
        "kinematics": {
            "trc": str(artifacts.trc),
            "ik": str(output / "Kinematics" / "demo.mot"),
            "time_range": [start, end],
            "quality": ik_quality,
            "source_scaled_model": str(artifacts.scaled_model) if artifacts.scaled_model else None,
        },
        "subject": {"mass_kg": mass, "height_m": height},
        "pose_nodes": node_layout,
        "muscle_activation": {
            "file": str(activation),
            "model": "Gait2354_MoBL_ARMS_FullBody_SO",
            "expected_muscles": 118,
            "solver": "OpenSim Static Optimization",
            "motion_type": motion_type,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return {**manifest, "manifest": str(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--mass", type=float, required=True)
    parser.add_argument("--height", type=float, required=True)
    parser.add_argument("--motion-type", default="squats")
    parser.add_argument("--rgb-muscle-root", type=Path)
    parser.add_argument("--opensim-python", type=Path)
    parser.add_argument("--skip-solver", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    result = run_muscle_postprocess(
        args.result_dir, mass=args.mass, height=args.height,
        motion_type=args.motion_type, rgb_muscle_root=args.rgb_muscle_root,
        opensim_python=args.opensim_python, skip_solver=args.skip_solver,
    )
    print(result["manifest"])


if __name__ == "__main__":
    main()
