#!/usr/bin/env python3
"""Mac-friendly RGB -> GVHMR -> SMPL -> virtual markers -> OpenSim pipeline."""
from __future__ import annotations

import json
import argparse
import importlib
import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from utils.opensim.marker_contract import mapped_markers_from_geometry


ROOT = Path(__file__).resolve().parent
MARKER_MAPPING_JSON = ROOT / "utils" / "opensim" / "marker_mapping.json"


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value, dtype=np.float32)


def normalize_smpl_params(params: dict[str, Any]) -> dict[str, np.ndarray]:
    """Normalize GVHMR output to a stable, standard-SMPL (72 pose DoF) contract."""
    required = ("global_orient", "body_pose", "betas", "transl")
    missing = [key for key in required if key not in params]
    if missing:
        raise ValueError(f"GVHMR output is missing SMPL fields: {', '.join(missing)}")

    orient = _numpy(params["global_orient"]).reshape(-1, 3)
    body = _numpy(params["body_pose"]).reshape(orient.shape[0], -1)
    if body.shape[1] == 63:
        # GVHMR predicts the 21 SMPL-X body joints. Standard SMPL has two extra
        # hand joints, so append neutral rotations to produce its 69-D body pose.
        body = np.pad(body, ((0, 0), (0, 6)))
    if body.shape[1] != 69:
        raise ValueError(f"Expected 63-D SMPL-X or 69-D SMPL body pose, got {body.shape}")

    transl = _numpy(params["transl"]).reshape(-1, 3)
    betas = _numpy(params["betas"])
    if betas.ndim == 1:
        betas = np.repeat(betas[None], orient.shape[0], axis=0)
    elif betas.shape[0] == 1:
        betas = np.repeat(betas, orient.shape[0], axis=0)
    betas = betas.reshape(orient.shape[0], -1)[:, :10]

    arrays = {"global_orient": orient, "body_pose": body, "betas": betas, "transl": transl}
    lengths = {array.shape[0] for array in arrays.values()}
    if lengths != {orient.shape[0]} or orient.shape[0] < 2:
        raise ValueError(f"GVHMR returned inconsistent or too-short SMPL arrays: {lengths}")
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("GVHMR returned NaN or infinite SMPL values")
    return arrays


def virtual_markers_from_gvhmr(
    vertices_smplx_world: Any, joints_smplx_world: Any
) -> tuple[list[str], np.ndarray]:
    """Sample OpenCap surface markers and joint-centre markers from GVHMR."""
    vertices = _numpy(vertices_smplx_world)
    joints = _numpy(joints_smplx_world)
    if vertices.ndim != 3 or vertices.shape[2] != 3:
        raise ValueError(f"Expected SMPL-X vertices shaped (frames, vertices, 3), got {vertices.shape}")
    if joints.ndim != 3 or joints.shape[0] != vertices.shape[0] or joints.shape[1] < 22:
        raise ValueError(f"Expected at least 22 SMPL-X joints for every frame, got {joints.shape}")

    try:
        return mapped_markers_from_geometry(vertices, joints, MARKER_MAPPING_JSON)
    except IndexError as exc:
        raise ValueError(
            "GVHMR did not expose native SMPL-X vertices. Install a GVHMR build with "
            "MotionResult.vertices_world_smplx support and authenticate the SMPL-X model."
        ) from exc


def write_trc(path: Path, marker_names: list[str], markers: np.ndarray, fps: float) -> Path:
    """Write metre-valued markers in OpenSim axes (X forward, Y up, Z right)."""
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError(f"Invalid GVHMR frame rate: {fps}")
    values = np.asarray(markers, dtype=np.float64).copy()
    # SMPL: X left, Y up, Z forward -> OpenSim: X forward, Y up, Z right.
    values = values[..., [2, 1, 0]]
    values[..., 2] *= -1
    values[..., 1] -= np.nanmin(values[..., 1])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"PathFileType\t4\t(X/Y/Z)\t{path.name}\n")
        stream.write("DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n")
        stream.write(f"{fps:g}\t{fps:g}\t{len(values)}\t{len(marker_names)}\tm\t{fps:g}\t1\t{len(values)}\n")
        stream.write("Frame#\tTime\t" + "\t\t\t".join(marker_names) + "\n")
        stream.write("\t\t" + "\t".join(f"{axis}{i}" for i in range(1, len(marker_names) + 1) for axis in "XYZ") + "\n")
        for frame, row in enumerate(values, 1):
            flat = "\t".join(f"{number:.8f}" for number in row.reshape(-1))
            stream.write(f"{frame}\t{(frame - 1) / fps:.8f}\t{flat}\n")
    return path


def _result_field(result: Any, name: str) -> Any:
    try:
        return getattr(result, name)
    except AttributeError as exc:
        raise RuntimeError(
            f"Installed GVHMR does not provide MotionResult.{name}; install gvhmr>=1.4 with SMPL-X support"
        ) from exc


def _native_smplx_geometry(
    params: dict[str, Any], device: str | None, chunk_size: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """Generate native SMPL-X geometry without GVHMR's optional SMPL renderer."""
    import torch
    from gvhmr.utils.device import to_device
    from gvhmr.utils.smplx_utils import make_smplx

    target = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = make_smplx("supermotion").to(target).eval()
    frame_count = int(params["transl"].shape[0])
    vertices: list[np.ndarray] = []
    joints: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, frame_count, chunk_size):
            stop = min(start + chunk_size, frame_count)
            chunk = {key: value[start:stop] for key, value in params.items()}
            output = model(**to_device(chunk, target))
            vertices.append(output.vertices.detach().cpu().numpy())
            joints.append(output.joints[:, :24].detach().cpu().numpy())
    return np.concatenate(vertices), np.concatenate(joints)


def run_gvhmr_to_opensim(
    video_path: str | os.PathLike[str], output_dir: str | os.PathLike[str], *,
    mass: float = 75.0, height: float = 1.75,
    static_camera: bool = True, camera: str | None = None,
    device: str | None = None, opensim_python: str | None = None,
    run_opensim: bool = True, render: bool = False,
) -> dict[str, Any]:
    """Execute the complete replacement pipeline and return stable artifact paths."""
    video = Path(video_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Input video does not exist: {video}")
    output.mkdir(parents=True, exist_ok=True)

    try:
        import gvhmr
    except ImportError as exc:
        raise RuntimeError(
            "GVHMR is not installed. On macOS run `python -m pip install 'gvhmr[preproc]'`, "
            "then `gvhmr auth smplx` and `gvhmr auth smpl`."
        ) from exc

    kwargs: dict[str, Any] = {
        "static_camera": static_camera, "render": render,
        "output_dir": str(output / "GVHMR"),
    }
    if camera:
        kwargs["camera"] = camera
    if device:
        kwargs["device"] = device
    # Some phone MOV files advertise one more frame than PyAV can actually
    # decode. GVHMR's tracker uses the advertised count while pose/features use
    # decoded frames, so align every per-frame model input at the final loading
    # boundary. Patching is scoped to this call and the web worker is serial.
    try:
        gvhmr_demo = importlib.import_module("gvhmr.cli.demo")
    except (ImportError, ModuleNotFoundError):  # lightweight mocked GVHMR in unit tests
        gvhmr_demo = None

    original_load_data_dict = gvhmr_demo.load_data_dict if gvhmr_demo else None

    def load_aligned_data_dict(cfg, flip_test=False):
        data = original_load_data_dict(cfg, flip_test=flip_test)
        frame_keys = ("bbx_xys", "kp2d", "K_fullimg", "cam_angvel", "f_imgseq")
        lengths = {key: len(data[key]) for key in frame_keys if key in data}
        common_length = min(lengths.values())
        declared_length = int(data["length"])
        if any(length != common_length for length in lengths.values()) or declared_length != common_length:
            warnings.warn(
                f"GVHMR frame counts disagree {lengths}, declared={declared_length}; "
                f"using {common_length} decodable frames",
                RuntimeWarning,
                stacklevel=2,
            )
            for key in frame_keys:
                if key in data:
                    data[key] = data[key][:common_length]
            data["length"] = data["length"].new_tensor(common_length)
            if "flip_test" in data:
                for key in frame_keys:
                    if key in data["flip_test"]:
                        data["flip_test"][key] = data["flip_test"][key][:common_length]
                data["flip_test"]["length"] = data["flip_test"]["length"].new_tensor(common_length)
        return data

    if gvhmr_demo:
        gvhmr_demo.load_data_dict = load_aligned_data_dict
    try:
        result = gvhmr.recover(str(video), **kwargs)
    finally:
        if gvhmr_demo:
            gvhmr_demo.load_data_dict = original_load_data_dict
    world_params_raw = _result_field(result, "smpl_params_world")
    camera_params_raw = _result_field(result, "smpl_params_camera")
    params = normalize_smpl_params(world_params_raw)
    fps = float(getattr(result, "fps", 30.0))

    smpl_path = output / "standard_smpl.npz"
    np.savez_compressed(smpl_path, **params, fps=np.float32(fps), schema="opencap.standard_smpl.v1")
    vertices_world, joints_world = _native_smplx_geometry(world_params_raw, device)
    _, joints_camera = _native_smplx_geometry(camera_params_raw, device)
    marker_names, markers = virtual_markers_from_gvhmr(vertices_world, joints_world)
    trial = video.stem
    trc_path = write_trc(output / "MarkerData" / trial / f"{trial}.trc", marker_names, markers, fps)
    velocity = np.linalg.norm(np.diff(markers, axis=0), axis=2).mean(axis=1)
    static_index = int(np.argmin(velocity)) if len(velocity) else 0
    static_trc_path = write_trc(
        output / "MarkerData" / trial / f"{trial}_static.trc",
        marker_names, markers[static_index:static_index + 1], fps,
    )
    nodes_path = output / f"{trial}_keypoints_3d_cam.pkl"
    with nodes_path.open("wb") as stream:
        pickle.dump(joints_camera, stream)

    artifacts: dict[str, Any] = {
        "backend": "gvhmr", "smpl_file": str(smpl_path), "trc_file": str(trc_path),
        "static_trc": str(static_trc_path),
        "keypoints_3d_cam": str(nodes_path), "fps": fps, "frame_count": len(markers),
    }
    if run_opensim:
        configured_runner = opensim_python or os.environ.get("OPENCAP_OPENSIM_PYTHON")
        common_runner = Path("/opt/anaconda3/envs/opensim/bin/python")
        runner = Path(
            configured_runner
            or (common_runner if common_runner.is_file() else sys.executable)
        ).expanduser()
        manifest = output / "opensim_result.json"
        command = [str(runner), str(ROOT / "scripts" / "trc_to_opensim.py"), "--trc", str(trc_path),
                   "--scale-trc", str(static_trc_path),
                   "--output", str(output), "--trial", trial, "--mass", str(mass),
                   "--height", str(height), "--manifest", str(manifest)]
        command.extend(["--hmr-backend", "gvhmr", "--pose-source", "GVHMR refined SMPL-X"])
        completed = subprocess.run(command, cwd=str(ROOT), text=True, capture_output=True)
        if completed.returncode:
            tail = "\n".join((completed.stdout + "\n" + completed.stderr).splitlines()[-20:])
            raise RuntimeError(f"OpenSim Scale/IK failed with {runner}:\n{tail}")
        artifacts.update(json.loads(manifest.read_text(encoding="utf-8")))
        artifacts["scaled_model_file"] = artifacts["scaled_model"]
        artifacts["ik_file"] = artifacts["ik_motion"]

    manifest_path = output / "gvhmr_opensim_manifest.json"
    manifest_path.write_text(json.dumps(artifacts, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts["manifest"] = str(manifest_path)
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RGB -> GVHMR -> standard SMPL -> virtual markers -> OpenSim"
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mass", type=float, default=75.0)
    parser.add_argument("--height", type=float, default=1.75)
    parser.add_argument("--camera", choices=("vggt", "dust3r", "static"), default="static")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--opensim-python")
    parser.add_argument("--skip-opensim", action="store_true")
    args = parser.parse_args()
    camera = None if args.camera == "static" else args.camera
    result = run_gvhmr_to_opensim(
        args.video, args.output, mass=args.mass, height=args.height,
        static_camera=args.camera == "static", camera=camera, device=args.device,
        opensim_python=args.opensim_python, run_opensim=not args.skip_opensim,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
