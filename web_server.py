#!/usr/bin/env python3
"""Local one-click web UI for OpenCap Monocular and 118-muscle analysis."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse
from email.parser import BytesParser
from email.policy import default as email_policy
from http.cookies import SimpleCookie


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
RESULTS_ROOT = Path(os.environ.get("OPENCAP_RESULTS_ROOT", ROOT / "results")).expanduser().resolve()
UPLOAD_ROOT = Path(os.environ.get("OPENCAP_UPLOAD_ROOT", ROOT / "web_runs")).expanduser().resolve()
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="opencap-web")
HMR_BACKEND_LABELS = {
    "gvhmr": "GVHMR",
    "wham": "WHAM + OpenCap OptimizePose",
}


def normalize_hmr_backend(value: str | None) -> str:
    """Accept only the two HMR implementations wired to the shared backend."""
    backend = (value or "gvhmr").strip().lower()
    if backend not in HMR_BACKEND_LABELS:
        raise ValueError("姿态流程必须选择 GVHMR 或 WHAM + OpenCap")
    return backend


def hmr_backend_label(backend: str) -> str:
    return HMR_BACKEND_LABELS[normalize_hmr_backend(backend)]


class MultipartForm(dict):
    def getfirst(self, name: str, fallback=None):
        value = self.get(name, fallback)
        return value if isinstance(value, str) else fallback


class UploadedField:
    def __init__(self, filename: str, data: bytes):
        self.filename = filename
        self.file = io.BytesIO(data)


def parse_multipart_form(headers, stream, length: int) -> MultipartForm:
    """Parse browser multipart uploads on Python 3.13+, where cgi was removed."""
    content_type = headers.get("Content-Type", "")
    raw = stream.read(length)
    message = BytesParser(policy=email_policy).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode()
        + raw
    )
    if not message.is_multipart():
        raise ValueError("无效的 multipart/form-data 请求")
    form = MultipartForm()
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename is not None:
            form[name] = UploadedField(filename, payload)
        else:
            form[name] = payload.decode(part.get_content_charset() or "utf-8")
    return form


def update_job(job_id: str, **changes) -> None:
    with JOBS_LOCK:
        JOBS[job_id].update(changes)


def public_job(job: dict) -> dict:
    keys = (
        "id", "status", "stage", "progress", "message", "error",
        "result_urls", "node_count", "muscle_count", "mode", "aggregation",
        "display_name", "updated_at", "pipeline_label", "hmr_backend",
    )
    return {key: job[key] for key in keys if key in job}


def discover_job_ids(
    results_root: Path, upload_root: Path, in_memory_ids=(),
) -> list[str]:
    """Discover web job IDs, including e/n-suffixed comparison result folders."""
    candidates = set(in_memory_ids)
    for root in (results_root, upload_root):
        if not root.is_dir():
            continue
        for path in root.iterdir():
            name = path.name
            if re.fullmatch(r"[a-f0-9]{32}", name):
                candidates.add(name)
            elif re.fullmatch(r"[a-f0-9]{32}[en]", name):
                candidates.add(name[:32])
    return sorted(candidates)


def list_existing_jobs() -> list[dict]:
    with JOBS_LOCK:
        in_memory_ids = tuple(JOBS)
    jobs = []
    for job_id in discover_job_ids(RESULTS_ROOT, UPLOAD_ROOT, in_memory_ids):
        job = get_or_recover_job(job_id)
        if job is not None:
            jobs.append(public_job(job))
    return sorted(jobs, key=lambda job: job.get("updated_at", 0), reverse=True)


def read_subject_metadata(path: Path) -> tuple[float, float]:
    """Read the two scalar fields needed for model scaling without PyYAML."""
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if ":" not in line or line[:1].isspace():
            continue
        key, value = line.split(":", 1)
        if key.strip() in {"height_m", "mass_kg"}:
            values[key.strip()] = float(value.strip())
    height, mass = values.get("height_m"), values.get("mass_kg")
    if height is None or mass is None or not 1.0 <= height <= 2.5 or not 20 <= mass <= 300:
        raise ValueError(f"元数据缺少有效身高或体重：{path}")
    return height, mass


def resolve_opensim_python() -> Path:
    candidates = [
        os.environ.get("OPENCAP_OPENSIM_PYTHON"),
        os.environ.get("RGB_MUSCLE_OPENSIM_PYTHON"),
        Path("/opt/anaconda3/envs/opensim/bin/python"),
        ROOT.parent / "pastwork" / "mint_demo" / ".conda-opencap-x86" / "bin" / "python",
        Path(sys.executable),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser().resolve()
    raise FileNotFoundError("没有找到包含 OpenSim 的 Python 环境")


def regenerate_trial(result_root: Path, metadata: Path, opensim_python: Path) -> dict:
    """Regenerate only full-body IK and muscle analysis from an existing TRC."""
    from muscle_pipeline import run_muscle_postprocess

    trcs = list(result_root.glob("MarkerData/**/*.trc"))
    if not trcs:
        raise FileNotFoundError(f"已有任务缺少 TRC：{result_root}")
    trc = max(trcs, key=lambda path: path.stat().st_mtime)
    old_manifests = list(result_root.glob("MuscleAnalysis/muscle_manifest.json"))
    motion_type = "squats"
    old = None
    if old_manifests:
        try:
            old = json.loads(old_manifests[0].read_text(encoding="utf-8"))
            motion_type = old.get("muscle_activation", {}).get("motion_type", motion_type)
        except (OSError, TypeError, ValueError):
            pass
    if metadata.is_file():
        height, mass = read_subject_metadata(metadata)
    elif old and isinstance(old.get("subject"), dict):
        height = float(old["subject"]["height_m"])
        mass = float(old["subject"]["mass_kg"])
    else:
        raise FileNotFoundError(f"缺少身高体重元数据：{metadata}")
    opensim_manifest = result_root / "opensim_result.json"
    completed = subprocess.run([
        str(opensim_python), str(ROOT / "scripts" / "trc_to_opensim.py"),
        "--trc", str(trc), "--output", str(result_root), "--trial", trc.stem,
        "--mass", str(mass), "--height", str(height),
        "--manifest", str(opensim_manifest),
    ], cwd=ROOT, text=True, capture_output=True)
    if completed.returncode:
        details = "\n".join((completed.stdout + "\n" + completed.stderr).splitlines()[-12:])
        raise RuntimeError(f"合成模型 IK 失败：\n{details}")
    muscle = run_muscle_postprocess(
        result_root, mass=mass, height=height, motion_type=motion_type,
        opensim_python=opensim_python,
    )
    manifest_path = Path(muscle["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    kinematics, model, marked_model = find_finalmodel_artifacts(result_root)
    return {
        "activation": Path(manifest["muscle_activation"]["file"]),
        "pose": Path(manifest["pose_nodes"]["frames_file"]),
        "manifest": manifest_path,
        "kinematics": kinematics, "model": model, "marked_model": marked_model,
        "node_count": manifest["pose_nodes"]["count"],
    }


def result_root_from_activation(path: str | Path) -> Path:
    """Resolve `<trial>/MuscleAnalysis/Dynamics/demo/*.mot` back to `<trial>`."""
    activation = Path(path).resolve()
    for parent in activation.parents:
        if parent.name == "MuscleAnalysis":
            result_root = parent.parent
            try:
                result_root.relative_to(RESULTS_ROOT)
            except ValueError as exc:
                raise ValueError(f"任务结果不在本项目 results 中：{result_root}") from exc
            return result_root
    raise ValueError(f"无法从激活文件定位试次目录：{activation}")


def complete_comparison_files(files: dict[str, Path]) -> dict[str, Path]:
    """Add the model files paired with expert/novice coordinate MOT files."""
    completed = dict(files)
    for subject in ("expert", "novice"):
        kinematics = completed.get(f"{subject}_kinematics")
        if not kinematics:
            continue
        model = kinematics.parent.parent / "Model" / "Gait2354_MoBL_ARMS_FullBody_marked.osim"
        if model.is_file():
            completed.setdefault(f"{subject}_model", model)
    return completed


def regenerate_existing_job(job_id: str) -> None:
    """Worker used by the history-page regeneration button."""
    try:
        job = get_or_recover_job(job_id)
        if job is None:
            raise FileNotFoundError("任务不存在")
        opensim_python = resolve_opensim_python()
        upload_dir = UPLOAD_ROOT / job_id
        if job.get("mode") == "comparison":
            expert_root = result_root_from_activation(job["files"]["expert_activation"])
            novice_root = result_root_from_activation(job["files"]["novice_activation"])
            update_job(job_id, status="running", stage="专家 · 合成模型 IK", progress=12,
                       message="正在从专家 TRC 重新生成合成模型运动学")
            expert = regenerate_trial(
                expert_root,
                upload_dir / "expert_metadata.yaml", opensim_python,
            )
            update_job(job_id, stage="初学者 · 合成模型 IK", progress=54,
                       message="专家已完成，正在重新生成初学者结果")
            novice = regenerate_trial(
                novice_root,
                upload_dir / "novice_metadata.yaml", opensim_python,
            )
            update_job(job_id, stage="重新生成对比报告", progress=94,
                       message="正在汇总新合成模型的肌肉激活")
            comparison_json, report_csv, payload = create_comparison_report(
                expert["activation"], novice["activation"], upload_dir / "report",
            )
            files = complete_comparison_files({
                "expert_activation": expert["activation"],
                "novice_activation": novice["activation"],
                "expert_pose": expert["pose"], "novice_pose": novice["pose"],
                "comparison": comparison_json, "report_csv": report_csv,
                "expert_kinematics": expert["kinematics"],
                "novice_kinematics": novice["kinematics"],
                "expert_model": expert["marked_model"],
                "novice_model": novice["marked_model"],
            })
            completed = {
                "id": job_id, "status": "completed", "stage": "完成", "progress": 100,
                "message": f"已用合成模型重新生成并比较 {len(payload['muscles'])} 条肌肉",
                "files": {key: str(value) for key, value in files.items()},
                "result_urls": {key: f"/api/jobs/{job_id}/files/{key}" for key in files},
                "node_count": novice["node_count"], "muscle_count": len(payload["muscles"]),
                "aggregation": payload["aggregation"], "mode": "comparison",
                "display_name": job.get("display_name", f"专家对比 · {job_id[:8]}"),
                "updated_at": time.time(), "pipeline_label": "合成模型 · 新流程",
            }
            persistence = {key: value for key, value in completed.items() if key != "result_urls"}
            (upload_dir / "comparison_job.json").write_text(
                json.dumps(persistence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
        else:
            update_job(job_id, status="running", stage="合成模型 IK", progress=20,
                       message="正在从已有 TRC 重新生成运动学和肌肉激活")
            result_manifests = list((RESULTS_ROOT / job_id).glob("*/MuscleAnalysis/muscle_manifest.json"))
            if not result_manifests:
                raise FileNotFoundError("已有任务缺少肌肉分析目录")
            result_root = max(result_manifests, key=lambda path: path.stat().st_mtime).parent.parent
            generated = regenerate_trial(result_root, upload_dir / "metadata.yaml", opensim_python)
            files = {key: value for key, value in generated.items() if key != "node_count"}
            video = next((path for path in upload_dir.iterdir()
                          if path.suffix.lower() in {".mp4", ".mov", ".avi", ".m4v", ".webm"}), None)
            if video is not None:
                files["video"] = video
            completed = {
                "id": job_id, "status": "completed", "stage": "完成", "progress": 100,
                "message": f"已用合成模型重新生成 {generated['node_count']} 节点姿态和 118 条肌肉激活",
                "files": {key: str(value) for key, value in files.items()},
                "result_urls": {key: f"/api/jobs/{job_id}/files/{key}" for key in files},
                "node_count": generated["node_count"], "muscle_count": 118, "mode": "single",
                "display_name": job.get("display_name", result_root.name),
                "updated_at": time.time(), "pipeline_label": "合成模型 · 新流程",
            }
        update_job(job_id, **{key: value for key, value in completed.items() if key != "id"})
    except Exception as exc:
        traceback.print_exc()
        update_job(job_id, status="failed", stage="重新生成失败", progress=0,
                   message=str(exc), error=str(exc))


def get_or_recover_job(job_id: str) -> dict | None:
    """Recover a completed on-disk job after the local server is restarted."""
    with JOBS_LOCK:
        existing = JOBS.get(job_id)
    if existing is not None:
        return existing
    comparison_job = UPLOAD_ROOT / job_id / "comparison_job.json"
    if comparison_job.is_file():
        try:
            recovered = json.loads(comparison_job.read_text(encoding="utf-8"))
            files = complete_comparison_files({
                key: Path(value) for key, value in recovered["files"].items()
            })
            if not all(path.is_file() for path in files.values()):
                return None
            recovered["files"] = {key: str(value) for key, value in files.items()}
            recovered["result_urls"] = {
                key: f"/api/jobs/{job_id}/files/{key}" for key in files
            }
            recovered.setdefault("display_name", f"专家对比 · {job_id[:8]}")
            recovered.setdefault("updated_at", comparison_job.stat().st_mtime)
            recovered.setdefault("pipeline_label", "历史对比结果 · 建议重新生成")
            recovered.setdefault("hmr_backend", "gvhmr")
            with JOBS_LOCK:
                return JOBS.setdefault(job_id, recovered)
        except (KeyError, OSError, TypeError, ValueError):
            return None
    manifests = list((RESULTS_ROOT / job_id).glob("*/MuscleAnalysis/muscle_manifest.json"))
    if not manifests:
        return None
    manifest_path = max(manifests, key=lambda path: path.stat().st_mtime)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        activation = Path(manifest["muscle_activation"]["file"])
        pose_nodes = Path(manifest["pose_nodes"]["frames_file"])
        result_root = manifest_path.parent.parent
        finalmodel_kinematics, finalmodel_model, finalmodel_marked_model = (
            find_finalmodel_artifacts(result_root)
        )
        video = next((
            path for path in (UPLOAD_ROOT / job_id).iterdir()
            if path.suffix.lower() in {".mp4", ".mov", ".avi", ".m4v", ".webm"}
        ), None) if (UPLOAD_ROOT / job_id).is_dir() else None
        files = {
            "activation": activation, "pose": pose_nodes,
            "manifest": manifest_path,
            "kinematics": finalmodel_kinematics, "model": finalmodel_model,
            "marked_model": finalmodel_marked_model,
        }
        if video is not None:
            files["video"] = video
        if not all(path.is_file() for path in files.values()):
            return None
    except (KeyError, OSError, StopIteration, TypeError, ValueError):
        return None
    backend_file = UPLOAD_ROOT / job_id / "hmr_backend.txt"
    try:
        hmr_backend = normalize_hmr_backend(backend_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        hmr_backend = "gvhmr"
    recovered = {
        "id": job_id, "status": "completed", "stage": "完成", "progress": 100,
        "message": f"已恢复 {manifest['pose_nodes']['count']} 节点姿态和 118 条肌肉激活",
        "files": {key: str(value) for key, value in files.items()},
        "result_urls": {key: f"/api/jobs/{job_id}/files/{key}" for key in files},
        "node_count": manifest["pose_nodes"]["count"], "muscle_count": 118,
        "mode": "single",
        "hmr_backend": hmr_backend,
        "display_name": result_root.name,
        "updated_at": manifest_path.stat().st_mtime,
        "pipeline_label": (
            f"{hmr_backend_label(hmr_backend)} · 混合模型"
            if manifest.get("pipeline_revision") == "fullbody-smpl-joint-centres-wrap-v4"
            else "历史结果 · 建议重新生成"
        ),
    }
    with JOBS_LOCK:
        return JOBS.setdefault(job_id, recovered)


def find_finalmodel_artifacts(result_root: Path) -> tuple[Path, Path, Path]:
    """Return the coordinate MOT, SO model, and display model as one compatible set."""
    muscle_root = result_root / "MuscleAnalysis"
    kinematics = muscle_root / "Kinematics" / "demo.mot"
    model_dir = muscle_root / "Model"
    so_model = model_dir / "Gait2354_MoBL_ARMS_FullBody_SO.osim"
    marked_model = model_dir / "Gait2354_MoBL_ARMS_FullBody_marked.osim"
    missing = [path for path in (kinematics, so_model, marked_model) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "缺少 finalmodel 配套文件：" + ", ".join(str(path) for path in missing)
        )
    return kinematics, so_model, marked_model


def _read_activations(path: Path) -> tuple[list[float], dict[str, list[float]]]:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    at = next((i + 1 for i, line in enumerate(lines) if line.strip().lower() == "endheader"), 0)
    while at < len(lines) and not lines[at].strip():
        at += 1
    if at >= len(lines):
        raise ValueError(f"肌肉激活文件没有表头：{path}")
    labels = lines[at].replace(",", " ").split()
    try:
        time_index = next(i for i, label in enumerate(labels) if label.lower() == "time")
    except StopIteration as exc:
        raise ValueError(f"肌肉激活文件缺少 time 列：{path}") from exc
    columns = {
        label.removesuffix("/activation").removesuffix("_activation"): index
        for index, label in enumerate(labels)
        if label.lower().endswith(("/activation", "_activation"))
    }
    times: list[float] = []
    values = {name: [] for name in columns}
    for line in lines[at + 1:]:
        parts = line.replace(",", " ").split()
        if len(parts) < len(labels):
            continue
        try:
            row = [float(value) for value in parts[:len(labels)]]
        except ValueError:
            continue
        times.append(row[time_index])
        for name, index in columns.items():
            values[name].append(row[index])
    if len(times) < 2 or not columns:
        raise ValueError(f"肌肉激活文件没有有效数据：{path}")
    return times, values


def _activation_integral(times: list[float], values: list[float]) -> float:
    """Time-integrated, non-negative activation for one complete trial."""
    return sum(
        max(0.0, times[index] - times[index - 1])
        * (max(0.0, values[index - 1]) + max(0.0, values[index]))
        / 2.0
        for index in range(1, min(len(times), len(values)))
    )


def create_comparison_report(
    expert_activation: Path, novice_activation: Path, output_dir: Path,
) -> tuple[Path, Path, dict]:
    """Compare each muscle's share of total activation over two complete trials."""
    expert_time, expert_values = _read_activations(expert_activation)
    novice_time, novice_values = _read_activations(novice_activation)
    muscles = sorted(set(expert_values) & set(novice_values))
    if not muscles:
        raise ValueError("专家与初学者结果没有可比较的肌肉列")
    expert_integrals = {
        muscle: _activation_integral(expert_time, expert_values[muscle])
        for muscle in muscles
    }
    novice_integrals = {
        muscle: _activation_integral(novice_time, novice_values[muscle])
        for muscle in muscles
    }
    expert_total = sum(expert_integrals.values())
    novice_total = sum(novice_integrals.values())
    if expert_total <= 0 or novice_total <= 0:
        raise ValueError("专家或初学者的整段肌肉激活总量为 0，无法计算占比")

    summary: list[dict] = []
    for muscle in muscles:
        expert_share = expert_integrals[muscle] / expert_total
        novice_share = novice_integrals[muscle] / novice_total
        row = {
            "muscle": muscle,
            "expert_share": round(expert_share, 10),
            "novice_share": round(novice_share, 10),
            "share_difference": round(novice_share - expert_share, 10),
            "expert_integrated_activation": round(expert_integrals[muscle], 10),
            "novice_integrated_activation": round(novice_integrals[muscle], 10),
        }
        summary.append(row)
    summary.sort(key=lambda row: abs(row["share_difference"]), reverse=True)
    payload = {
        "schema": "opencap-muscle-comparison.v2",
        "definition": "share = whole-trial muscle activation integral / sum of all muscle integrals; difference = novice share - expert share",
        "difference_unit": "fraction of total activation (percentage points when multiplied by 100)",
        "aggregation": "whole trial",
        "expert_total_integrated_activation": round(expert_total, 10),
        "novice_total_integrated_activation": round(novice_total, 10),
        "muscles": muscles,
        "summary": summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "muscle_comparison.json"
    csv_path = output_dir / "muscle_comparison_report.csv"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return json_path, csv_path, payload


def safe_video_name(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".m4v", ".webm"}:
        raise ValueError("仅支持 MP4、MOV、AVI、M4V 或 WebM 视频")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._")
    return f"{stem or 'input'}{suffix}"


def find_intrinsics(explicit: str = "", device: str = "") -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if path.is_file():
            return path
        raise FileNotFoundError(f"指定的相机内参不存在：{path}")
    candidates: list[Path] = []
    if device:
        normalized = device.replace("iphone", "iPhone").replace("ipad", "iPad")
        candidates.append(
            ROOT / "camera_intrinsics" / normalized / "Deployed" / "cameraIntrinsics.pickle"
        )
    candidates.extend(sorted((ROOT / "camera_intrinsics").glob("*/Deployed/cameraIntrinsics.pickle")))
    candidates.extend(sorted((ROOT / "examples" / "Intrinsics").glob("*.pickle")))
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "没有找到相机内参。请先运行 `cd installation && make setup-intrinsics`，"
        "或在网页高级设置中填写 cameraIntrinsics.pickle 的绝对路径。"
    )


def write_metadata(path: Path, *, height: float, mass: float, sex: str, device: str) -> None:
    safe_device = re.sub(r"[^A-Za-z0-9 _.-]", "", device) or "iPhone12Pro"
    path.write_text(
        f"height_m: {height}\n"
        f"mass_kg: {mass}\n"
        f"sex: {sex}\n"
        "iphoneModel:\n"
        f"  Cam0: {safe_device}\n",
        encoding="utf-8",
    )


def run_gvhmr_in_configured_environment(inputs: dict, session_id: str) -> dict | None:
    """Run GVHMR out-of-process when deployment uses an isolated CUDA env."""
    configured = os.environ.get("OPENCAP_GVHMR_PYTHON", "").strip()
    if not configured:
        return None
    python = Path(configured).expanduser().resolve()
    if not python.is_file():
        raise FileNotFoundError(f"OPENCAP_GVHMR_PYTHON 不存在：{python}")
    output = RESULTS_ROOT / session_id / Path(inputs["video"]).stem
    command = [
        str(python), str(ROOT / "gvhmr_pipeline.py"), str(inputs["video"]),
        "--output", str(output), "--mass", str(inputs["mass"]),
        "--height", str(inputs["height"]), "--camera", "static", "--device", "cuda",
    ]
    opensim_python = inputs.get("opensim_python") or os.environ.get("OPENCAP_OPENSIM_PYTHON")
    if opensim_python:
        command.extend(["--opensim-python", str(opensim_python)])
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(ROOT), environment.get("PYTHONPATH")) if part
    )
    completed = subprocess.run(
        command, cwd=ROOT, env=environment, text=True, capture_output=True,
    )
    if completed.returncode:
        details = "\n".join((completed.stdout + "\n" + completed.stderr).splitlines()[-30:])
        raise RuntimeError(f"独立 GVHMR 环境执行失败：\n{details}")
    manifest_path = output / "gvhmr_opensim_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("GVHMR 已结束，但没有生成产物清单")
    artifacts = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "video_file_path": str(Path(inputs["video"]).resolve()),
        "pose_pickle_path": artifacts["smpl_file"],
        "pipeline_manifest": str(manifest_path),
    }


def analyze_video(inputs: dict, session_id: str, on_kinematics=None) -> dict:
    """Run one video through the selected HMR and shared muscle pipeline."""
    # Heavy imports remain inside the worker so the page can report setup
    # problems even when a development host lacks the model stack.
    from run_mono_standalone import run_mono_standalone
    from muscle_pipeline import run_muscle_postprocess

    result = None
    if inputs["hmr_backend"] == "gvhmr":
        result = run_gvhmr_in_configured_environment(inputs, session_id)
    if result is None:
        result = run_mono_standalone(
            video_path=str(inputs["video"]),
            metadata_path=str(inputs["metadata"]),
            calib_path=str(inputs["calib"]),
            intrinsics_path=str(inputs["intrinsics"]),
            estimate_local_only=True,
            rerun=True,
            session_id=session_id,
            activity=inputs["activity"],
            run_muscle_activation=False,
            hmr_backend=inputs["hmr_backend"],
            opensim_python=inputs.get("opensim_python") or None,
        )
    pose_pickle = Path(result.get("pose_pickle_path") or "")
    if not pose_pickle.is_file():
        raise RuntimeError("OpenCap 单目运动学完成，但没有生成优化后的 3D 姿态")
    if on_kinematics:
        on_kinematics()
    muscle = run_muscle_postprocess(
        pose_pickle.parent,
        mass=inputs["mass"], height=inputs["height"],
        motion_type=inputs["activity"],
        rgb_muscle_root=inputs.get("rgb_muscle_root") or None,
        opensim_python=inputs.get("opensim_python") or None,
    )
    manifest_path = Path(muscle.get("manifest", ""))
    if not manifest_path.is_file():
        raise RuntimeError("单目运动学已完成，但没有生成肌肉分析清单")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    activation = Path(manifest["muscle_activation"]["file"])
    pose_nodes = Path(manifest["pose_nodes"]["frames_file"])
    if not activation.is_file() or not pose_nodes.is_file():
        raise RuntimeError("肌肉激活或 3D 节点输出缺失")
    result_root = manifest_path.parent.parent
    finalmodel_kinematics, finalmodel_model, finalmodel_marked_model = (
        find_finalmodel_artifacts(result_root)
    )
    return {
        "video": Path(result.get("video_file_path") or inputs["video"]),
        "activation": activation,
        "pose": pose_nodes,
        "manifest": manifest_path,
        "kinematics": finalmodel_kinematics,
        "model": finalmodel_model,
        "marked_model": finalmodel_marked_model,
        "node_count": manifest["pose_nodes"]["count"],
    }


def run_job(job_id: str, inputs: dict) -> None:
    try:
        backend = inputs["hmr_backend"]
        backend_label = hmr_backend_label(backend)
        update_job(
            job_id, status="running", stage=f"{backend_label} 单目运动学", progress=12,
            message=f"正在运行 {backend_label}、SMPL 虚拟标记点和混合模型 OpenSim IK",
        )
        files = analyze_video(
            inputs, job_id,
            on_kinematics=lambda: update_job(
                job_id, stage="118 条肌肉静态优化", progress=82,
                message="运动学已完成；正在使用估算 GRF 进行 OpenSim 逐帧静态优化",
            ),
        )
        node_count = files.pop("node_count")
        update_job(
            job_id, status="completed", stage="完成", progress=100,
            message=f"已生成 {node_count} 节点姿态和 118 条肌肉激活",
            files={key: str(value) for key, value in files.items()},
            result_urls={key: f"/api/jobs/{job_id}/files/{key}" for key in files},
            node_count=node_count, muscle_count=118, mode="single",
            hmr_backend=backend,
            pipeline_label=f"{backend_label} · 混合模型",
        )
    except Exception as exc:
        traceback.print_exc()
        update_job(
            job_id, status="failed", stage="失败", progress=0,
            message=str(exc), error=str(exc),
        )


def run_comparison_job(job_id: str, inputs: dict) -> None:
    try:
        backend = inputs["expert"]["hmr_backend"]
        backend_label = hmr_backend_label(backend)
        update_job(
            job_id, status="running", stage=f"专家视频 · {backend_label}", progress=8,
            message=f"正在用 {backend_label} 分析专家视频的运动学与虚拟标记点",
        )
        expert = analyze_video(
            inputs["expert"], f"{job_id}e",
            on_kinematics=lambda: update_job(
                job_id, stage="专家视频 · 肌肉优化", progress=38,
                message="专家运动学完成，正在求解 118 条肌肉激活",
            ),
        )
        update_job(
            job_id, stage=f"初学者视频 · {backend_label}", progress=52,
            message=f"专家分析完成，正在用 {backend_label} 分析初学者视频",
        )
        novice = analyze_video(
            inputs["novice"], f"{job_id}n",
            on_kinematics=lambda: update_job(
                job_id, stage="初学者视频 · 肌肉优化", progress=78,
                message="初学者运动学完成，正在求解 118 条肌肉激活",
            ),
        )
        update_job(
            job_id, stage="整段激活占比报告", progress=96,
            message="正在汇总整段动作，并计算每条肌肉占总激活量的比例",
        )
        report_dir = UPLOAD_ROOT / job_id / "report"
        comparison_json, report_csv, payload = create_comparison_report(
            expert["activation"], novice["activation"], report_dir,
        )
        files = complete_comparison_files({
            "expert_activation": expert["activation"],
            "novice_activation": novice["activation"],
            "expert_pose": expert["pose"], "novice_pose": novice["pose"],
            "comparison": comparison_json, "report_csv": report_csv,
            "expert_kinematics": expert["kinematics"],
            "novice_kinematics": novice["kinematics"],
            "expert_model": expert["marked_model"],
            "novice_model": novice["marked_model"],
        })
        completed = {
            "id": job_id, "status": "completed", "stage": "完成", "progress": 100,
            "message": f"双视频分析完成，已比较 {len(payload['muscles'])} 条肌肉",
            "files": {key: str(value) for key, value in files.items()},
            "result_urls": {key: f"/api/jobs/{job_id}/files/{key}" for key in files},
            "node_count": novice["node_count"], "muscle_count": len(payload["muscles"]),
            "aggregation": payload["aggregation"], "mode": "comparison",
            "display_name": f"专家对比 · {job_id[:8]}",
            "updated_at": (UPLOAD_ROOT / job_id).stat().st_mtime,
            "pipeline_label": f"{backend_label} · 混合模型",
            "hmr_backend": backend,
        }
        persistence = {key: value for key, value in completed.items() if key != "result_urls"}
        (UPLOAD_ROOT / job_id / "comparison_job.json").write_text(
            json.dumps(persistence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        update_job(job_id, **{key: value for key, value in completed.items() if key != "id"})
    except Exception as exc:
        traceback.print_exc()
        update_job(
            job_id, status="failed", stage="失败", progress=0,
            message=str(exc), error=str(exc), mode="comparison",
        )


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript", ".json": "application/json",
        ".mot": "text/plain", ".sto": "text/plain",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def send_json(self, value: dict, status: int = 200) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorize_request(self) -> bool:
        """Protect a remotely exposed deployment with one persistent token."""
        required = os.environ.get("OPENCAP_WEB_TOKEN", "")
        if not required:
            return True
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        supplied = query.get("token", [""])[0]
        if supplied and secrets.compare_digest(supplied, required):
            remaining = [(key, value) for key, values in query.items() if key != "token" for value in values]
            location = parsed.path + (("?" + urlencode(remaining)) if remaining else "")
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header(
                "Set-Cookie",
                f"opencap_access={required}; Path=/; HttpOnly; SameSite=Strict",
            )
            self.send_header("Location", location or "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False
        authorization = self.headers.get("Authorization", "")
        if authorization.startswith("Bearer ") and secrets.compare_digest(
            authorization.removeprefix("Bearer "), required
        ):
            return True
        cookie = SimpleCookie(self.headers.get("Cookie", ""))
        cookie_token = cookie.get("opencap_access")
        if cookie_token and secrets.compare_digest(cookie_token.value, required):
            return True
        self.send_json({"error": "需要有效的 OPENCAP_WEB_TOKEN"}, HTTPStatus.UNAUTHORIZED)
        return False

    def do_GET(self) -> None:
        if not self.authorize_request():
            return
        path = urlparse(self.path).path
        if path == "/api/jobs":
            self.send_json({"jobs": list_existing_jobs()})
            return
        match = re.fullmatch(r"/api/jobs/([a-f0-9]+)/files/([a-z_]+)", path)
        if match:
            job_id, kind = match.groups()
            job = get_or_recover_job(job_id)
            file_name = job.get("files", {}).get(kind) if job else None
            if not file_name:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            file_path = Path(file_name)
            if not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            content_type = self.guess_type(str(file_path))
            safe_name = re.sub(r'[^A-Za-z0-9._-]+', "_", file_path.name).strip("._")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(file_path.stat().st_size))
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{safe_name or "opencap-result"}"',
            )
            self.end_headers()
            with file_path.open("rb") as stream:
                shutil.copyfileobj(stream, self.wfile)
            return
        match = re.fullmatch(r"/api/jobs/([a-f0-9]+)", path)
        if match:
            job = get_or_recover_job(match.group(1))
            payload = public_job(job) if job else None
            if payload is None:
                self.send_json({"error": "任务不存在"}, HTTPStatus.NOT_FOUND)
            else:
                self.send_json(payload)
            return
        if path == "/api/health":
            self.send_json({"ok": True, "backends": list(HMR_BACKEND_LABELS)})
            return
        super().do_GET()

    def do_POST(self) -> None:
        if not self.authorize_request():
            return
        request_path = urlparse(self.path).path
        regenerate_match = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/regenerate", request_path)
        if regenerate_match:
            job_id = regenerate_match.group(1)
            job = get_or_recover_job(job_id)
            if job is None:
                self.send_json({"error": "任务不存在"}, HTTPStatus.NOT_FOUND)
                return
            if job.get("status") in {"queued", "running"}:
                self.send_json({"error": "任务正在处理中"}, HTTPStatus.CONFLICT)
                return
            update_job(
                job_id, status="queued", stage="等待重新生成", progress=2,
                message="已保留视频、SMPL 和 TRC，等待合成模型重新计算",
                error=None,
            )
            EXECUTOR.submit(regenerate_existing_job, job_id)
            self.send_json(public_job(get_or_recover_job(job_id)), HTTPStatus.ACCEPTED)
            return
        if request_path not in {"/api/jobs", "/api/comparisons"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                raise ValueError("上传内容为空或超过 2 GB")
            if "multipart/form-data" not in self.headers.get("Content-Type", ""):
                raise ValueError("请求必须使用 multipart/form-data")
            form = parse_multipart_form(self.headers, self.rfile, length)
            activity = form.getfirst("activity", "squats")
            if activity not in {"squats", "sit_to_stand"}:
                raise ValueError("当前肌肉动力学仅支持深蹲和坐站场景")
            hmr_backend = normalize_hmr_backend(form.getfirst("hmrBackend", "gvhmr"))
            backend_label = hmr_backend_label(hmr_backend)
            job_id = uuid.uuid4().hex
            job_dir = UPLOAD_ROOT / job_id
            job_dir.mkdir(parents=True, exist_ok=False)
            (job_dir / "hmr_backend.txt").write_text(hmr_backend + "\n", encoding="utf-8")

            def prepare_input(role: str, upload_key: str, prefix: str = "") -> dict:
                upload = form[upload_key] if upload_key in form else None
                if upload is None or not getattr(upload, "filename", ""):
                    raise ValueError(f"请选择{role}视频")
                height = float(form.getfirst(f"{prefix}Height" if prefix else "height", "0"))
                mass = float(form.getfirst(f"{prefix}Mass" if prefix else "mass", "0"))
                sex = form.getfirst(f"{prefix}Sex" if prefix else "sex", "male")
                device = form.getfirst(f"{prefix}Device" if prefix else "device", "iPhone12Pro")
                if not 1.0 <= height <= 2.5 or not 20 <= mass <= 300:
                    raise ValueError(f"{role}的身高或体重不在合理范围")
                if sex not in {"male", "female", "neutral"}:
                    raise ValueError(f"{role}的性别选项无效")
                safe_name = safe_video_name(upload.filename)
                video = job_dir / (f"{prefix.lower()}_{safe_name}" if prefix else safe_name)
                with video.open("wb") as stream:
                    shutil.copyfileobj(upload.file, stream)
                metadata = job_dir / (f"{prefix.lower()}_metadata.yaml" if prefix else "metadata.yaml")
                write_metadata(metadata, height=height, mass=mass, sex=sex, device=device)
                calib = job_dir / (f"{prefix.lower()}_calib.txt" if prefix else "calib.txt")
                calib.write_text("# Backend calibration placeholder; WHAM resolves camera intrinsics from metadata\n", encoding="utf-8")
                return {
                    "video": video, "metadata": metadata, "calib": calib,
                    "intrinsics": "", "activity": activity,
                    "mass": mass, "height": height,
                    "hmr_backend": hmr_backend,
                    "rgb_muscle_root": form.getfirst("rgbMuscleRoot", ""),
                    "opensim_python": form.getfirst("opensimPython", ""),
                }

            if request_path == "/api/comparisons":
                inputs = {
                    "expert": prepare_input("专家", "expertVideo", "expert"),
                    "novice": prepare_input("初学者", "noviceVideo", "novice"),
                }
                job = {
                    "id": job_id, "status": "queued", "stage": "排队",
                    "progress": 2, "message": "两个视频已上传，等待依次分析",
                    "mode": "comparison",
                    "hmr_backend": hmr_backend,
                    "display_name": f"专家对比 · {job_id[:8]}",
                    "updated_at": job_dir.stat().st_mtime,
                    "pipeline_label": f"{backend_label} · 混合模型",
                }
                worker = run_comparison_job
            else:
                inputs = prepare_input("", "video")
                job = {
                    "id": job_id, "status": "queued", "stage": "排队",
                    "progress": 2, "message": f"视频已上传，等待 {backend_label} 处理",
                    "mode": "single",
                    "hmr_backend": hmr_backend,
                    "display_name": Path(inputs["video"]).stem,
                    "updated_at": job_dir.stat().st_mtime,
                    "pipeline_label": f"{backend_label} · 混合模型",
                }
                worker = run_job
            with JOBS_LOCK:
                JOBS[job_id] = job
            EXECUTOR.submit(worker, job_id, inputs)
            self.send_json(public_job(job), HTTPStatus.ACCEPTED)
        except (ValueError, OSError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"OpenCap Muscle Web: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
