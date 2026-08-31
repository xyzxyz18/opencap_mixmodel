#!/usr/bin/env python3
"""Audit the merged OpenSim model, with optional OpenSim initSystem validation."""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "utils" / "opensim" / "Model" / "finalmodel" / "Gait2354_MoBL_ARMS_FullBody.osim"


def _objects(root: ET.Element, set_name: str) -> list[ET.Element]:
    node = next(root.iter(set_name), None)
    objects = node.find("objects") if node is not None else None
    return list(objects) if objects is not None else []


def audit_xml(model_path: Path) -> dict:
    model_path = model_path.resolve()
    root = ET.parse(model_path).getroot()
    bodies = _objects(root, "BodySet")
    joints = _objects(root, "JointSet")
    constraints = _objects(root, "ConstraintSet")
    forces = _objects(root, "ForceSet")
    coordinates = list(root.iter("Coordinate"))
    muscles = [node for node in forces if node.tag.endswith("Muscle")]
    mesh_files = sorted({
        text.strip() for text in (node.findtext("mesh_file") for node in root.iter("Mesh")) if text
    })
    missing_geometry = [
        name for name in mesh_files if not (model_path.parent / "Geometry" / name).is_file()
    ]
    body_rows = []
    for body in bodies:
        mass = float(body.findtext("mass", "0"))
        inertia = [float(value) for value in body.findtext("inertia", "0 0 0 0 0 0").split()]
        if not math.isfinite(mass) or not all(math.isfinite(value) for value in inertia):
            raise ValueError(f"Non-finite mass/inertia on body {body.attrib.get('name')}")
        body_rows.append({"name": body.attrib["name"], "mass_kg": mass, "inertia": inertia})
    coordinate_rows = []
    for node in coordinates:
        coordinate_rows.append({
            "name": node.attrib["name"],
            "range": [float(value) for value in node.findtext("range", "-inf inf").split()],
            "default_value": float(node.findtext("default_value", "0")),
            "locked": node.findtext("locked", "false").lower() == "true",
            "clamped": node.findtext("clamped", "false").lower() == "true",
        })
    names = {
        "bodies": [node.attrib["name"] for node in bodies],
        "joints": [node.attrib["name"] for node in joints],
        "coordinates": [node["name"] for node in coordinate_rows],
        "constraints": [node.attrib["name"] for node in constraints],
        "muscles": [node.attrib["name"] for node in muscles],
    }
    expected_regions = {
        region: [name for name in names["coordinates"] if token in name]
        for region, token in {
            "pelvis": "pelvis_", "lumbar": "lumbar_", "hip": "hip_",
            "knee": "knee_", "ankle": "ankle_", "shoulder": "shoulder_",
            "elbow": "elbow_", "wrist": "wrist_",
        }.items()
    }
    result = {
        "schema": "opencap.fullbody-model-audit.v1",
        "model": str(model_path),
        **names,
        "coordinate_details": coordinate_rows,
        "dofs_by_region": expected_regions,
        "body_properties": body_rows,
        "total_mass_kg": sum(row["mass_kg"] for row in body_rows),
        "muscle_count": len(muscles),
        "patella": {
            "bodies": [name for name in names["bodies"] if "patella" in name.lower()],
            "joints": [name for name in names["joints"] if "patell" in name.lower()],
            "constraints": [name for name in names["constraints"] if "patell" in name.lower()],
        },
        "geometry_files": mesh_files,
        "missing_geometry": missing_geometry,
        "opensim_init_system": None,
    }
    if len(muscles) != 118:
        raise ValueError(f"Expected 118 muscles, found {len(muscles)}")
    if missing_geometry:
        raise FileNotFoundError("Missing Geometry: " + ", ".join(missing_geometry))
    return result


def audit_model(model_path: Path, require_opensim: bool = False) -> dict:
    result = audit_xml(model_path)
    try:
        import opensim
    except ImportError:
        if require_opensim:
            raise RuntimeError("OpenSim Python is required for initSystem validation")
        result["opensim_init_system"] = {"passed": False, "skipped": "opensim unavailable"}
        return result
    model = opensim.Model(str(model_path.resolve()))
    model.initSystem()
    result["opensim_init_system"] = {"passed": True, "skipped": None}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-opensim", action="store_true")
    args = parser.parse_args()
    result = audit_model(args.model, args.require_opensim)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
