#!/usr/bin/env python3
"""Scale the merged full-body model and solve its SMPL joint-centre IK.

This is intentionally a single-model path.  It does not create a Lai model,
remove patellae from one, or retarget Lai coordinates into the merged model.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


LOWER_LIMB_COORDINATES = tuple(
    f"{name}_{side}"
    for side in ("r", "l")
    for name in (
        "hip_flexion", "hip_adduction", "hip_rotation", "knee_angle",
        "ankle_angle", "subtalar_angle", "mtp_angle",
    )
)
TRUNK_UPPER_LIMB_COORDINATES = (
    "lumbar_extension", "lumbar_bending", "lumbar_rotation",
) + tuple(
    f"{name}_{side}"
    for side in ("r", "l")
    for name in (
        "elv_angle", "shoulder_elv", "shoulder1_r2", "shoulder_rot",
        "elbow_flexion", "pro_sup", "deviation", "flexion",
    )
)
QUALITY_COORDINATES = LOWER_LIMB_COORDINATES + TRUNK_UPPER_LIMB_COORDINATES
# This is only the canonical boundary of a signed joint angle. It is not an
# anatomical maximum-flexion threshold: ordinary flexion remains unrestricted
# throughout the physically distinct -180..10 degree domain.
KNEE_ANGLE_WRAP_MIN_DEG = -180.0


def trc_times(path: Path) -> list[float]:
    rows = [
        line.split("\t")
        for line in path.read_text(encoding="utf-8-sig").splitlines()[5:]
        if line.strip()
    ]
    return [float(row[1]) for row in rows]


def marker_error_summary(
    path: Path, mean_threshold_m: float = 0.05, peak_threshold_m: float = 0.10
) -> dict[str, float | int | bool]:
    """Read OpenSim's marker-error STO without requiring NumPy."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    end_header = next(i for i, line in enumerate(lines) if line.strip() == "endheader")
    rows = []
    for line in lines[end_header + 2:]:
        values = line.split()
        if len(values) >= 4:
            rows.append(tuple(float(value) for value in values[:4]))
    if not rows:
        raise RuntimeError(f"OpenSim wrote no marker errors: {path}")
    rms = [row[2] for row in rows]
    maximum = [row[3] for row in rows]
    mean_rms = sum(rms) / len(rms)
    peak_error = max(maximum)
    return {
        "frames": len(rows),
        "mean_rms_m": mean_rms,
        "peak_rms_m": max(rms),
        "mean_max_marker_error_m": sum(maximum) / len(maximum),
        "peak_marker_error_m": peak_error,
        "rms_acceptance_threshold_m": mean_threshold_m,
        "peak_acceptance_threshold_m": peak_threshold_m,
        "passed": mean_rms <= mean_threshold_m and peak_error <= peak_threshold_m,
    }


def trc_marker_names(path: Path) -> list[str]:
    """Read and validate a metre-valued TRC marker contract."""
    lines = path.read_text(encoding="utf-8-sig", errors="strict").splitlines()
    if len(lines) < 6 or "Units" not in lines[1]:
        raise ValueError(f"Invalid TRC header: {path}")
    metadata = lines[2].split()
    if len(metadata) < 5 or metadata[4].lower() != "m":
        raise ValueError(f"TRC must use metres: {path}")
    header = lines[3].split("\t")
    names = [value for value in header[2:] if value]
    if not names or len(names) != len(set(names)):
        raise ValueError(f"TRC marker names must be non-empty and unique: {path}")
    for line in lines[5:]:
        if not line.strip():
            continue
        values = [float(value) for value in line.split()[2:]]
        if len(values) != len(names) * 3 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"TRC contains malformed or non-finite marker data: {path}")
    return names


def trc_marker_samples(path: Path) -> dict[str, list[tuple[float, float, float]]]:
    """Return finite marker samples from a validated metre-valued TRC."""
    names = trc_marker_names(path)
    samples = {name: [] for name in names}
    for line in path.read_text(encoding="utf-8-sig").splitlines()[5:]:
        if not line.strip():
            continue
        values = [float(value) for value in line.split()[2:]]
        for index, name in enumerate(names):
            start = index * 3
            samples[name].append(tuple(values[start:start + 3]))
    return samples


def _distance(a, b) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(a, b)))


def measurement_scale_ratios(model, scale_trc: Path, rules: dict) -> tuple[dict, dict]:
    """Calculate symmetric segment ratios from configured experimental pairs."""
    samples = trc_marker_samples(scale_trc)
    state = model.initSystem()
    marker_set = model.getMarkerSet()
    model_points = {
        name: tuple(marker_set.get(name).getLocationInGround(state).get(index) for index in range(3))
        for name in samples
        if marker_set.contains(name)
    }
    body_ratios: dict[str, float] = {}
    summaries = {}
    for measurement in rules["measurements"]:
        side_ratios = {}
        for side in ("right", "left"):
            first, second = measurement[side]
            observed = [
                _distance(a, b) for a, b in zip(samples[first], samples[second])
            ]
            experimental_m = statistics.median(observed)
            generic_m = _distance(model_points[first], model_points[second])
            if generic_m <= 1e-8 or experimental_m <= 1e-8:
                raise ValueError(f"Degenerate scale measurement {measurement['name']} {side}")
            side_ratios[side] = experimental_m / generic_m
        side_difference = abs(side_ratios["right"] - side_ratios["left"])
        if side_difference > rules["maximum_side_difference"]:
            raise ValueError(
                f"Rejected asymmetric {measurement['name']} scale ratios: {side_ratios}"
            )
        ratio = statistics.mean(side_ratios.values())
        if not rules["minimum_ratio"] <= ratio <= rules["maximum_ratio"]:
            raise ValueError(
                f"Rejected implausible {measurement['name']} scale ratio: {ratio:.4f}"
            )
        for body in measurement["bodies"]:
            body_ratios[body] = ratio
        summaries[measurement["name"]] = {
            "right_ratio": side_ratios["right"],
            "left_ratio": side_ratios["left"],
            "symmetric_ratio": ratio,
            "side_difference": side_difference,
            "bodies": measurement["bodies"],
        }
    return body_ratios, summaries


def find_ik_report(directory: Path, trial: str, report: str) -> Path:
    """Handle OpenSim dropping `.sto` when a tool name itself contains dots."""
    preferred = directory / f"{trial}_{report}.sto"
    if preferred.is_file():
        return preferred
    candidates = [path for path in directory.glob(f"*_{report}*") if path.is_file()]
    if not candidates:
        raise RuntimeError(f"Full-body IK completed without a {report} report")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def motion_coordinate_ranges(path: Path, names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """Return finite min/max values for selected coordinate columns in a MOT."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    end_header = next(
        i for i, line in enumerate(lines) if line.strip().lower() == "endheader"
    )
    labels = lines[end_header + 1].split()
    indices = {name: labels.index(name) for name in names if name in labels}
    values = {name: [] for name in indices}
    for line in lines[end_header + 2:]:
        columns = line.split()
        for name, index in indices.items():
            if index < len(columns):
                value = float(columns[index])
                if math.isfinite(value):
                    values[name].append(value)
    missing = [name for name in names if name not in indices or not values.get(name)]
    if missing:
        raise RuntimeError(
            "Full-body IK motion is missing lower-limb coordinates: "
            + ", ".join(missing)
        )
    return {
        name: {"minimum_deg": min(samples), "maximum_deg": max(samples)}
        for name, samples in values.items()
    }


def coordinate_quality(path: Path, model, names: tuple[str, ...]) -> dict:
    """Reject periodic IK branches that fall outside the model's joint limits."""
    ranges = motion_coordinate_ranges(path, names)
    limits = {}
    violations = []
    coordinates = model.getCoordinateSet()
    tolerance_deg = 0.5
    for name in names:
        coordinate = coordinates.get(name)
        minimum = math.degrees(coordinate.getRangeMin())
        maximum = math.degrees(coordinate.getRangeMax())
        limits[name] = {"minimum_deg": minimum, "maximum_deg": maximum}
        observed = ranges[name]
        if (
            observed["minimum_deg"] < minimum - tolerance_deg
            or observed["maximum_deg"] > maximum + tolerance_deg
        ):
            violations.append(name)
    return {
        "passed": not violations,
        "tolerance_deg": tolerance_deg,
        "observed_ranges_deg": ranges,
        "model_limits_deg": limits,
        "violations": violations,
    }


def run_ik_tool(opensim, setup: Path, model: Path, trc: Path, output: Path,
                trial: str, time_range: list[float]) -> Path:
    """Run IK without importing the WHAM/torch-dependent OpenSim utilities."""
    output.mkdir(parents=True, exist_ok=True)
    motion = output / f"{trial}.mot"
    generated_setup = output / f"Setup_IK_{trial}.xml"
    tool = opensim.InverseKinematicsTool(str(setup))
    tool.setName(trial)
    tool.set_model_file(str(model))
    tool.set_marker_file(str(trc))
    tool.set_time_range(0, float(time_range[0]))
    tool.set_time_range(1, float(time_range[-1]))
    tool.setResultsDir(str(output))
    tool.set_report_errors(True)
    tool.set_report_marker_locations(True)
    tool.set_output_motion_file(str(motion))
    tool.printToXML(str(generated_setup))
    if not tool.run() or not motion.is_file():
        raise RuntimeError(f"OpenSim IK failed: {generated_setup}")
    return motion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trc", type=Path, required=True)
    parser.add_argument("--scale-trc", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--mass", type=float, default=75.0)
    parser.add_argument("--height", type=float, default=1.75)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mean-rms-threshold-m", type=float, default=0.05)
    parser.add_argument("--peak-marker-threshold-m", type=float, default=0.10)
    parser.add_argument("--hmr-backend", choices=("wham", "gvhmr", "synthetic"), default="synthetic")
    parser.add_argument("--pose-source", default="explicit TRC")
    args = parser.parse_args()
    if args.mass <= 0 or not 1.0 <= args.height <= 2.5:
        parser.error("mass must be positive and height must be 1.0-2.5 m")

    import opensim

    from utils.opensim.defaults import defaults

    times = trc_times(args.trc)
    if len(times) < 2:
        raise ValueError("Virtual-marker TRC needs at least two frames")
    config = defaults()
    generic_model = Path(config["OPENSIM_MODEL_PATH"]).resolve()
    marker_set = Path(config["OPENSIM_MARKER_SET_PATH"]).resolve()
    ik_setup = Path(config["OPENSIM_IK_SETUP_PATH"]).resolve()
    scale_config = Path(config["OPENSIM_SCALE_CONFIG_PATH"]).resolve()
    mapping_path = Path(config["OPENSIM_MARKER_MAPPING_PATH"]).resolve()
    scale_trc = (args.scale_trc or args.trc).resolve()
    for required in (generic_model, marker_set, ik_setup, scale_config, mapping_path, scale_trc):
        if not required.is_file():
            raise FileNotFoundError(required)
    required_markers = [
        item["name"]
        for item in json.loads(mapping_path.read_text(encoding="utf-8"))["markers"]
    ]
    for candidate in (args.trc.resolve(), scale_trc):
        actual = trc_marker_names(candidate)
        missing = [name for name in required_markers if name not in actual]
        if missing:
            raise ValueError(f"{candidate} is missing mapped markers: {', '.join(missing)}")

    model_dir = args.output.resolve() / "OpenSim" / "Model" / args.trial
    ik_dir = args.output.resolve() / "OpenSim" / "IK" / args.trial
    model_dir.mkdir(parents=True, exist_ok=True)
    ik_dir.mkdir(parents=True, exist_ok=True)
    geometry_source = generic_model.parent / "Geometry"
    geometry_target = model_dir / "Geometry"
    if geometry_source.is_dir() and not geometry_target.exists():
        shutil.copytree(geometry_source, geometry_target)

    # The merged model owns the full solve.  The marker set uses SMPL joint
    # centres on the corresponding child-body origins, so no Lai marker offsets
    # or Lai coordinate motion are introduced.
    opensim.Logger.setLevelString("error")
    model = opensim.Model(str(generic_model))
    model.setName("Gait2354_MoBL_ARMS_FullBody")
    model.set_MarkerSet(opensim.MarkerSet(str(marker_set)))
    model.finalizeConnections()
    coordinates = model.updCoordinateSet()
    for side in ("r", "l"):
        coordinates.get(f"knee_angle_{side}").setRangeMin(
            math.radians(KNEE_ANGLE_WRAP_MIN_DEG)
        )
    for name in QUALITY_COORDINATES:
        # Joint-centre markers alone do not fully observe rotation about a
        # segment's long axis.  Enforcing the model ranges prevents IK from
        # selecting equivalent +/-180 or +/-360 degree branches.
        coordinates.get(name).set_clamped(True)
    bodies = model.updBodySet()
    scale_ratio = args.height / float(config["OPENSIM_REFERENCE_HEIGHT_M"])
    scale_rules = json.loads(scale_config.read_text(encoding="utf-8"))
    if not scale_rules["minimum_ratio"] <= scale_ratio <= scale_rules["maximum_ratio"]:
        raise ValueError(f"Rejected anthropometrically implausible scale ratio: {scale_ratio:.4f}")
    scales = opensim.ScaleSet()
    measured_ratios, measurement_summary = measurement_scale_ratios(
        model, scale_trc, scale_rules
    )
    for index in range(bodies.getSize()):
        scale = opensim.Scale()
        body_name = bodies.get(index).getName()
        scale.setSegmentName(body_name)
        scale.setScaleFactors(opensim.Vec3(measured_ratios.get(body_name, scale_ratio)))
        scales.cloneAndAppend(scale)
    if not model.scale(model.initSystem(), scales, False):
        raise RuntimeError("Full-body model height scaling failed")

    bodies = model.updBodySet()
    generic_mass = sum(bodies.get(i).getMass() for i in range(bodies.getSize()))
    mass_ratio = args.mass / generic_mass
    for index in range(bodies.getSize()):
        body = bodies.get(index)
        body.setMass(body.getMass() * mass_ratio)
        inertia = body.getInertia()
        moments, products = inertia.getMoments(), inertia.getProducts()
        body.setInertia(opensim.Inertia(
            moments.get(0) * mass_ratio,
            moments.get(1) * mass_ratio,
            moments.get(2) * mass_ratio,
            products.get(0) * mass_ratio,
            products.get(1) * mass_ratio,
            products.get(2) * mass_ratio,
        ))
    model.finalizeConnections()
    model.initSystem()
    scaled_mass = sum(
        model.getBodySet().get(i).getMass() for i in range(model.getBodySet().getSize())
    )
    if abs(scaled_mass - args.mass) > max(1e-6, args.mass * 1e-8):
        raise RuntimeError(f"Scaled model mass {scaled_mass:.9f} does not match {args.mass:.9f} kg")
    scaled_model = model_dir / "Gait2354_MoBL_ARMS_FullBody_scaled.osim"
    model.printToXML(str(scaled_model))
    scale_set = model_dir / "FullBody_ScaleSet.xml"
    scales.printToXML(str(scale_set))
    scale_summary = model_dir / "Scale_summary.json"
    scale_summary.write_text(json.dumps({
        "strategy": scale_rules["strategy"],
        "static_trc": str(scale_trc),
        "height_m": args.height,
        "mass_kg": args.mass,
        "uniform_ratio": scale_ratio,
        "measurements": measurement_summary,
        "symmetric": True,
        "body_count": bodies.getSize(),
        "scaled_mass_kg": scaled_mass,
        "fallback": scale_rules["fallback"],
    }, indent=2) + "\n", encoding="utf-8")

    ik_path = run_ik_tool(
        opensim, ik_setup, scaled_model, args.trc.resolve(), ik_dir,
        args.trial, [times[0], times[-1]],
    ).resolve()
    error_path = find_ik_report(ik_dir, args.trial, "ik_marker_errors")
    quality = marker_error_summary(
        error_path, args.mean_rms_threshold_m, args.peak_marker_threshold_m
    )
    coordinate_checks = coordinate_quality(ik_path, model, QUALITY_COORDINATES)
    quality["marker_error_passed"] = quality["passed"]
    quality["coordinate_ranges"] = coordinate_checks
    quality["passed"] = quality["marker_error_passed"] and coordinate_checks["passed"]
    payload = {
        "schema": "opencap.opensim-artifacts.v1",
        "hmr_backend": args.hmr_backend,
        "pose_source": args.pose_source,
        "model": str(generic_model),
        "marker_set": str(marker_set),
        "scale_setup": str(scale_config),
        "scale_set": str(scale_set.resolve()),
        "scale_summary": str(scale_summary.resolve()),
        "ik_setup": str(ik_setup),
        "scaled_model": str(scaled_model.resolve()),
        "trc": str(args.trc.resolve()),
        "static_trc": str(scale_trc),
        "ik_motion": str(ik_path),
        "marker_error_file": str(error_path.resolve()),
        "scale": {"height_m": args.height, "uniform_ratio": scale_ratio},
        "ik_quality": quality,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not quality["passed"]:
        reasons = []
        if not quality["marker_error_passed"]:
            reasons.append(
                f"marker error thresholds exceeded (mean RMS "
                f"{quality['mean_rms_m'] * 100:.2f} cm, peak "
                f"{quality['peak_marker_error_m'] * 100:.2f} cm)"
            )
        if not coordinate_checks["passed"]:
            reasons.append(
                "coordinates outside anatomical model ranges: "
                + ", ".join(coordinate_checks["violations"])
            )
        raise RuntimeError(
            "Full-body IK rejected: " + "; ".join(reasons) + f"; inspect {ik_path}"
        )


if __name__ == "__main__":
    main()
