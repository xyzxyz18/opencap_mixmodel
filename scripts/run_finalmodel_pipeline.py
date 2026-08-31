#!/usr/bin/env python3
"""Run marker IK and Static Optimization with the merged 118-muscle model."""
from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "utils" / "opensim" / "Model" / "finalmodel" / "Gait2354_MoBL_ARMS_FullBody.osim"
MARKERS = ROOT / "utils" / "opensim" / "Model" / "Gait2354_MoBL_ARMS_FullBody_markers_SMPL.xml"
IK_SETUP = ROOT / "utils" / "opensim" / "IK" / "Setup_IK_Gait2354_MoBL_ARMS_FullBody_SMPL.xml"
REFERENCE_HEIGHT = 1.75


def convert_activations(source: Path, target: Path, muscle_names: set[str]) -> int:
    lines = source.read_text(encoding="utf-8").splitlines()
    end_header = next(i for i, line in enumerate(lines) if line.strip().lower() == "endheader")
    labels_index = next(i for i in range(end_header + 1, len(lines)) if lines[i].strip())
    labels = lines[labels_index].split()
    selected = [0] + [i for i, label in enumerate(labels[1:], 1) if label in muscle_names]
    if len(selected) == 1:
        raise RuntimeError("Static Optimization output contains no model muscle columns")
    rows = []
    for line in lines[labels_index + 1:]:
        values = line.split()
        if len(values) >= len(labels):
            rows.append("\t".join(values[i] for i in selected))
    output_labels = ["time"] + [f"{labels[i]}/activation" for i in selected[1:]]
    target.write_text("\n".join([
        "finalmodel muscle activations",
        f"nRows={len(rows)}",
        f"nColumns={len(output_labels)}",
        "inDegrees=no",
        "endheader",
        "\t".join(output_labels),
        *rows,
    ]) + "\n", encoding="utf-8")
    return len(output_labels) - 1


def write_squat_ground_reaction_forces(osim, model_path: Path, ik_path: Path,
                                        output_dir: Path, mass: float) -> Path:
    """Estimate bilateral squat GRFs from model COM acceleration.

    This is an explicit model estimate for videos without force plates, not a
    measurement. A symmetric squat assumption assigns half of the net force to
    each foot at a model-derived heel/mid-foot application point.
    """
    import numpy as np
    from scipy.signal import savgol_filter

    table = osim.TimeSeriesTable(str(ik_path))
    labels = list(table.getColumnLabels())
    times = np.asarray(table.getIndependentColumn(), dtype=float)
    if len(times) < 3 or np.any(np.diff(times) <= 0):
        raise ValueError("IK motion needs at least 3 strictly increasing time samples for GRF estimation")
    values = np.asarray([
        table.getRowAtIndex(i).to_numpy() for i in range(table.getNumRows())
    ], dtype=float)
    model = osim.Model(str(model_path))
    state = model.initSystem()
    coordinates = model.updCoordinateSet()
    com = np.zeros((len(times), 3))
    foot_points = {side: np.zeros((len(times), 3)) for side in ("r", "l")}
    rotational = {
        coordinates.get(i).getName(): coordinates.get(i).getMotionType()
        == osim.Coordinate.Rotational
        for i in range(coordinates.getSize())
    }
    for row_index, time in enumerate(times):
        state.setTime(float(time))
        for column_index, name in enumerate(labels):
            if coordinates.contains(name):
                value = values[row_index, column_index]
                if rotational.get(name):
                    value = math.radians(value)
                coordinates.get(name).setValue(state, float(value), False)
        model.realizePosition(state)
        com[row_index] = model.calcMassCenterPosition(state).to_numpy()
        for side in ("r", "l"):
            calcn = model.getBodySet().get(f"calcn_{side}")
            point = calcn.findStationLocationInGround(state, osim.Vec3(0.10, 0, 0))
            foot_points[side][row_index] = point.to_numpy()

    dt = float(np.median(np.diff(times)))
    if len(times) < 5:
        velocity = np.gradient(com, times, axis=0, edge_order=1)
        acceleration = np.gradient(velocity, times, axis=0, edge_order=1)
    else:
        window = min(11, len(times) if len(times) % 2 else len(times) - 1)
        polyorder = min(3, window - 2)
        acceleration = savgol_filter(
            com, window_length=window, polyorder=polyorder,
            deriv=2, delta=dt, axis=0, mode="interp",
        )
    gravity = model.getGravity().to_numpy()
    net_grf = mass * (acceleration - gravity)
    body_weight = mass * abs(gravity[1])
    net_grf[:, 0] = np.clip(net_grf[:, 0], -.5 * body_weight, .5 * body_weight)
    net_grf[:, 1] = np.clip(net_grf[:, 1], .25 * body_weight, 2.5 * body_weight)
    net_grf[:, 2] = np.clip(net_grf[:, 2], -.5 * body_weight, .5 * body_weight)

    grf_path = output_dir / "estimated_squat_grf.mot"
    columns = ["time"]
    for side in ("r", "l"):
        columns.extend([f"ground_force_{side}_v{axis}" for axis in "xyz"])
        columns.extend([f"ground_force_{side}_p{axis}" for axis in "xyz"])
    rows = []
    for index, time in enumerate(times):
        row = [time]
        for side in ("r", "l"):
            force = net_grf[index] * .5
            point = foot_points[side][index].copy()
            point[1] = 0.0
            row.extend(force)
            row.extend(point)
        rows.append(row)
    grf_path.write_text("\n".join([
        "estimated symmetric squat ground reaction forces",
        "version=1",
        f"nRows={len(rows)}",
        f"nColumns={len(columns)}",
        "inDegrees=no",
        "endheader",
        "\t".join(columns),
        *("\t".join(f"{float(value):.8f}" for value in row) for row in rows),
    ]) + "\n", encoding="utf-8")

    external_loads = osim.ExternalLoads()
    external_loads.setName("estimated_squat_ground_reaction_forces")
    for side, label in (("r", "Right"), ("l", "Left")):
        force = osim.ExternalForce()
        force.setName(label)
        force.setAppliedToBodyName(f"calcn_{side}")
        force.setForceExpressedInBodyName("ground")
        force.setPointExpressedInBodyName("ground")
        force.set_force_identifier(f"ground_force_{side}_v")
        force.set_point_identifier(f"ground_force_{side}_p")
        external_loads.cloneAndAppend(force)
    external_loads.setDataFileName(str(grf_path))
    loads_path = output_dir / "estimated_squat_external_loads.xml"
    external_loads.printToXML(str(loads_path))
    return loads_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trc", type=Path, nargs="?", help="TRC input; omit when --ik-input is used")
    parser.add_argument("--mass", type=float, required=True)
    parser.add_argument("--height", type=float, default=REFERENCE_HEIGHT)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--motion-type", default="squats")
    parser.add_argument("--stop-after", choices=("ik", "activations"), default="activations")
    parser.add_argument("--ik-input", type=Path, help="Skip TRC->IK and use a compatible OpenSim coordinate MOT")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--model-is-scaled", action="store_true")
    parser.add_argument("--markers", type=Path, default=MARKERS)
    parser.add_argument("--ik-setup", type=Path, default=IK_SETUP)
    args = parser.parse_args()
    model_path=args.model.resolve();markers_path=args.markers.resolve();ik_setup_path=args.ik_setup.resolve()
    if not model_path.is_file() or not markers_path.is_file():
        parser.error("finalmodel or marker set is missing")
    if args.ik_input is None and (args.trc is None or not args.trc.is_file()):
        parser.error("provide a TRC input or --ik-input")
    if args.ik_input is not None and not args.ik_input.is_file():
        parser.error("--ik-input does not exist")
    if args.mass <= 0 or not 1.0 <= args.height <= 2.5 or args.end <= args.start:
        parser.error("mass/time range must be positive and height must be 1.0–2.5 m")

    import opensim as osim

    output = args.output.resolve()
    model_dir = output / "Model"
    ik_dir = output / "Kinematics"
    results_dir = output / "Dynamics" / "demo"
    for directory in (model_dir, ik_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)
    geometry_dir = model_dir / "Geometry"
    if not geometry_dir.exists():
        shutil.copytree(model_path.parent / "Geometry", geometry_dir)

    # The merged model deliberately ships without experimental markers. Attach
    # the same 18 virtual landmarks exported by this demo. Body names match the
    # Gait2354 lower body and the bilateral MoBL arm chain.
    model = osim.Model(str(model_path))
    model.setName("Gait2354_MoBL_ARMS_FullBody")
    if not args.model_is_scaled:
        model.set_MarkerSet(osim.MarkerSet(str(markers_path)))
    bodies = model.updBodySet()
    scale_ratio = args.height / REFERENCE_HEIGHT
    if not args.model_is_scaled:
        scale_set = osim.ScaleSet()
        for index in range(bodies.getSize()):
            body_scale = osim.Scale()
            body_scale.setSegmentName(bodies.get(index).getName())
            body_scale.setScaleFactors(osim.Vec3(scale_ratio))
            scale_set.cloneAndAppend(body_scale)
        if not model.scale(model.initSystem(), scale_set, False):
            raise RuntimeError("uniform height scaling failed")
    bodies = model.updBodySet()
    generic_mass = sum(bodies.get(i).getMass() for i in range(bodies.getSize()))
    mass_ratio = args.mass / generic_mass
    for index in range(bodies.getSize()):
        body = bodies.get(index)
        body.setMass(body.getMass() * mass_ratio)
        inertia = body.getInertia()
        moments = inertia.getMoments()
        products = inertia.getProducts()
        body.setInertia(osim.Inertia(
            moments.get(0) * mass_ratio,
            moments.get(1) * mass_ratio,
            moments.get(2) * mass_ratio,
            products.get(0) * mass_ratio,
            products.get(1) * mass_ratio,
            products.get(2) * mass_ratio,
        ))
    model.finalizeConnections()
    model.initSystem()
    muscle_names = {
        model.getMuscles().get(i).getName()
        for i in range(model.getMuscles().getSize())
    }
    if len(muscle_names) != 118:
        raise RuntimeError(f"Expected 118 muscles in merged model, found {len(muscle_names)}")
    marked_model = model_dir / "Gait2354_MoBL_ARMS_FullBody_marked.osim"
    model.printToXML(str(marked_model))

    ik_path = ik_dir / "demo.mot"
    if args.ik_input is not None:
        if args.ik_input.resolve() != ik_path.resolve():
            shutil.copy2(args.ik_input.resolve(), ik_path)
    else:
        ik = osim.InverseKinematicsTool(str(ik_setup_path))
        ik.setName("finalmodel_ik")
        ik.set_model_file(str(marked_model))
        ik.set_marker_file(str(args.trc.resolve()))
        ik.set_output_motion_file(str(ik_path))
        ik.setStartTime(args.start)
        ik.setEndTime(args.end)
        # MoBL's scapulothoracic rhythm creates a tightly constrained closed chain.
        # Millimetre-level tolerance is appropriate for noisy monocular landmarks.
        ik.set_accuracy(2e-3)
        if not ik.run() or not ik_path.is_file():
            raise RuntimeError("finalmodel inverse kinematics did not produce demo.mot")
    if args.stop_after == "ik":
        print(f"model={marked_model}")
        print(f"height_scale={scale_ratio:.6f}")
        print(f"kinematics={ik_path}")
        return

    external_loads_path = None
    if args.motion_type in {"squats", "sit_to_stand"}:
        external_loads_path = write_squat_ground_reaction_forces(
            osim, marked_model, ik_path, results_dir, args.mass,
        )

    # Static Optimization needs a way to balance degrees of freedom that lack
    # muscle actuation (including the six free-pelvis coordinates). Small-
    # optimal-force reserves keep muscles preferable while avoiding an
    # artificial claim that monocular RGB supplied measured external forces.
    actuated_model = osim.Model(str(marked_model))
    coordinates = actuated_model.updCoordinateSet()
    state = actuated_model.initSystem()
    reserve_coordinates = [
        coordinates.get(index).getName()
        for index in range(coordinates.getSize())
        if not coordinates.get(index).getDefaultLocked()
        and not coordinates.get(index).isConstrained(state)
    ]
    for coordinate_name in reserve_coordinates:
        coordinate = coordinates.get(coordinate_name)
        if coordinate.getDefaultLocked():
            continue
        reserve = osim.CoordinateActuator()
        reserve.setName(f"reserve_{coordinate.getName()}")
        reserve.setCoordinate(coordinate)
        reserve.setOptimalForce(1000.0 if coordinate_name in {
            "pelvis_tx", "pelvis_ty", "pelvis_tz"
        } else 100.0)
        reserve.setMinControl(-25.0)
        reserve.setMaxControl(25.0)
        actuated_model.addForce(reserve)
    actuated_model.finalizeConnections()
    actuated_model.initSystem()
    analysis_model = model_dir / "Gait2354_MoBL_ARMS_FullBody_SO.osim"
    actuated_model.printToXML(str(analysis_model))

    static_optimization = osim.StaticOptimization()
    static_optimization.setName("StaticOptimization")
    static_optimization.setStartTime(args.start)
    static_optimization.setEndTime(args.end)
    static_optimization.setUseModelForceSet(True)
    static_optimization.setUseMusclePhysiology(True)

    tool = osim.AnalyzeTool()
    tool.setName("finalmodel")
    tool.setModelFilename(str(analysis_model))
    tool.setModel(actuated_model)
    tool.setCoordinatesFileName(str(ik_path))
    if external_loads_path is not None:
        tool.setExternalLoadsFileName(str(external_loads_path))
    tool.setLowpassCutoffFrequency(6.0)
    tool.setInitialTime(args.start)
    tool.setFinalTime(args.end)
    tool.setResultsDir(str(results_dir))
    tool.updAnalysisSet().cloneAndAppend(static_optimization)
    setup_path = results_dir / "Setup_StaticOptimization.xml"
    tool.printToXML(str(setup_path))
    # Reload from XML so AnalyzeTool follows its normal model-and-coordinate
    # initialization path (the in-memory overload expects a states storage).
    optimization_log = results_dir / "StaticOptimization.log"
    osim.Logger.addFileSink(str(optimization_log))
    try:
        osim.AnalyzeTool(str(setup_path)).run()
    finally:
        osim.Logger.removeFileSink()
    if "OPTIMIZATION FAILED" in optimization_log.read_text(encoding="utf-8", errors="replace"):
        raise RuntimeError(
            "OpenSim Static Optimization failed for one or more frames; "
            "estimated GRF/reserve settings are not dynamically consistent"
        )

    activation_sto = results_dir / "finalmodel_StaticOptimization_activation.sto"
    if not activation_sto.is_file():
        raise RuntimeError("Static Optimization did not create an activation file")
    activation_mot = results_dir / "finalmodel_activations.mot"
    count = convert_activations(activation_sto, activation_mot, muscle_names)
    print(f"model={analysis_model}")
    print(f"height_scale={scale_ratio:.6f}")
    print(f"kinematics={ik_path}")
    print(f"activations={activation_mot}")
    print(f"muscles={count}")


if __name__ == "__main__":
    main()
