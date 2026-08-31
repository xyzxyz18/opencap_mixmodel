import json
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    os.environ.get("OPENCAP_RUN_OPENSIM_INTEGRATION") == "1",
    "set OPENCAP_RUN_OPENSIM_INTEGRATION=1 in an OpenSim environment",
)
class OpenSimIntegrationTests(unittest.TestCase):
    def test_scale_ik_and_118_muscle_static_optimization(self):
        import opensim

        generic = ROOT / "utils/opensim/Model/finalmodel/Gait2354_MoBL_ARMS_FullBody.osim"
        marker_xml = ROOT / "utils/opensim/Model/Gait2354_MoBL_ARMS_FullBody_markers_SMPL.xml"
        model = opensim.Model(str(generic))
        model.set_MarkerSet(opensim.MarkerSet(str(marker_xml)))
        model.finalizeConnections()
        state = model.initSystem()
        marker_set = model.getMarkerSet()
        names = [marker_set.get(index).getName() for index in range(marker_set.getSize())]
        points = []
        for name in names:
            value = marker_set.get(name).getLocationInGround(state)
            points.append([value.get(index) for index in range(3)])

        # Joint-centre markers are attached to the corresponding child-frame
        # origins; verify the XML offsets did not silently move them.
        marker_to_joint = {
            "RHip": "hip_r", "LHip": "hip_l", "RKnee": "knee_r",
            "LKnee": "knee_l", "RAnkle": "ankle_r", "LAnkle": "ankle_l",
            "RShoulder": "shoulder2_r", "LShoulder": "shoulder2_l",
            "RElbow": "elbow_r", "LElbow": "elbow_l",
            "RWrist": "radiocarpal_r", "LWrist": "radiocarpal_l",
        }
        for marker_name, joint_name in marker_to_joint.items():
            marker = marker_set.get(marker_name).getLocationInGround(state)
            origin = model.getJointSet().get(joint_name).getChildFrame().getPositionInGround(state)
            marker_xyz = np.array([marker.get(i) for i in range(3)])
            origin_xyz = np.array([origin.get(i) for i in range(3)])
            np.testing.assert_allclose(marker_xyz, origin_xyz, atol=1e-10)

        def write_trc(path: Path, frames: int) -> None:
            lines = [
                f"PathFileType\t4\t(X/Y/Z)\t{path.name}",
                "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
                f"30\t30\t{frames}\t{len(names)}\tm\t30\t1\t{frames}",
                "Frame#\tTime\t" + "\t\t\t".join(names),
                "\t\t" + "\t".join(
                    f"{axis}{index}" for index in range(1, len(names) + 1) for axis in "XYZ"
                ),
            ]
            flat = "\t".join(f"{value:.10f}" for point in points for value in point)
            lines.extend(f"{frame + 1}\t{frame / 30:.10f}\t{flat}" for frame in range(frames))
            path.write_text("\n".join(lines) + "\n")

        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            dynamic, static = work / "dynamic.trc", work / "static.trc"
            write_trc(dynamic, 10)
            write_trc(static, 1)
            manifest = work / "out/opensim_result.json"
            subprocess.run([
                sys.executable, str(ROOT / "scripts/trc_to_opensim.py"),
                "--trc", str(dynamic), "--scale-trc", str(static),
                "--output", str(work / "out"), "--trial", "smoke",
                "--mass", "70", "--height", "1.75", "--manifest", str(manifest),
            ], check=True, cwd=ROOT, capture_output=True, text=True)
            artifacts = json.loads(manifest.read_text())
            self.assertTrue(artifacts["ik_quality"]["passed"])
            subprocess.run([
                sys.executable, str(ROOT / "scripts/run_finalmodel_pipeline.py"), str(dynamic),
                "--mass", "70", "--height", "1.75", "--start", "0", "--end", "0.3",
                "--output", str(work / "muscle"), "--motion-type", "other",
                "--ik-input", artifacts["ik_motion"], "--model", artifacts["scaled_model"],
                "--model-is-scaled",
            ], check=True, cwd=ROOT, capture_output=True, text=True)
            activation = work / "muscle/Dynamics/demo/finalmodel_activations.mot"
            lines = activation.read_text().splitlines()
            end_header = next(i for i, line in enumerate(lines) if line.lower() == "endheader")
            self.assertEqual(len(lines[end_header + 1].split()) - 1, 118)


if __name__ == "__main__":
    unittest.main()
