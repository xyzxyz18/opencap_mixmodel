import json
import pickle
import tempfile
import unittest
from pathlib import Path

from muscle_pipeline import (
    discover_artifacts, inspect_nodes, is_fullbody_coordinate_motion, normalize_motion_type,
    run_muscle_postprocess,
)


TRC = """PathFileType\t4\t(X/Y/Z)\ttest.trc
DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits
30\t30\t2\t1\tm
Frame#\tTime\tPelvis
\t\tX1\tY1\tZ1

1\t0.0\t0\t1\t0
2\t0.1\t0\t1\t0
"""


class MusclePipelineTests(unittest.TestCase):
    def test_rejects_legacy_motion_before_fullbody_static_optimization(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "motion.mot"
            path.write_text("endheader\ntime\tpelvis_tx\tknee_angle_r\n")
            self.assertFalse(is_fullbody_coordinate_motion(path))
            path.write_text(
                "endheader\ntime\tpelvis_tx\tknee_angle_r\tshoulder_elv_r\telbow_flexion_r\n"
            )
            self.assertTrue(is_fullbody_coordinate_motion(path))

    def test_normalizes_opencap_activity_labels(self):
        self.assertEqual(normalize_motion_type("squatting"), "squats")
        self.assertEqual(normalize_motion_type("sit-to-stand"), "sit_to_stand")
        self.assertEqual(normalize_motion_type("unknown activity"), "other")

    def test_variable_node_layouts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for count, profile in ((24, "smpl"), (25, "openpose25"), (17, "generic")):
                path = root / f"nodes-{count}.pkl"
                with path.open("wb") as stream:
                    pickle.dump([[[0.0, 0.0, 0.0] for _ in range(count)]], stream)
                layout = inspect_nodes(path)
                self.assertEqual(layout["count"], count)
                self.assertEqual(layout["profile"], profile)
                self.assertTrue(all(max(edge) < count for edge in layout["edges"]))

    def test_discovers_nested_official_outputs_and_writes_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            trc = root / "MarkerData" / "trial" / "trial.trc"
            trc.parent.mkdir(parents=True)
            trc.write_text(TRC)
            ik = root / "OpenSim" / "IK" / "trial" / "trial.mot"
            ik.parent.mkdir(parents=True)
            ik.write_text("time\n")
            nodes = root / "trial_keypoints_3d_cam.pkl"
            with nodes.open("wb") as stream:
                pickle.dump([[[0, 0, 0] for _ in range(25)]], stream)
            artifacts = discover_artifacts(root)
            self.assertEqual(artifacts.trc, trc.resolve())
            result = run_muscle_postprocess(
                root, mass=70, height=1.75, skip_solver=True,
            )
            saved = json.loads(Path(result["manifest"]).read_text())
            self.assertEqual(saved["pose_nodes"]["count"], 25)
            frames = json.loads(Path(saved["pose_nodes"]["frames_file"]).read_text())
            self.assertEqual(frames["node_count"], 25)
            self.assertEqual(len(frames["frames"][0]), 25)
            self.assertEqual(saved["muscle_activation"]["expected_muscles"], 118)


if __name__ == "__main__":
    unittest.main()
