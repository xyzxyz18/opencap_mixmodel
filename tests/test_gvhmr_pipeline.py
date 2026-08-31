import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gvhmr_pipeline import (
    normalize_smpl_params, run_gvhmr_to_opensim,
    virtual_markers_from_gvhmr, write_trc,
)
from scripts.trc_to_opensim import find_ik_report
from utils.opensim.defaults import defaults
from utils.opensim.marker_contract import mapped_markers_from_geometry


class GVHMRPipelineTests(unittest.TestCase):
    def test_finds_extensionless_opensim_report_for_dotted_trial_name(self):
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "2026-08-18_16.22.34_ik_marker_errors"
            report.write_text("report")
            self.assertEqual(
                find_ik_report(Path(folder), "2026-08-18_16.22.34", "ik_marker_errors"),
                report,
            )

    def test_fullbody_runtime_configuration_has_matching_smpl_tasks(self):
        config = defaults()
        self.assertNotIn("Lai", config["OPENSIM_MODEL_PATH"])
        self.assertTrue(Path(config["OPENSIM_MODEL_PATH"]).is_file())
        marker_root = ET.parse(config["OPENSIM_MARKER_SET_PATH"]).getroot()
        ik_root = ET.parse(config["OPENSIM_IK_SETUP_PATH"]).getroot()
        marker_names = {node.attrib["name"] for node in marker_root.iter("Marker")}
        task_names = {node.attrib["name"] for node in ik_root.iter("IKMarkerTask")}
        self.assertEqual(marker_names, task_names)
        self.assertIn("MidHip", marker_names)
        self.assertNotIn("midHip", marker_names)

    def test_normalizes_smplx_body_pose_to_standard_smpl(self):
        params = {
            "global_orient": np.zeros((3, 3)), "body_pose": np.zeros((3, 63)),
            "betas": np.ones(10), "transl": np.zeros((3, 3)),
        }
        result = normalize_smpl_params(params)
        self.assertEqual(result["body_pose"].shape, (3, 69))
        self.assertEqual(result["betas"].shape, (3, 10))
        np.testing.assert_array_equal(result["body_pose"][:, 63:], 0)

    def test_samples_opencap_markers_from_native_smplx(self):
        vertices = np.zeros((2, 9000, 3), dtype=np.float32)
        joints = np.zeros((2, 24, 3), dtype=np.float32)
        joints[:, 17] = [1, 2, 3]
        names, markers = virtual_markers_from_gvhmr(vertices, joints)
        self.assertEqual(markers.shape, (2, 18, 3))
        self.assertEqual(markers[:, names.index("RShoulder"), :].tolist(), [[1, 2, 3], [1, 2, 3]])
        self.assertEqual(names[0], "MidHip")
        self.assertEqual(names[-1], "LSmallToe")

    def test_every_marker_uses_its_exact_native_joint_or_vertex_source(self):
        mapping = json.loads(
            Path(defaults()["OPENSIM_MARKER_MAPPING_PATH"]).read_text(encoding="utf-8")
        )["markers"]
        vertices = np.zeros((2, 9000, 3), dtype=np.float32)
        joints = np.zeros((2, 24, 3), dtype=np.float32)
        for index in range(vertices.shape[1]):
            vertices[:, index] = [10000 + index, 1, 2]
        for index in range(joints.shape[1]):
            joints[:, index] = [index, 3, 4]
        names, markers = mapped_markers_from_geometry(vertices, joints)
        for item in mapping:
            source = item["source"]
            expected = joints[:, source["index"]] if source["type"] == "joint" else vertices[:, source["index"]]
            np.testing.assert_array_equal(markers[:, names.index(item["name"])], expected)

    def test_wham_conversion_returns_native_not_openpose_regressed_joints(self):
        source = (Path(__file__).resolve().parents[1] / "utils/opensim/utils_opensim.py").read_text()
        self.assertIn('smpl_joints = output["joints3d"]', source)
        self.assertNotIn("def smplx_to_markers", source)

    def test_writes_valid_metre_trc_in_opensim_axes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "markers.trc"
            markers = np.array([[[1, 2, 3]], [[2, 3, 4]]], dtype=float)
            write_trc(path, ["Pelvis"], markers, 30.0)
            lines = path.read_text().splitlines()
            self.assertEqual(lines[2].split("\t")[2:5], ["2", "1", "m"])
            np.testing.assert_allclose([float(x) for x in lines[5].split("\t")[2:]], [3, 0, -1])

    def test_gvhmr_stage_writes_stable_intermediate_contract(self):
        frames = 2
        result = SimpleNamespace(
            smpl_params_world={
                "global_orient": np.zeros((frames, 3)),
                "body_pose": np.zeros((frames, 63)),
                "betas": np.zeros(10), "transl": np.zeros((frames, 3)),
            },
            smpl_params_camera={
                "global_orient": np.zeros((frames, 3)),
                "body_pose": np.zeros((frames, 63)),
                "betas": np.zeros((frames, 10)), "transl": np.zeros((frames, 3)),
            },
            vertices_world_smplx=np.zeros((frames, 9000, 3)),
            joints_world_smplx=np.zeros((frames, 24, 3)),
            joints_camera=np.zeros((frames, 24, 3)), fps=30.0,
        )
        fake_gvhmr = SimpleNamespace(recover=lambda *_args, **_kwargs: result)
        geometry = (np.zeros((frames, 9000, 3)), np.zeros((frames, 24, 3)))
        with tempfile.TemporaryDirectory() as folder, \
             patch.dict("sys.modules", {"gvhmr": fake_gvhmr}), \
             patch("gvhmr_pipeline._native_smplx_geometry", return_value=geometry):
            video = Path(folder) / "input.mp4"
            video.write_bytes(b"video")
            artifacts = run_gvhmr_to_opensim(video, Path(folder) / "out", run_opensim=False)
            self.assertTrue(Path(artifacts["smpl_file"]).is_file())
            self.assertTrue(Path(artifacts["trc_file"]).is_file())
            saved = np.load(artifacts["smpl_file"])
            self.assertEqual(saved["body_pose"].shape, (frames, 69))


if __name__ == "__main__":
    unittest.main()
