import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts.audit_fullbody_model import audit_model, audit_xml
from scripts.trc_to_opensim import marker_error_summary, trc_marker_names
from utils.opensim.defaults import defaults
from utils.opensim.artifacts import load_artifact_manifest


ROOT = Path(__file__).resolve().parents[1]


class FullBodyContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = defaults()
        cls.audit = audit_xml(Path(cls.config["OPENSIM_MODEL_PATH"]))
        cls.mapping = json.loads(
            Path(cls.config["OPENSIM_MARKER_MAPPING_PATH"]).read_text(encoding="utf-8")
        )

    def test_model_structure_geometry_and_118_muscles(self):
        self.assertEqual(self.audit["muscle_count"], 118)
        self.assertGreater(len(self.audit["bodies"]), 30)
        self.assertGreater(len(self.audit["coordinates"]), 50)
        self.assertFalse(self.audit["missing_geometry"])
        for required in ("pelvis", "femur_r", "tibia_l", "humerus_r", "ulna_l"):
            self.assertIn(required, self.audit["bodies"])

    def test_118_muscles_collapse_to_44_documented_functional_groups(self):
        import re
        definitions = [
            (r"^glut_max", "glute_max"), (r"^glut_med", "glute_med"),
            (r"^bifem", "hamstring"), (r"^(sar|tfl|iliacus|psoas)", "hip_flexor"),
            (r"^(add_mag|pect_|grac)", "adductor"),
            (r"^(quad_fem|gem_|peri_)", "hip_rotator"),
            (r"^(rect_fem|vas_int)", "quadriceps"),
            (r"^(med_gas|soleus)", "calf"), (r"^tib_ant", "tibialis_ant"),
            (r"^tib_post", "tibialis_post"), (r"^ercspn", "spinal"),
            (r"^(intobl|extobl)", "oblique"), (r"^delt", "deltoid"),
            (r"^(supsp|infsp|subsc|tmin)", "rotator_cuff"),
            (r"^(tmaj|lat)", "latissimus"), (r"^pecm", "chest"),
            (r"^(corb|bic|bra_|brd)", "arm_flexor"),
            (r"^(tri|anc)", "triceps"), (r"^sup_", "supinator"),
            (r"^(pt_|pq_)", "pronator"), (r"^(ecr|ecu)", "wrist_extensor"),
            (r"^(fcr|fcu|pl_)", "wrist_flexor"),
        ]
        groups = set()
        for name in self.audit["muscles"]:
            match = next(
                (label for pattern, label in definitions if re.search(pattern, name.lower())),
                None,
            )
            self.assertIsNotNone(match, name)
            groups.add((match, name[-1]))
        self.assertEqual(len(groups), 44)

    def test_real_opensim_init_system_when_binding_is_available(self):
        result = audit_model(Path(self.config["OPENSIM_MODEL_PATH"]))
        validation = result["opensim_init_system"]
        if validation.get("skipped"):
            self.skipTest(validation["skipped"])
        self.assertTrue(validation["passed"])

    def test_marker_mapping_parent_bodies_offsets_and_sources_are_explicit(self):
        items = self.mapping["markers"]
        self.assertEqual(len(items), 18)
        csv_indices = {}
        for row in (ROOT / "utils/data/vertices_keypoints_corr.csv").read_text(
            encoding="utf-8-sig"
        ).splitlines()[1:]:
            if row:
                name, index = row.split(",")
                csv_indices[name] = int(index)
        for item in items:
            self.assertIn(item["parent_body"], self.audit["bodies"])
            self.assertEqual(len(item["local_offset_m"]), 3)
            self.assertIn(item["source"]["type"], {"joint", "vertex", "weighted_vertices"})
            self.assertTrue(item["anatomy"])
            self.assertEqual(set(item["uses"]), {"scale", "ik"})
            if item["source"]["type"] == "vertex":
                self.assertEqual(csv_indices[item["source"]["label"]], item["source"]["index"])

    def test_marker_set_mapping_and_ik_tasks_match_exactly(self):
        mapped = {item["name"] for item in self.mapping["markers"]}
        marker_root = ET.parse(self.config["OPENSIM_MARKER_SET_PATH"]).getroot()
        ik_root = ET.parse(self.config["OPENSIM_IK_SETUP_PATH"]).getroot()
        markers = {node.attrib["name"] for node in marker_root.iter("Marker")}
        tasks = {node.attrib["name"] for node in ik_root.iter("IKMarkerTask")}
        self.assertEqual(mapped, markers)
        self.assertEqual(mapped, tasks)

    def test_marker_xml_parent_frames_and_offsets_match_mapping_exactly(self):
        marker_root = ET.parse(self.config["OPENSIM_MARKER_SET_PATH"]).getroot()
        xml_markers = {node.attrib["name"]: node for node in marker_root.iter("Marker")}
        for item in self.mapping["markers"]:
            marker = xml_markers[item["name"]]
            self.assertEqual(
                marker.findtext("socket_parent_frame"),
                f"/bodyset/{item['parent_body']}",
            )
            xml_offset = [float(value) for value in marker.findtext("location").split()]
            self.assertEqual(xml_offset, [float(value) for value in item["local_offset_m"]])

    def test_scale_measurements_reference_real_markers_and_bodies(self):
        rules = json.loads(
            Path(self.config["OPENSIM_SCALE_CONFIG_PATH"]).read_text(encoding="utf-8")
        )
        marker_names = {item["name"] for item in self.mapping["markers"]}
        for measurement in rules["measurements"]:
            self.assertTrue(set(measurement["right"] + measurement["left"]) <= marker_names)
            self.assertTrue(set(measurement["bodies"]) <= set(self.audit["bodies"]))

    def test_quality_threshold_checks_mean_and_peak(self):
        import tempfile
        report = "header\nendheader\ntime total_squared_error marker_error_RMS max\n0 0 .01 .02\n1 0 .02 .12\n"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "errors.sto"
            path.write_text(report)
            quality = marker_error_summary(path)
            self.assertFalse(quality["passed"])
            self.assertEqual(quality["frames"], 2)

    def test_success_path_has_no_legacy_lai_artifact_guess(self):
        standalone = (ROOT / "run_mono_standalone.py").read_text(encoding="utf-8")
        backend = (ROOT / "scripts/trc_to_opensim.py").read_text(encoding="utf-8")
        self.assertNotIn("LaiUhlrich2022_scaled_no_patella.osim", standalone)
        self.assertNotIn("removePatella(", backend)
        self.assertIn(
            'output_paths["pose_source"] = "OptimizePose"',
            (ROOT / "optimization.py").read_text(),
        )

    def test_manifest_contract_resolves_exact_artifacts(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            payload = {"ik_quality": {"passed": True}}
            for key in (
                "model", "marker_set", "scale_setup", "ik_setup",
                "scaled_model", "trc", "ik_motion",
            ):
                path = root / f"{key}.asset"
                path.write_text(key)
                payload[key] = str(path)
            (root / "opensim_result.json").write_text(json.dumps(payload))
            loaded = load_artifact_manifest(root / "nested" / "motion.mot")
            self.assertEqual(Path(loaded["ik_motion"]), Path(payload["ik_motion"]).resolve())
            self.assertEqual(loaded["ik_quality"], {"passed": True})


if __name__ == "__main__":
    unittest.main()
