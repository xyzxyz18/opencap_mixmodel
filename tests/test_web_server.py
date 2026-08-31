import tempfile
import unittest
from pathlib import Path

from web_server import (
    complete_comparison_files, create_comparison_report, discover_job_ids,
    find_finalmodel_artifacts, find_intrinsics,
    normalize_hmr_backend, read_subject_metadata, result_root_from_activation,
    safe_video_name, write_metadata,
)


class WebServerTests(unittest.TestCase):
    def test_validates_user_selected_hmr_backend(self):
        self.assertEqual(normalize_hmr_backend("GVHMR"), "gvhmr")
        self.assertEqual(normalize_hmr_backend("wham"), "wham")
        self.assertEqual(normalize_hmr_backend(None), "gvhmr")
        with self.assertRaises(ValueError):
            normalize_hmr_backend("arbitrary-command")

    def test_resolves_nested_comparison_trial_from_activation(self):
        root = Path(__file__).resolve().parents[1]
        trial = root / "results" / ("a" * 32 + "e") / "expert_1"
        activation = trial / "MuscleAnalysis" / "Dynamics" / "demo" / "activation.mot"
        self.assertEqual(result_root_from_activation(activation), trial)

    def test_discovers_single_and_comparison_job_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            results, uploads = root / "results", root / "uploads"
            results.mkdir(); uploads.mkdir()
            single = "a" * 32
            comparison = "b" * 32
            (results / single).mkdir()
            (results / f"{comparison}e").mkdir()
            (results / f"{comparison}n").mkdir()
            (results / "gvhmr_smoke").mkdir()
            self.assertEqual(discover_job_ids(results, uploads), [single, comparison])

    def test_video_names_are_safe_and_keep_supported_suffix(self):
        self.assertEqual(safe_video_name("深蹲 test (1).MP4"), "test_1.mp4")
        with self.assertRaises(ValueError):
            safe_video_name("payload.exe")

    def test_explicit_intrinsics_and_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            intrinsics = root / "cameraIntrinsics.pickle"
            intrinsics.write_bytes(b"test")
            self.assertEqual(find_intrinsics(str(intrinsics)), intrinsics.resolve())
            metadata = root / "metadata.yaml"
            write_metadata(metadata, height=1.75, mass=70, sex="male", device="iPhone15Pro")
            text = metadata.read_text()
            self.assertIn("height_m: 1.75", text)
            self.assertIn("Cam0: iPhone15Pro", text)
            self.assertEqual(read_subject_metadata(metadata), (1.75, 70.0))

    def test_finds_finalmodel_compatible_artifact_set(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            kinematics = root / "MuscleAnalysis" / "Kinematics" / "demo.mot"
            model_dir = root / "MuscleAnalysis" / "Model"
            so_model = model_dir / "Gait2354_MoBL_ARMS_FullBody_SO.osim"
            marked_model = model_dir / "Gait2354_MoBL_ARMS_FullBody_marked.osim"
            kinematics.parent.mkdir(parents=True)
            model_dir.mkdir(parents=True)
            for path in (kinematics, so_model, marked_model):
                path.write_text("test")
            self.assertEqual(
                find_finalmodel_artifacts(root),
                (kinematics, so_model, marked_model),
            )

    def test_adds_models_paired_with_comparison_kinematics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "MuscleAnalysis"
            kinematics = root / "Kinematics" / "demo.mot"
            model = root / "Model" / "Gait2354_MoBL_ARMS_FullBody_marked.osim"
            kinematics.parent.mkdir(parents=True)
            model.parent.mkdir(parents=True)
            kinematics.write_text("motion")
            model.write_text("model")
            files = complete_comparison_files({"expert_kinematics": kinematics})
            self.assertEqual(files["expert_model"], model)

    def test_comparison_uses_whole_trial_activation_shares(self):
        template = """test\nnRows=2\nnColumns=3\nendheader\ntime\ta/activation\tb/activation\n0\t{}\t{}\n1\t{}\t{}\n"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            expert = root / "expert.mot"
            novice = root / "novice.mot"
            expert.write_text(template.format(.4, .5, .4, .5))
            novice.write_text(template.format(.2, .8, .2, .8))
            json_path, csv_path, payload = create_comparison_report(
                expert, novice, root / "report",
            )
            rows = {row["muscle"]: row for row in payload["summary"]}
            self.assertAlmostEqual(rows["a"]["expert_share"], .4 / .9)
            self.assertAlmostEqual(rows["a"]["novice_share"], .2)
            self.assertAlmostEqual(rows["a"]["share_difference"], .2 - .4 / .9)
            self.assertAlmostEqual(rows["b"]["expert_share"], .5 / .9)
            self.assertAlmostEqual(rows["b"]["novice_share"], .8)
            self.assertAlmostEqual(sum(row["expert_share"] for row in rows.values()), 1.0)
            self.assertAlmostEqual(sum(row["novice_share"] for row in rows.values()), 1.0)
            self.assertEqual(payload["aggregation"], "whole trial")
            self.assertEqual(payload["schema"], "opencap-muscle-comparison.v2")
            self.assertTrue(json_path.is_file())
            self.assertTrue(csv_path.is_file())


if __name__ == "__main__":
    unittest.main()
