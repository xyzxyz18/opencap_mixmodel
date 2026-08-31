import tempfile
import unittest
from pathlib import Path

from scripts.trc_to_opensim import motion_coordinate_ranges


class TrcToOpenSimTests(unittest.TestCase):
    def test_reads_selected_coordinate_ranges(self):
        text = """Coordinates
inDegrees=yes
endheader
time\tknee_angle_r\tankle_angle_r
0\t-10\t5
1\t-90\t-12
"""
        with tempfile.TemporaryDirectory() as folder:
            motion = Path(folder) / "motion.mot"
            motion.write_text(text)
            ranges = motion_coordinate_ranges(
                motion, ("knee_angle_r", "ankle_angle_r")
            )
            self.assertEqual(ranges["knee_angle_r"]["minimum_deg"], -90)
            self.assertEqual(ranges["ankle_angle_r"]["maximum_deg"], 5)

    def test_rejects_missing_selected_coordinates(self):
        text = "Coordinates\nendheader\ntime\tknee_angle_r\n0\t-10\n"
        with tempfile.TemporaryDirectory() as folder:
            motion = Path(folder) / "motion.mot"
            motion.write_text(text)
            with self.assertRaisesRegex(RuntimeError, "ankle_angle_r"):
                motion_coordinate_ranges(
                    motion, ("knee_angle_r", "ankle_angle_r")
                )


if __name__ == "__main__":
    unittest.main()
