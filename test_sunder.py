import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import scan
from count import features
from review import pairs, sheet, trial


class TestSunder(unittest.TestCase):
    def test_seam_xyz_and_scaling(self):
        # Linear intensity ramp sampled either side of the first x chunk seam.
        def fake(channel, ijk):
            x, y, z = ijk
            dz, dy, dx = np.indices((64, 64, 64))
            return (x * 64 + dx) + 2 * (y * 64 + dy) + 3 * (z * 64 + dz)

        with patch.object(scan, "chunk", fake):
            coords = np.array([[63.6, 1.5, 2.5], [64.4, 1.25, 0.0]])
            expected = coords @ [1, 2, 3]
            np.testing.assert_allclose(scan.sample("cos", coords * 2), expected)
            np.testing.assert_allclose(scan.sample("grad", coords * 4), expected)

    def test_no_fetch_for_invalid_inputs(self):
        with self.assertRaises(ValueError):
            scan.sample("ct", np.array([0, 0, -1]))
        with self.assertRaises(ValueError):
            sheet(None, np.zeros(3), np.zeros(3))

    def test_candidates_include_equidistant_solution(self):
        signal = 120 + 100 * np.cos(np.linspace(0, 10 * np.pi, 101))
        ns, rows = features(np.tile(signal, (11, 1)))
        self.assertIn(5, ns)
        self.assertTrue(np.isfinite(rows).all())

    def test_csv_only_accepts_unique_finite_pairs(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.csv"
            path.write_text("1,2,3,4,5,6")
            a, b, ref, key = next(iter(pairs(path)))
            np.testing.assert_array_equal(a, [1, 2, 3])
            np.testing.assert_array_equal(b, [4, 5, 6])
            self.assertIsNone(ref)
            self.assertIsNone(key)
            for text in ["1,2,3,4,5", "1,2,nan,4,5,6", "1,2,3,4,5,6\n4,5,6,1,2,3"]:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    list(pairs(path))

    def test_trial_hides_training_lines(self):
        pts = np.array([[11.0, 1.0, 4.0], [20.0, 1.0, 5.0]])
        with patch("review.annotations", return_value=[("1", pts), ("2", pts + 12000)]):
            _a, _b, answer, key = trial(1)[0]
            self.assertEqual((answer, key), (1, "1"))
            for invalid in (0, 2):
                with self.assertRaises(ValueError):
                    trial(invalid)

    def test_two_endpoints_only(self):
        p = np.array([[40.0, 50.0, 60.0], [60.0, 50.0, 60.0]])
        with (
            patch(
                "review.profiles", return_value=np.tile(np.arange(21.0), (11, 1))
            ) as prof,
            patch("review.predict", return_value=(3, 0.75)),
            patch("review.section", return_value=""),
        ):
            html = sheet(None, *p, ref=4, key="42")
            self.assertIn('"ref": 4', html)
            self.assertIn('"n": 3', html)
            self.assertNotIn("/*DATA*/", html)
            np.testing.assert_array_equal(np.array(prof.call_args.args), p)
