import unittest
from unittest.mock import patch

import numpy as np
import scan
from count import features
from review import sheet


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
