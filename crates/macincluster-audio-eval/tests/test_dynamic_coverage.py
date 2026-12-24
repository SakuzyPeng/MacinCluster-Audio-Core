"""参考探针的非负、幅度和为一的份额约束。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from dynamic_coverage import continuous_routes, instant_bounds


class CoverageTests(unittest.TestCase):
    def test_unreachable_target_has_matching_primal_and_dual_bounds(self):
        carriers = np.eye(2)
        exact = instant_bounds(carriers, np.array([0.2, 0.8]))
        self.assertAlmostEqual(exact["upper"], 0.0)
        outside = instant_bounds(carriers, np.array([0.8, 0.8]))
        self.assertAlmostEqual(outside["lower"], 0.3)
        self.assertAlmostEqual(outside["upper"], 0.3)

    def test_moving_columns_require_changing_weights_even_at_a_constant_target(self):
        shift = np.linspace(0, 0.02, 65)
        left = np.column_stack((0.10 + shift, 0.90 - shift))
        right = np.column_stack((0.84 + shift, 0.16 - shift))
        carriers = np.stack((left, right), axis=1)
        reference = np.array([0.5, 0.5])
        target, weights, _, error = continuous_routes(carriers, reference, start=512)
        np.testing.assert_allclose(target, reference, atol=1e-10, rtol=0)
        self.assertLess(error, 1e-10)
        self.assertTrue(np.all(weights > 0.3))
        frozen_end = weights[0] @ carriers[-1]
        self.assertAlmostEqual(float(np.max(np.abs(frozen_end - reference))), 0.02)


if __name__ == "__main__":
    unittest.main()
