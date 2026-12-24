"""响应域求解器的导数、原生控制补偿、误差下界和流式量化回归。"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from check_joint_response import Accumulator, evaluation_spans, polynomial, select_tracks
from joint_response import compensation_gains, output_chunks, pack, signed, track_positions
from response_solver import Atlas, JointFit, control_routes


class JointResponseTests(unittest.TestCase):
    def test_track_selection_uses_plan_order_and_only_isolates_requested_external_inputs(self):
        channels = np.array([10, 11, 0, 2])
        self.assertEqual(select_tracks(channels, None, synthetic=False), ([0, 1, 2, 3], []))
        self.assertEqual(select_tracks(channels, [3, 11], synthetic=False), ([3, 0], [3, 0]))
        self.assertEqual(select_tracks([10, 11, 12], None, synthetic=True), ([0, 1, 2], [0]))
        for invalid in ([4], [0], [-1], [11, 11], []):
            with self.subTest(tracks=invalid), self.assertRaises(ValueError):
                select_tracks(channels, invalid, synthetic=False)

    def test_extra_measurements_are_opt_in_and_use_the_input_timeline(self):
        frames = 48_000 * 80
        self.assertEqual(evaluation_spans(frames, None, []), {"whole": (0, frames)})
        self.assertEqual(
            evaluation_spans(frames, [78, 80], [0, frames - 1]),
            {"whole": (0, frames), "78_to_80s": (78 * 48_000, frames)},
        )
        for window, points in [([-1, 1], []), ([2, 2], []), ([1, 81], []), (None, [-1]), (None, [frames])]:
            with self.subTest(window=window, points=points), self.assertRaises(ValueError):
                evaluation_spans(frames, window, points)

    def test_joint_gradient_includes_render_history_and_two_complementary_sends(self):
        rng = np.random.default_rng(17)
        axes = (np.array([-1.0, 1.0]), np.array([-1.0, 1.0]), np.array([0.0, 1.0]))
        atlas = Atlas(axes, rng.uniform(0.1, 1.0, (2, 2, 2, 12)))
        times = np.arange(9) * 512
        path = rng.uniform([-0.5, -0.5, 0.2], [0.5, 0.5, 0.8], (3, 2, 3))
        target = rng.uniform(0.0, 0.6, (9, 3, 12))
        energy = rng.uniform(0.1, 1.0, (9, 3))
        energy[3, 0] = 0.0
        fit = JointFit(atlas, times, times[::4], target, energy, observation_stride=1)
        pairs = np.broadcast_to([0, 1], (3, 3, 2))
        shares = rng.uniform(0.2, 0.8, (3, 3))
        dp, ds = rng.normal(size=path.shape), rng.normal(size=shares.shape)
        _, pgrad, sgrad = fit.loss_gradient(path, pairs, shares)
        analytic = np.sum(dp * pgrad) + np.sum(ds * sgrad)
        eps = 1e-6
        before = fit.loss_gradient(path - eps * dp, pairs, shares - eps * ds)[0]
        after = fit.loss_gradient(path + eps * dp, pairs, shares + eps * ds)[0]
        self.assertAlmostEqual(analytic, (after - before) / (2 * eps), places=7)

    def test_control_routes_compensate_two_moving_responses(self):
        x = np.linspace(0.0, 0.15, 13)
        h = np.stack(
            (np.column_stack((0.1 + x, 0.9 - x)), np.column_stack((0.8 + 0.2 * x, 0.2 - 0.2 * x))), axis=1
        )
        target = np.broadcast_to([0.5, 0.5], (len(x), 1, 2))
        g, report = control_routes(h, target, np.ones((len(x), 1)))
        self.assertTrue((g > 0.1).all())
        np.testing.assert_allclose(g.sum(axis=2), 1.0)
        np.testing.assert_allclose(g @ h, target, atol=1e-10)
        self.assertGreater(np.max(abs(g[0] @ h[-1] - target[-1])), 0.05)
        self.assertLess(report["final"], 1e-20)

    def test_energy_moments_agree_with_direct_samples_and_affine_line_bound(self):
        rng = np.random.default_rng(25)
        length = 73
        u = np.arange(length) / length
        g = rng.uniform(0.15, 0.85, (3, 1))
        g = np.concatenate((g, 1 - g), axis=1)
        dg = rng.uniform(-0.1, 0.1, (3, 1))
        dg = np.concatenate((dg, -dg), axis=1)
        h, dh = rng.normal(size=(2, 12)), rng.normal(size=(2, 12))
        t, dt = rng.normal(size=(3, 12)), rng.normal(size=(3, 12))
        w = rng.random((length, 3))
        poly = polynomial(g, dg, h, dh, t, dt)
        acc = Accumulator(3, True)
        acc.push(np.polynomial.polynomial.polyvander(u, 4).T @ w, poly, poly, t, dt, h, dh)
        result = acc.summary([0])
        f = u[:, None, None]
        reference = t + f * dt
        error = (g + f * dg) @ (h + f * dh) - reference
        rms = np.sqrt(np.sum(w[..., None] * error**2) / w.sum())
        self.assertAlmostEqual(result["joint_rms"], rms, places=11)
        rows, weight = reference.reshape(-1, 12), w.ravel()
        sigma = np.linalg.svd(
            np.sqrt(weight[:, None]) * (rows - np.average(rows, axis=0, weights=weight)), compute_uv=False
        )
        self.assertAlmostEqual(
            result["static_pair_affine_lower_rms"], np.linalg.norm(sigma[1:]) / np.sqrt(w.sum()), places=11
        )

    def test_quantized_pcm_is_invariant_to_chunking_and_retains_lfe(self):
        rng = np.random.default_rng(78)
        raw = pack(rng.integers(-3000, 3000, (37, 13)))
        channel = np.array([10, 11, 12])
        gain = np.array([0.5, 0.0, 2.0])
        route = rng.uniform(size=(4, 3, 2))
        route /= route.sum(axis=2, keepdims=True)
        knots = np.array([0, 13, 28, 34])

        def mix(chunk):
            return b"".join(output_chunks(raw, channel, gain, knots, route, chunk_frames=chunk))

        expected = mix(37)
        for chunk in (1, 3, 17):
            self.assertEqual(mix(chunk), expected)
        output = np.frombuffer(expected, dtype=np.uint8).reshape(37, 12, 3)
        np.testing.assert_array_equal(output[:, 3], raw[:, 3])
        total = signed(output[:, 10:]).sum(axis=1)
        self.assertLessEqual(np.max(abs(total - signed(raw[:, channel]) @ gain)), 1.0)

    def test_headroom_preserves_effective_mix_on_positive_and_negative_peaks(self):
        raw = np.zeros((5, 13, 3), dtype=np.uint8)
        signal = np.array(
            [[6_000_000, 6_000_000, 7_000_000], [-7_000_000, -7_000_000, 400]] * 2 + [[500, -300, 100]]
        )
        raw[:, 10:] = pack(signal)
        raw[:, 3] = pack(signal[:, 1])
        channels = np.array([10, 11, 12])
        gains = np.array([1.0, 1.0, 1.5])
        times = np.array([0, 3])
        sends = np.array([[[1, 0], [1, 0], [0, 1]]] * 2)
        scale = compensation_gains(raw, channels, gains, times, sends)
        np.testing.assert_allclose(scale, [14_000_000 / 8388608, 10_500_000 / 8388607])
        expected = (signal * gains) @ sends[0]
        for chunk in (1, 4):
            packed = b"".join(output_chunks(raw, channels, gains, times, sends, chunk_frames=chunk, output_gain=scale))
            physical = np.frombuffer(packed, dtype=np.uint8).reshape(5, 12, 3)
            self.assertTrue((np.abs(signed(physical[:, 10:]) - expected / scale) <= 0.5).all())
            np.testing.assert_array_equal(physical[:, 3], raw[:, 3])

    def test_seed_uses_authored_motion_in_scene_order(self):
        tracks = [{"fixed_position": True, "position": [0, 1, 0]},
                  {"fixed_position": False, "positions": [[-1, 0, 0], [1, 0, 0]]}]
        np.testing.assert_array_equal(track_positions(tracks, 2),
                                      [[[0, 1, 0], [-1, 0, 0]], [[0, 1, 0], [1, 0, 0]]])


if __name__ == "__main__":
    unittest.main()
