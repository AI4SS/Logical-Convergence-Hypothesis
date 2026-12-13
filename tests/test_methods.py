"""Synthetic checks for the measurement identities. No model files needed."""

import unittest

import numpy as np

import logical_convergence as lc
from logical_convergence.circuits import mediation, rank_heads
from logical_convergence.geometry import bootstrap_cka, permutation_p, world_responses
from logical_convergence.interventions import calibrate, transfer_direction
from logical_convergence.probes import evidence_triplet, world_prompts
from logical_convergence.readout import cohen_kappa, probe_rescue, readout_gap


class Methods(unittest.TestCase):
    def test_truth_only(self):
        rng = np.random.default_rng(7)
        states = rng.normal(size=(5, 1, 6, 8)) + lc.TRUTH[..., None] * rng.normal(size=8)
        psi = lc.profiles(states)
        coords = lc.pca2(psi)
        gram = coords @ coords.T
        angles = np.arange(6) * np.pi / 3
        np.testing.assert_allclose(gram / gram[0, 0], np.cos(np.subtract.outer(angles, angles)))
        self.assertAlmostEqual(permutation_p(states), 12 / 720)
        np.testing.assert_allclose(bootstrap_cka(states, draws=10), [1, 1])
        residual, share = lc.remove_axis(states, lc.truth_axis(states))
        self.assertAlmostEqual(share, 1)
        with self.assertRaises(ValueError):
            lc.hexagon_cka(residual)

    def test_instance_order_and_centering(self):
        x = np.random.default_rng(2).normal(size=(3, 3, 6, 8))
        rows = world_responses(x)
        np.testing.assert_allclose(rows[:6], x[0, 0] - x[0].mean(axis=0))
        self.assertAlmostEqual(lc.linear_cka(rows, np.hstack([rows, rows])), 1)
        self.assertLess(lc.linear_cka(rows, rows[::-1]), 1)

    def test_prompts(self):
        prompts = world_prompts({w: w for w in reversed(lc.WORLDS)},
                                {v: v for v in reversed(lc.OPERATORS)})
        self.assertEqual(len(prompts), 18)
        self.assertTrue(prompts[6].startswith("World: beta\nStatement: A\n"))
        triplet = evidence_triplet(["fixed"] * 11, "query", true="t", false="f", uncertain="n")
        self.assertEqual([s.splitlines()[12] for s in triplet], ["t", "f", "n"])

    def test_decisions(self):
        gold = [0, 1, 2, 2]
        native = [0, 1, 1, 2]
        np.testing.assert_allclose(readout_gap(gold, gold, native), [0, 0, .5])
        self.assertEqual(probe_rescue(gold, gold, native), 1)
        self.assertAlmostEqual(cohen_kappa(gold, native), (.75 - .3125) / (1 - .3125))

    def test_circuits(self):
        effects = lc.patch_effects([.05, 2, 8], [0, 0, 0], [10, 1, 5], [10, 1, 6])
        np.testing.assert_allclose(effects, [.6, .3])
        self.assertEqual(rank_heads({(0, 1): (.9, 0), (0, 2): (.5, .6)})[0][0], (0, 2))
        self.assertAlmostEqual(mediation(.2, .3), -.5)
        q = lc.logical_basis([1, 0, 1], [-1, 0, 1], [.1, 2, 1])
        np.testing.assert_allclose(q @ q.T, np.diag([1, 1, 0]), atol=1e-12)

    def test_calibration_and_transfer(self):
        rng = np.random.default_rng(3)
        h = rng.normal(size=(4, 6))
        m = rng.normal(size=h.shape)
        q = np.eye(6)[:, :2]
        calibrated = calibrate(h, m, q, np.ones(4), .5)
        np.testing.assert_allclose(calibrated[:, :2], (h - .5 * m)[:, :2])
        np.testing.assert_allclose(calibrated[:, 2:], h[:, 2:])
        y = rng.normal(size=(4, 3))
        v = rng.normal(size=6)
        mapping = np.linalg.solve(h.T @ h + 50 * np.eye(6), h.T @ y)
        np.testing.assert_allclose(transfer_direction(h, y, v), mapping.T @ v)
