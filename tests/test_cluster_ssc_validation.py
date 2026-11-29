"""Tests for SSC convergence acceptance in physically rescaled coordinates."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.validation.validate_cluster_w0wa_ssc import _case, _compare


class TestSSCConvergenceAcceptance(unittest.TestCase):
    def setUp(self):
        self.base = dict(
            covariance_ssc=np.diag([1.0, 2.0, 0.0, 0.0]),
            covariance_data=np.diag([2.0, 4.0, 1.0, 1.0]),
            covariance_parameters=np.eye(4),
            counts=np.array([10.0, 20.0]),
            mean_mass=np.array([1e14, 2e14]),
        )

    def tearDown(self):
        del self.base

    def test_rejects_unconverged_ssc_even_if_parameter_errors_are_unchanged(self):
        other = copy.deepcopy(self.base)
        other["covariance_ssc"] *= 1.02
        result = _compare(self.base, other, 2)
        self.assertFalse(result["passed"])
        np.testing.assert_array_equal(result["sigma_relative"], np.zeros(4))

    def test_rescaling_observable_units_preserves_acceptance(self):
        other = copy.deepcopy(self.base)
        other["covariance_ssc"] *= 1.001
        original = _compare(self.base, other, 2)
        rescaled = []
        d = np.array([1e6, 1e-6, 1.0, 1.0])
        for case in (self.base, other):
            new = copy.deepcopy(case)
            for field in ("covariance_ssc", "covariance_data"):
                new[field] *= d[:, None] * d
            rescaled.append(new)
        scaled = _compare(*rescaled, 2)
        self.assertTrue(original["passed"])
        self.assertTrue(scaled["passed"])
        for field in (
            "ssc_normalized_frobenius_relative",
            "ssc_diagonal_max_relative",
            "total_covariance_whitened_operator",
        ):
            self.assertAlmostEqual(original[field], scaled[field], places=12)

    def test_rejects_unconverged_dark_energy_degeneracy(self):
        other = copy.deepcopy(self.base)
        # Equal marginal variances can hide changes in the w0-wa ellipse area.
        other["covariance_parameters"][2, 3] = 0.5
        other["covariance_parameters"][3, 2] = 0.5
        result = _compare(self.base, other, 2)
        np.testing.assert_array_equal(result["sigma_relative"], np.zeros(4))
        self.assertFalse(result["passed"])


class TestSSCCheckpointParameters(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.output = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_rejects_cached_result_with_different_integration_settings(self):
        np.savez(
            self.output / "cached.npz", fingerprint="test", k=np.linspace(1e-5, 0.3, 2), lmax=64
        )
        with self.assertRaisesRegex(ValueError, "quadrature differs"):
            _case(self.output, "cached", None, None, None, "test", nk=3)
