"""Independent redshift forecasts use marginal, not conditional, data noise."""

import unittest

import numpy as np

from tools.validation.forecast_cluster_spectroz import BREAKS, EDGES, _quadrature, _single


class TestSpectroscopicRedshiftForecast(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(42)
        j = random.normal(size=(30, 7))
        noise = random.normal(size=(30, 8))
        self.covariance = np.eye(30) + noise @ noise.T
        self.result = dict(
            counts=np.arange(1, 16, dtype=float),
            mean_mass=np.arange(15, dtype=float) + 1e14,
            data=np.arange(30, dtype=float),
            jacobian=j,
            covariance_data=self.covariance,
            covariance_ssc=np.zeros((30, 30)),
            scales=np.ones(7),
        )

    def tearDown(self):
        self.result = None

    def test_single_bin_uses_marginal_noise(self):
        rows = np.r_[np.arange(5, 10), np.arange(20, 25)]
        result = _single(self.result, 1)
        covariance = self.covariance[np.ix_(rows, rows)]
        j = self.result["jacobian"][rows]
        expected = j.T @ np.linalg.solve(covariance, j)
        conditional = j.T @ np.linalg.inv(self.covariance)[np.ix_(rows, rows)] @ j
        np.testing.assert_allclose(result["fisher_total"], expected, rtol=1e-12)
        self.assertFalse(np.allclose(result["fisher_total"], conditional))
        self.assertEqual(result["covariance_parameters"].shape, (7, 7))
        np.testing.assert_array_equal(result["counts"], self.result["counts"][5:10])
        np.testing.assert_array_equal(result["z_edges"], EDGES[1:3])

    def test_quadrature_has_no_redshift_migration(self):
        z, wz = _quadrature(16, BREAKS)
        self.assertTrue(np.all(z > 0))
        self.assertTrue(np.all(z < 0.6))
        for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True):
            selected = (z >= lo) & (z < hi)
            self.assertAlmostEqual(wz[selected].sum(), hi - lo)

    def test_singular_bin_has_no_finite_bounds(self):
        self.result["jacobian"][:, -1] = self.result["jacobian"][:, -2]
        result = _single(self.result, 0)
        self.assertEqual(result["rank_status"], "unresolved_rank")
        self.assertTrue(np.isnan(result["covariance_parameters"]).all())
