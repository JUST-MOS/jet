"""Independent analytic limits for Fisher calculations."""

import unittest

import numpy as np

from jet.inference.fisher import (
    gaussian_information,
    numerical_jacobian,
    parameter_covariance,
    poisson_information,
)


class TestFisher(unittest.TestCase):
    def setUp(self):
        self.j = np.array([[1.0, 2.0], [3.0, -1.0]])

    def tearDown(self):
        del self.j

    def test_derivative_polynomial(self):
        j = numerical_jacobian(
            lambda x: np.array([x[0] ** 4 + x[1], x[1] ** 3]), [2.0, 3.0], [0.01, 0.02]
        )
        np.testing.assert_allclose(j, [[32, 1], [0, 27]], atol=1e-10)

    def test_poisson_limit(self):
        n = np.array([10.0, 30.0])
        np.testing.assert_allclose(
            poisson_information(self.j, n), gaussian_information(self.j, np.diag(n))
        )

    def test_scaled_inverse_and_rank(self):
        f = np.array([[4.0, 1.0], [1.0, 3.0]])
        d = np.array([1e-9, 1.0])
        native = f / d[:, None] / d
        np.testing.assert_allclose(
            parameter_covariance(native, d), np.linalg.inv(f) * d[:, None] * d
        )
        with self.assertRaises(np.linalg.LinAlgError):
            parameter_covariance(np.ones((2, 2)), [1.0, 1.0])

    def test_one_sided_boundary_stencil(self):
        def model(x):
            if not 0 <= x[0] <= 1:
                raise ValueError("outside physical domain")
            return np.array([x[0] + x[0] ** 4])

        for point, expected in [(0.0, 1.0), (1.0, 5.0)]:
            np.testing.assert_allclose(
                numerical_jacobian(model, [point], [0.01], [[0.0, 1.0]]), [[expected]], atol=1e-10
            )

    def test_shared_calibration_covariance_matches_nuisance_marginalization(self):
        stat = np.diag([0.02, 0.03])
        systematic = np.array([0.05, 0.08])
        covariance_information = gaussian_information(
            self.j, stat + np.outer(systematic, systematic)
        )
        extended = np.column_stack([self.j, systematic])
        information = gaussian_information(extended, stat)
        information[-1, -1] += 1
        marginalized = (
            information[:2, :2]
            - np.outer(information[:2, 2], information[2, :2]) / information[2, 2]
        )
        np.testing.assert_allclose(covariance_information, marginalized, rtol=1e-12)

    def test_near_zero_roundoff_does_not_hide_real_asymmetry(self):
        information = np.array([[1.0, 1e-16], [2e-16, 2.0]])
        np.testing.assert_allclose(
            parameter_covariance(information, [1.0, 1.0]), np.diag([1.0, 0.5]), atol=1e-14
        )
        information[0, 1] = 0.001
        with self.assertRaises(ValueError):
            parameter_covariance(information, [1.0, 1.0])
