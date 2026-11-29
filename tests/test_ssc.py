"""Window normalization and independent full-sky limits."""

import unittest

import numpy as np

from jet.inference.ssc import cap_power, response_covariance


class TestSSC(unittest.TestCase):
    def setUp(self):
        self.k = np.linspace(0.001, 0.1, 200)
        self.w = np.full(200, self.k[1] - self.k[0])
        self.w[[0, -1]] /= 2

    def tearDown(self):
        del self.k, self.w

    def test_fullsky_direct_radial_limit(self):
        chi = np.array([100.0, 200.0])
        responses = np.array([[1.0, 2.0], [2.0, -1.0]])
        actual = response_covariance(
            [0.1, 0.2],
            chi,
            self.k,
            self.w,
            np.ones((2, 200)),
            responses,
            cap_power(4 * np.pi, 5),
            4 * np.pi,
        )
        kernel = np.sinc(chi[:, None] * self.k / np.pi)
        g = (responses * np.array([0.1, 0.2])) @ kernel
        expected = (g * (self.w * self.k**2 / (2 * np.pi**2))) @ g.T
        np.testing.assert_allclose(actual, expected, atol=1e-18)
        self.assertTrue(np.all(np.linalg.eigvalsh(actual) >= -1e-18))

    def test_cap_parseval(self):
        area = 2 * np.pi
        cl = cap_power(area, 2000)
        self.assertLess(abs(np.dot(2 * np.arange(cl.size) + 1, cl) / area - 1), 0.001)
        self.assertEqual(cl[0], area**2 / (4 * np.pi))

    def test_cap_against_direct_plane_wave_quadrature(self):
        from numpy.polynomial.legendre import leggauss
        from scipy.special import j0

        area = np.pi
        chi = np.array([100.0, 200.0])
        wz = np.array([0.1, 0.2])
        responses = np.array([[1.0, 2.0], [2.0, -1.0]])
        mu, wmu = leggauss(48)
        x, wx = leggauss(48)
        boundary = 1 - area / (2 * np.pi)
        x = (1 - boundary) * x / 2 + (1 + boundary) / 2
        wx = wx * (1 - boundary) / 2
        kr = chi[:, None, None, None] * self.k[None, None, None, :]
        phase = np.exp(1j * kr * mu[None, :, None, None] * x[None, None, :, None])
        transverse = j0(
            kr * np.sqrt(1 - mu**2)[None, :, None, None] * np.sqrt(1 - x**2)[None, None, :, None]
        )
        angular = 2 * np.pi / area * np.sum(phase * transverse * wx[None, None, :, None], axis=2)
        amplitude = np.einsum("iz,zmk->imk", responses * wz, angular)
        expected = np.einsum(
            "imk,jmk,m,k->ij", amplitude, amplitude.conj(), wmu, self.w * self.k**2 / (4 * np.pi**2)
        ).real
        actual = response_covariance(
            wz, chi, self.k, self.w, np.ones((2, self.k.size)), responses, cap_power(area, 40), area
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-18)
        zero = response_covariance(
            wz,
            chi,
            self.k,
            self.w,
            np.ones((2, self.k.size)),
            np.zeros_like(responses),
            cap_power(area, 40),
            area,
        )
        np.testing.assert_array_equal(zero, 0)
