"""Tests for CAMB redshift batching and node reconstruction."""

import importlib.util
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

from jet._boltzmann import camb_matter_power, camb_sigma8


class TestCAMBRedshiftBatches(unittest.TestCase):
    def setUp(self):
        self.theta = np.array([0.049, 0.31, 67.66, 0.9665, 2.1e-9, -0.42, -1.75, 0.06])
        self.z = np.array([0.5, 0.0, 0.25, 0.5, 1.0, 0.2500000001])
        self.batches = []
        fake = Mock(model=types.SimpleNamespace(max_transfer_redshifts=3))
        fake.get_results.side_effect = self._results
        self.patches = [
            patch("jet._boltzmann._import_camb", return_value=fake),
            patch("jet._boltzmann._camb_params", side_effect=self._params),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()

    def _params(self, theta, kmax, redshifts):
        self.batches.append(np.array(redshifts))
        self.assertLessEqual(len(redshifts), 3)
        return redshifts

    def _results(self, redshifts):
        z = np.sort(redshifts)[::-1]
        result = Mock(transfer_redshifts=z)

        def sigma(**kwargs):
            self.assertEqual(kwargs["var1"], "delta_tot")
            self.assertEqual(kwargs["var2"], "delta_tot")
            return 1 / (1 + z[kwargs["z_indices"]])

        def power(**kwargs):
            self.assertEqual(kwargs["var1"], "delta_nonu")
            self.assertEqual(kwargs["var2"], "delta_nonu")
            k = np.geomspace(kwargs["minkh"], kwargs["maxkh"], kwargs["npoints"])
            return k, z[::-1], (1 + z[::-1, None]) * k[None, :]

        result.get_sigmaR.side_effect = sigma
        result.get_matter_power_spectrum.side_effect = power
        return result

    def test_sigma_preserves_duplicates_unsorted_and_close_nodes(self):
        actual = camb_sigma8(self.theta, z=self.z)
        np.testing.assert_allclose(actual, 1 / (1 + self.z), rtol=0, atol=1e-15)
        self.assertEqual([len(b) for b in self.batches], [3, 2])

    def test_cb_power_preserves_requested_axes_and_field(self):
        k = np.array([0.01, 0.003, 0.1])
        actual = camb_matter_power(self.theta, k, self.z)
        np.testing.assert_allclose(actual, (1 + self.z[:, None]) * k, rtol=1e-14)
        self.assertEqual([len(b) for b in self.batches], [3, 2])

    def test_small_request_uses_one_batch(self):
        camb_sigma8(self.theta, z=[0.5, 0.1])
        self.assertEqual(len(self.batches), 1)

    def test_invalid_redshift_vectors_raise(self):
        for z in ([], [[0.0, 0.5]], [float("nan")]):
            with self.subTest(z=z), self.assertRaises(ValueError):
                camb_sigma8(self.theta, z=z)


@unittest.skipUnless(importlib.util.find_spec("camb"), "CAMB is optional")
class TestCAMBDenseRedshifts(unittest.TestCase):
    def setUp(self):
        self.theta = np.array([0.049, 0.31, 67.66, 0.9665, 2.1e-9, -0.42, -1.75, 0.06])
        self.z = np.linspace(0.0, 0.75, 384)[::-1]
        self.indices = np.array([0, 7, 127, 255, 256, 383])

    def tearDown(self):
        del self.theta

    def test_real_sigma_matches_sparse_reference_across_batch_boundary(self):
        dense = camb_sigma8(self.theta, z=self.z)
        reference = camb_sigma8(self.theta, z=self.z[self.indices])
        np.testing.assert_allclose(dense[self.indices], reference, rtol=1e-5, atol=0)

    def test_real_cb_power_matches_sparse_reference_across_batch_boundary(self):
        k = np.geomspace(0.001, 0.2, 12)
        dense = camb_matter_power(self.theta, k, self.z, kmax=2.0)
        reference = camb_matter_power(self.theta, k, self.z[self.indices], kmax=2.0)
        np.testing.assert_allclose(dense[self.indices], reference, rtol=1e-5, atol=0)
