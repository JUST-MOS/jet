"""Tests for the cluster forecast input boundary."""

import unittest

import numpy as np

from jet.inference.cluster import cosmology_vector, fumagalli2024_inputs


class TestClusterInputs(unittest.TestCase):
    def setUp(self):
        self.parameters = dict(
            Omegab=0.049, Omegacb=0.31, H0=67.66, ns=0.9665, As=2.1e-9, w0=-1.0, wa=0.0, mnu=0.06
        )

    def tearDown(self):
        del self.parameters

    def test_all_native_parameters_are_preserved(self):
        for name, value in dict(
            Omegab=0.05, Omegacb=0.32, H0=70, ns=0.97, As=2.2e-9, w0=-0.9, wa=0.1, mnu=0.1
        ).items():
            self.parameters[name] = value
        np.testing.assert_array_equal(
            cosmology_vector(self.parameters)[0], list(self.parameters.values())
        )

    def test_total_density_uses_current_hubble_and_neutrino_mass(self):
        for hubble, mass in [(60, 0.0), (70, 0.1), (80, 0.3)]:
            p = self.parameters.copy()
            p.pop("Omegacb")
            p.update(Omega_m=0.32, H0=hubble, mnu=mass)
            self.assertAlmostEqual(
                cosmology_vector(p)[0, 1], 0.32 - mass / (93.14 * (hubble / 100) ** 2)
            )

    def test_ambiguous_and_invalid_inputs_raise(self):
        for updates in [
            dict(sigma8=0.81),
            dict(Omega_m=0.31),
            dict(As=float("nan")),
            dict(w0=-2),
            dict(typo=1),
            dict(H0=0),
        ]:
            with self.subTest(updates=updates):
                with self.assertRaises(ValueError):
                    cosmology_vector(self.parameters | updates)

    def test_correlated_mass_systematic_and_log_units(self):
        inputs = fumagalli2024_inputs()
        c = inputs["mass_covariance_ln"]
        sys = inputs["mass_systematic_dex"]
        self.assertAlmostEqual(c[0, 1], np.log(10) ** 2 * sys[0] * sys[1])
        np.linalg.cholesky(c)
        self.assertEqual(inputs["reference_counts"].sum(), 6964)
        inputs["z_edges"][0] = 99
        self.assertEqual(fumagalli2024_inputs()["z_edges"][0], 0.1)


class TestClusterMoments(unittest.TestCase):
    def setUp(self):
        self.mass = np.array([1e14, 2e14])

    def tearDown(self):
        del self.mass

    def test_powerlaw_hmf_integral_and_area_scaling(self):
        from numpy.polynomial.legendre import leggauss

        from jet.inference.cluster import integrate_cluster_moments

        x, w = leggauss(64)
        low, high = 10.0, 100.0
        mass = np.exp((np.log(high) - np.log(low)) * x / 2 + (np.log(high) + np.log(low)) / 2)
        weights = w * np.log(high / low) / 2

        def integrate(volume):
            return integrate_cluster_moments(
                1 / mass[None, :], np.ones((1, 1, mass.size)), mass, weights, [volume]
            )

        base, doubled = integrate(3.0), integrate(6.0)
        np.testing.assert_allclose(base["counts"], [3 * (1 / low - 1 / high)], rtol=1e-12)
        np.testing.assert_allclose(
            base["mean_mass"], [np.log(high / low) / (1 / low - 1 / high)], rtol=1e-12
        )
        np.testing.assert_allclose(doubled["counts"], 2 * base["counts"])
        np.testing.assert_allclose(doubled["mean_mass"], base["mean_mass"])

    def test_constant_bias_cancels_in_mean_response(self):
        from jet.inference.cluster import integrate_cluster_moments

        r = integrate_cluster_moments(
            np.ones((1, 2)), np.ones((1, 1, 2)), self.mass, [1.0, 1.0], [3.0], np.full((1, 2), 2.0)
        )
        np.testing.assert_allclose(r["counts"], [6.0])
        np.testing.assert_allclose(r["mean_mass"], [1.5e14])
        np.testing.assert_allclose(r["count_response_weighted"], [[12.0]])
        np.testing.assert_allclose(r["logmass_response_weighted"], 0, atol=1e-15)

    def test_zero_scatter_deterministic_selection(self):
        from jet.inference.cluster import lognormal_selection

        q = lognormal_selection(
            self.mass,
            [0.2],
            [0.1, 0.3],
            [10.0, 45.0, 100.0],
            np.log(30),
            1.0,
            scatter=0.0,
            photoz_scatter=0.0,
        )
        np.testing.assert_array_equal(q[:, 0], np.eye(2))

    def test_disjoint_bins_are_probabilities(self):
        from jet.inference.cluster import lognormal_selection

        q = lognormal_selection(
            self.mass, [0.15, 0.25], [0.1, 0.2, 0.3], [1.0, 30.0, 1000.0], np.log(30), 1.0
        )
        self.assertEqual(q.shape, (4, 2, 2))
        self.assertTrue(np.all(q >= 0))
        self.assertTrue(np.all(q.sum(axis=0) <= 1 + 1e-15))


class TestHMFSupport(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch

        self.patches = [
            patch("jet.emulator.hmf.z_grid", return_value=np.array([0.0, 0.25, 0.5])),
            patch("jet.emulator.hmf.mass_edges", return_value=np.array([1e11, 1e13, 1e14, 1e15])),
            patch("jet.emulator.hmf.mass_slices", return_value=np.array([[0, 4], [0, 4], [0, 3]])),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        del self.patches

    def test_redshift_interpolation_requires_both_training_blocks(self):
        from jet.inference.cluster import builtin_hmf_mass_support

        self.assertEqual(builtin_hmf_mass_support([0.1, 0.3]), (1e11, 1e14))
        self.assertEqual(builtin_hmf_mass_support([0.25]), (1e11, 1e15))
        with self.assertRaises(ValueError):
            builtin_hmf_mass_support([0.6])


class TestMassFallback(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock, patch

        self.theta = [0.049, 0.31, 67.66, 0.9665, 2.1e-9, -1.0, 0.0, 0.06]
        self.hmf = Mock()
        self.hmf.dndlnM.side_effect = lambda theta, z, M: np.full((1, len(z), len(M)), 7.0)
        self.support = patch(
            "jet.inference.cluster.builtin_hmf_mass_support",
            side_effect=lambda z: (10.0, 100.0 if z[0] < 0.3 else 50.0),
        )
        self.baseline = patch(
            "jet.emulator.hmf.castro23_dndlnM",
            side_effect=lambda theta, z, M: np.full((1, len(z), len(M)), 3.0),
        )
        self.support.start()
        self.baseline.start()
        self.addCleanup(self.support.stop)
        self.addCleanup(self.baseline.stop)

    def tearDown(self):
        del self.hmf

    def test_only_outside_cells_use_revised_formula(self):
        from jet.inference.cluster import forecast_hmf

        result = forecast_hmf(self.theta, [0.2, 0.4], [5.0, 20.0, 75.0, 150.0], self.hmf)
        np.testing.assert_array_equal(result["dndlnM"], [[3, 7, 3, 3], [3, 7, 3, 3]])
        np.testing.assert_array_equal(
            result["fallback_mask"], [[True, False, True, True], [True, False, True, True]]
        )

    def test_cosmology_outside_box_is_not_mass_fallback(self):
        from jet.inference.cluster import forecast_hmf

        self.theta[1] = 0.1
        with self.assertRaises(ValueError):
            forecast_hmf(self.theta, [0.2, 0.4], [5.0, 20.0, 75.0, 150.0], self.hmf)

    def test_smooth_band_and_fixed_boundary(self):
        from jet.inference.cluster import forecast_hmf

        upper = 50.0
        masses = upper * 10.0 ** np.array([-0.2, -0.1, -0.05, 0.0, 0.1])
        result = forecast_hmf(self.theta, [0.2, 0.4], masses, self.hmf, safe_mass_upper=upper)
        np.testing.assert_allclose(result["formula_weight"][0], [0, 0, 0.5, 1, 1], atol=1e-13)
        np.testing.assert_allclose(result["dndlnM"][0], [7, 7, 5, 3, 3], atol=1e-12)
        np.testing.assert_allclose(result["formula_component"][0], [0, 0, 1.5, 3, 3], atol=1e-12)
        for mass in self.hmf.dndlnM.call_args.kwargs["M"]:
            self.assertLess(mass, upper)
        with self.assertRaises(ValueError):
            forecast_hmf(self.theta, [0.2, 0.4], masses, self.hmf, safe_mass_upper=100.0)

    def test_castro23_mode_uses_formula_at_all_masses_without_hmf_gp(self):
        from jet.inference.cluster import forecast_hmf

        result = forecast_hmf(
            self.theta,
            [0.2, 0.4],
            [5.0, 20.0, 45.0, 150.0],
            self.hmf,
            hmf_model="castro23",
        )
        self.hmf.dndlnM.assert_not_called()
        np.testing.assert_array_equal(result["dndlnM"], np.full((2, 4), 3.0))
        np.testing.assert_array_equal(result["formula_component"], result["dndlnM"])
        np.testing.assert_array_equal(result["formula_weight"], np.ones((2, 4)))
        np.testing.assert_array_equal(result["fallback_mask"], np.ones((2, 4), bool))

    def test_unknown_hmf_model_is_rejected(self):
        from jet.inference.cluster import forecast_hmf

        with self.assertRaisesRegex(ValueError, "hmf_model"):
            forecast_hmf(self.theta, [0.2], [20.0], self.hmf, hmf_model="typo")


class TestForecastAssembly(unittest.TestCase):
    def setUp(self):
        class Model:
            inputs = {"mass_covariance_ln": np.array([[0.04]])}

            def predict(self, p, with_bias=False):
                return dict(
                    counts=np.array([p["a"]]),
                    mean_mass=np.array([np.exp(p["b"])]),
                    data=np.array([p["a"], p["b"]]),
                    formula_count_fraction=np.array([0.0]),
                    formula_mass_fraction=np.array([0.0]),
                )

            def ssc(self, prediction, k, k_weights, lmax):
                return np.diag([5.0, 0.0])

        self.model = Model()

    def tearDown(self):
        del self.model

    def test_both_modes_and_prior_information(self):
        from jet.inference.cluster import run_cluster_forecast

        kw = dict(
            fiducial={"a": 10.0, "b": 2.0},
            steps={"a": 0.01, "b": 0.01},
            scales={"a": 10.0, "b": 1.0},
        )
        base = run_cluster_forecast(self.model, **kw)
        ssc = run_cluster_forecast(self.model, include_ssc=True, **kw)
        np.testing.assert_allclose(base["covariance_parameters"], np.diag([10.0, 0.04]), atol=1e-10)
        np.testing.assert_allclose(ssc["covariance_parameters"], np.diag([15.0, 0.04]), atol=1e-10)
        prior = run_cluster_forecast(self.model, prior_precision=np.diag([0.1, 0.0]), **kw)
        self.assertAlmostEqual(prior["covariance_parameters"][0, 0], 5.0)
        self.assertEqual(base["rank_status"], "full_rank")

    def test_probe_decomposition_and_singular_subprobes(self):
        from jet.inference.cluster import run_cluster_forecast

        kw = dict(
            fiducial={"a": 10.0, "b": 2.0},
            steps={"a": 0.01, "b": 0.01},
            scales={"a": 10.0, "b": 1.0},
        )
        joint = run_cluster_forecast(self.model, **kw)
        count = run_cluster_forecast(self.model, probe="counts", **kw)
        wl = run_cluster_forecast(self.model, probe="wl", **kw)
        np.testing.assert_allclose(joint["fisher_data"], count["fisher_data"] + wl["fisher_data"])
        self.assertEqual(count["rank_status"], "unresolved_rank")
        self.assertEqual(wl["rank_status"], "unresolved_rank")
        np.testing.assert_array_equal(count["data_indices"], [0])
        np.testing.assert_array_equal(wl["data_indices"], [1])

    def test_singular_result_is_explicit(self):
        from jet.inference.cluster import run_cluster_forecast

        result = run_cluster_forecast(
            self.model,
            {"a": 10.0, "b": 2.0, "unused": 0.0},
            {"a": 0.01, "b": 0.01, "unused": 0.01},
            {"a": 10.0, "b": 1.0, "unused": 1.0},
        )
        self.assertEqual(result["rank_status"], "unresolved_rank")
        self.assertTrue(np.isnan(result["covariance_parameters"]).all())


class TestTailAndMassResponse(unittest.TestCase):
    def setUp(self):
        from jet.inference.cluster import ClusterForecast

        self.parameters = dict(
            Omegab=0.049, Omegacb=0.31, H0=67.66, ns=0.9665, As=2.1e-9, w0=-1.0, wa=0.0, mnu=0.06
        )
        self.model = ClusterForecast.__new__(ClusterForecast)
        self.model.spectral_equivalence = False
        self.model.hmf_model = "hybrid"
        self.model._target_cache = {}
        self.model.z = np.array([0.2])
        self.model.wz = np.ones(1)
        self.model.mass = np.array([20.0, 100.0])
        self.model.wm = np.ones(2)
        self.model.upper = 50.0
        self.model.selection = lambda m, z, p: np.eye(2)[:, None, :]
        self.model.inputs = {
            "mass_geometry_slope_ln": np.array([-0.5, -0.7]),
            "mass_geometry_reference_Omega_m": 0.3,
        }
        prediction = dict(
            dndlnM=np.array([[7.0, 3.0]]),
            formula_component=np.array([[0.0, 3.0]]),
            tail_component=np.array([[0.0, 3.0]]),
            formula_weight=np.array([[0.0, 1.0]]),
            fallback_mask=np.array([[False, True]]),
        )
        native = cosmology_vector(self.parameters)
        self.model._cache = {tuple(native[0]): (prediction, np.ones(1), np.ones(1))}

    def tearDown(self):
        del self.model

    def test_tail_amplitude_preserves_emulator_and_mass_means(self):
        base = self.model.predict(self.parameters)
        p = dict(self.parameters, tail_ln_amplitude=0.1)
        varied = self.model.predict(p)
        np.testing.assert_allclose(varied["counts"] / base["counts"], [1.0, np.exp(0.1)])
        np.testing.assert_allclose(varied["mean_mass"], base["mean_mass"])
        np.testing.assert_allclose(varied["actual_formula_count_fraction"], [0.0, 1.0])
        np.testing.assert_allclose(varied["pure_fallback_count_fraction"], [0.0, 1.0])

    def test_tail_tilt_and_total_matter_mass_response(self):
        p = dict(self.parameters, tail_slope=0.1)
        result = self.model.predict(p)
        np.testing.assert_allclose(result["counts"], [7.0, 3.0 * 2.0**0.1])
        total = 0.31 + 0.06 / (93.14 * (0.6766**2))
        response = np.array([-0.5, -0.7]) * (total - 0.3)
        np.testing.assert_allclose(result["mass_geometry_response"], response)
        np.testing.assert_allclose(
            result["data"][2:], np.log(result["mean_mass"] / 1e14) - response
        )


class TestSpectralForecast(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch

        self.parameters = dict(
            Omegab=0.049,
            Omegacb=0.31,
            H0=67.66,
            ns=0.9665,
            As=2.1e-9,
            w0=-0.42,
            wa=-1.75,
            mnu=0.06,
            lnA=3.0,
            B=0.65,
            scatter=0.25,
        )
        self.z = np.array([0.1, 0.5])
        self.rows = []
        self.patches = [
            patch("jet.inference.cluster.builtin_hmf_mass_support", return_value=(1e12, 1e15)),
            patch("jet.emulator.hmf.HMFEmulator.load"),
            patch("jet.inference.cluster.forecast_hmf", side_effect=self._hmf),
            patch("jet.equivalence.EquivalentCosmology", side_effect=self._equivalent),
        ]
        self.mocks = [p.start() for p in self.patches]

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def _equivalent(self, theta, **kwargs):
        from unittest.mock import Mock

        target = np.asarray(theta).reshape(8)

        def mapped(z):
            rows = np.tile(target, (len(z), 1))
            rows[:, 5] = -0.9 + 0.02 * np.asarray(z) + 0.01 * target[5]
            rows[:, 6] = 0.0
            return rows

        return Mock(theta_as=target, theta=mapped)

    def _hmf(self, theta, z, mass, **kwargs):
        self.rows.append((np.array(theta), np.array(z)))
        shape = (1, len(mass))
        phi = np.full(shape, np.exp(theta[5]))
        return dict(
            dndlnM=phi,
            formula_component=phi * 0.2,
            tail_component=phi * 0.2,
            formula_weight=np.full(shape, 0.2),
            fallback_mask=np.zeros(shape, bool),
            mass_support=np.array([[1e12, 1e15]]),
        )

    def test_target_geometry_and_remapping_at_each_perturbation(self):
        from jet.cosmology import Cosmology
        from jet.inference.cluster import ClusterForecast

        inputs = dict(
            area_deg2=10000,
            z_edges=np.array([0.0, 0.3, 0.8]),
            richness_edges=np.array([1.0, 1000.0]),
        )
        model = ClusterForecast(
            inputs,
            self.z,
            np.array([0.1, 0.1]),
            np.array([1e14, 2e14]),
            np.ones(2),
            spectral_equivalence=True,
        )
        base = model.predict(self.parameters)
        expected = Cosmology(Omegab=0.049, Omegacb=0.31, H0=67.66, w0=-0.42, wa=-1.75, mnu=0.06)
        np.testing.assert_allclose(base["chi"], expected.comoving_distance(self.z) * 0.6766)
        self.assertEqual(len(self.rows), 2)
        self.assertNotEqual(self.rows[0][0][5], self.rows[1][0][5])
        conversion_calls = self.mocks[3].call_count
        model.predict(dict(self.parameters, lnA=3.01))
        self.assertEqual(self.mocks[3].call_count, conversion_calls)
        self.assertEqual(len(self.rows), 2)
        model.predict(dict(self.parameters, w0=-0.41))
        self.assertEqual(len(self.rows), 4)
        self.assertNotEqual(self.rows[0][0][5], self.rows[2][0][5])
        np.testing.assert_allclose(base["auxiliary_cosmology"][:, 6], 0.0)

    def test_native_mode_still_rejects_outside_dark_energy(self):
        with self.assertRaises(ValueError):
            cosmology_vector(
                {k: v for k, v in self.parameters.items() if k not in ("lnA", "B", "scatter")}
            )

    def test_castro23_spectral_mode_forwards_selector_without_loading_hmf_gp(self):
        from jet.inference.cluster import ClusterForecast

        model = ClusterForecast(
            dict(
                area_deg2=10000,
                z_edges=np.array([0.0, 0.3, 0.8]),
                richness_edges=np.array([1.0, 1000.0]),
            ),
            self.z,
            np.array([0.1, 0.1]),
            np.array([1e14, 2e14]),
            np.ones(2),
            spectral_equivalence=True,
            hmf_model="castro23",
        )
        model.predict(self.parameters)
        self.mocks[1].assert_not_called()
        self.assertEqual(len(self.mocks[2].call_args_list), 2)
        for call in self.mocks[2].call_args_list:
            self.assertEqual(call.kwargs["hmf_model"], "castro23")
