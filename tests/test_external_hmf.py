"""External HMF contracts and dependency-free forecast assembly."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from jet.inference import ClusterForecast, ExternalHMF, run_cluster_forecast, write_hmf_request
from jet.inference.fisher import numerical_jacobian


class TestExternalHMF(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.fid = dict(
            Omegab=0.049,
            Omega_m=0.31,
            H0=90.0,
            ns=0.9665,
            sigma8=0.81,
            w0=-0.42,
            wa=-1.75,
            mnu=0.06,
            lnA=3.0,
            B=0.65,
            scatter=0.25,
        )
        self.z = np.array([0.2])
        self.mass = np.array([1e14, 2e14])
        self.request = self.root / "request.npz"
        self.path = self.root / "completed.npz"

    def tearDown(self):
        self.temp.cleanup()

    def _table(self, steps=None, *, bounds=None, kind="hybrid", phi=None):
        steps = dict(Omega_m=0.002, lnA=0.002) if steps is None else steps
        write_hmf_request(self.request, self.fid, steps, z=self.z, mass=self.mass, bounds=bounds)
        with np.load(self.request) as data:
            arrays = dict(data)
        n = len(arrays["cosmologies"])
        meta = dict(
            source="analytic_test_only",
            version="1",
            model_kind=kind,
            mass_definition="200m",
            density_convention="comoving",
            matter_field="cb",
            halo_finder="synthetic",
            particle_treatment="declared_test_particles",
            subhalo_treatment="excluded",
            amplitude_method="synthetic target sigma8",
            weights_or_coefficients="analytic_v1",
            units=dict(mass="Msun/h", dndlnM="(h/Mpc)^3"),
            validity=dict(description="synthetic finite grid"),
            completion=dict(description="explicit synthetic components"),
            native_parameter_names=arrays["parameter_names"].tolist(),
            native_cosmologies=arrays["cosmologies"].tolist(),
            approximations=[],
        )
        total = np.broadcast_to([10.0, 20.0], (n, 1, 2)).copy() if phi is None else phi(arrays)
        weight = (
            np.array([[0.5, 1.0]])
            if kind == "hybrid"
            else np.full((1, 2), float(kind == "formula"))
        )
        component = (
            np.broadcast_to([2.0, 20.0], total.shape).copy() if kind == "hybrid" else total * weight
        )
        arrays.update(
            dndlnM=total,
            formula_weight=weight,
            formula_component=component,
            emulator_valid=np.broadcast_to(weight < 1, total.shape).copy(),
            formula_extrapolation_mask=np.broadcast_to([[False, True]], total.shape).copy(),
            metadata_json=np.array(json.dumps(meta)),
        )
        np.savez(self.path, **arrays)
        return arrays

    def _model(self, table):
        return ClusterForecast(
            dict(area_deg2=100.0, mass_covariance_ln=np.array([[0.1]])),
            self.z,
            [1.0],
            self.mass,
            [1.0, 1.0],
            hmf=table,
            selection=lambda m, z, p: np.ones((1, len(z), len(m))),
        )

    def test_shared_central_and_boundary_stencils_with_mor_reuse(self):
        for point, bounds in [
            (0.31, None),
            (0.31, [[0.31, 0.4], [-10, 10]]),
            (0.4, [[0.31, 0.4], [-10, 10]]),
        ]:
            with self.subTest(point=point):
                self.fid["Omega_m"] = point
                arrays = self._table(bounds=bounds)
                table = ExternalHMF.from_npz(self.path)
                self.assertEqual(len(table.cosmologies), 5)
                visited = []

                def forward(x, table=table, visited=visited):
                    p = self.fid | dict(zip(["Omega_m", "lnA"], x, strict=True))
                    visited.append(table.evaluate(p, z=self.z, mass=self.mass)["sample_id"])
                    return np.array([x[0] ** 3 + x[1]])

                actual = numerical_jacobian(forward, [point, 3.0], [0.002, 0.002], bounds)
                np.testing.assert_allclose(actual, [[3 * point**2, 1.0]], rtol=1e-10)
                self.assertEqual(len(set(visited)), 5)
                self.assertEqual(str(arrays["request_id"]), table.request_id)
        first = self._table(dict(Omega_m=0.002, lnA=0.002))["request_id"]
        second = self._table(dict(Omega_m=0.002, lnA=0.03, B=0.01))["request_id"]
        self.assertEqual(first, second)

    def test_original_native_coordinates_are_not_converted(self):
        self.fid["Omegacb"] = self.fid.pop("Omega_m")
        self.fid["As"] = 2.1e-9
        self.fid.pop("sigma8")
        self._table(dict(As=1e-11))
        table = ExternalHMF.from_npz(self.path)
        self.assertIn("As", table.parameter_names)
        self.assertIn("Omegacb", table.parameter_names)
        self.assertNotIn("sigma8", table.parameter_names)
        table.evaluate(self.fid, z=self.z, mass=self.mass)

    def test_exact_matching_roundtrip_and_changed_requests(self):
        self._table()
        table = ExternalHMF.from_npz(self.path)
        p = self.fid | dict(Omega_m=np.nextafter(0.31, 1.0))
        table.evaluate(p, z=np.nextafter(self.z, 1.0), mass=self.mass)
        for updates in [dict(Omega_m=0.311), dict(H0=90.01), dict(sigma8=0.82)]:
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError, "missing"):
                table.evaluate(self.fid | updates, z=self.z, mass=self.mass)
        p = dict(self.fid)
        p["Omegacb"] = p.pop("Omega_m")
        with self.assertRaisesRegex(ValueError, "coordinate"):
            table.evaluate(p, z=self.z, mass=self.mass)
        with self.assertRaisesRegex(ValueError, "nodes"):
            self._model(ExternalHMF.from_npz(self.path)).hmf.match_axes([0.21], self.mass)
        with self.assertRaises(ValueError):
            table.dndlnM[0] = 0

    def test_sample_id_permutation_and_corrupt_identity(self):
        arrays = self._table()
        order = np.arange(5)[::-1]
        for key in [
            "cosmologies",
            "sample_id",
            "dndlnM",
            "formula_component",
            "emulator_valid",
            "formula_extrapolation_mask",
        ]:
            arrays[key] = arrays[key][order]
        meta = json.loads(str(arrays["metadata_json"]))
        meta["native_cosmologies"] = np.array(meta["native_cosmologies"])[order].tolist()
        arrays["metadata_json"] = json.dumps(meta)
        np.savez(self.path, **arrays)
        table = ExternalHMF.from_npz(self.path)
        self.assertEqual(table.evaluate(self.fid, z=self.z, mass=self.mass)["sample_id"], 0)
        arrays["mass"] = self.mass * 1.01
        np.savez(self.path, **arrays)
        with self.assertRaisesRegex(ValueError, "request_id"):
            ExternalHMF.from_npz(self.path)

    def test_invalid_component_contracts_and_pickle_are_rejected(self):
        bad = [
            dict(dndlnM=np.full((5, 1, 2), -1.0)),
            dict(formula_weight=np.ones((5, 1, 2))),
            dict(formula_weight=np.full((1, 2), 1.1)),
            dict(
                formula_weight=np.ones((1, 2)),
                formula_component=np.broadcast_to([10.0, 20.0], (5, 1, 2)),
            ),
            dict(emulator_valid=np.zeros((5, 1, 2), bool)),
            dict(emulator_valid=np.ones((5, 1, 2))),
            dict(formula_component=np.full((5, 1, 2), 100.0)),
            dict(formula_extrapolation_mask=np.zeros((5, 1, 2))),
            dict(extra=np.array([dict(unsafe=True)], dtype=object)),
            dict(schema_version=np.array(2)),
        ]
        for updates in bad:
            with self.subTest(updates=list(updates)), self.assertRaises(ValueError):
                arrays = self._table()
                arrays.update(updates)
                np.savez(self.path, **arrays)
                ExternalHMF.from_npz(self.path)
        for field in [
            "dndlnM",
            "formula_component",
            "formula_weight",
            "emulator_valid",
            "formula_extrapolation_mask",
        ]:
            with self.subTest(missing=field), self.assertRaises(ValueError):
                arrays = self._table()
                arrays.pop(field)
                np.savez(self.path, **arrays)
                ExternalHMF.from_npz(self.path)

    def test_metadata_units_actual_inputs_and_neutrino_approximation(self):
        arrays = self._table()
        meta = json.loads(str(arrays["metadata_json"]))
        col = meta["native_parameter_names"].index("mnu")
        for row in meta["native_cosmologies"]:
            row[col] = 0.0
        arrays["metadata_json"] = json.dumps(meta)
        np.savez(self.path, **arrays)
        with self.assertRaisesRegex(ValueError, "neutrino mismatch"):
            ExternalHMF.from_npz(self.path)
        meta["approximations"] = ["User accepted reference mnu=.06, actual mnu=0."]
        arrays["metadata_json"] = json.dumps(meta)
        np.savez(self.path, **arrays)
        table = ExternalHMF.from_npz(self.path)
        result = run_cluster_forecast(self._model(table), self.fid, dict(lnA=0.002), dict(lnA=1.0))
        self.assertEqual(result["external_native_cosmology"][col], 0.0)
        ref_col = list(result["external_reference_parameter_names"]).index("mnu")
        self.assertEqual(result["external_reference_cosmology"][ref_col], 0.06)
        self.assertEqual(result["hmf_model"], "external")
        self.assertEqual(
            json.loads(result["hmf_metadata_json"])["approximations"], meta["approximations"]
        )
        for change in [
            dict(units=dict(mass="Msun", dndlnM="Mpc^-3")),
            dict(mass_definition="500c"),
            dict(version=""),
            dict(native_cosmologies=[]),
            dict(approximations=None),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                arrays["metadata_json"] = json.dumps(meta | change)
                np.savez(self.path, **arrays)
                ExternalHMF.from_npz(self.path)

    def test_external_forecast_bypasses_bundles_and_integrates_actual_component(self):
        self._table()
        table = ExternalHMF.from_npz(self.path)
        with (
            patch("jet.inference.cluster.cosmology_vector", side_effect=AssertionError),
            patch("jet.inference.cluster.cosmo_parameter_spec", side_effect=AssertionError),
            patch("jet.inference.cluster.builtin_hmf_mass_support", side_effect=AssertionError),
            patch("jet.inference.cluster.forecast_hmf", side_effect=AssertionError),
            patch.dict(
                "sys.modules", dict(aletheiacosmo=None, colossus=None, sklearn=None, skops=None)
            ),
        ):
            model = self._model(table)
            result = model.predict(self.fid)
            np.testing.assert_allclose(result["actual_formula_count_fraction"], [22 / 30])
            np.testing.assert_allclose(result["formula_count_fraction"], [25 / 30])
            np.testing.assert_allclose(result["pure_fallback_count_fraction"], [20 / 30])
            np.testing.assert_allclose(result["formula_extrapolation_count_fraction"], [20 / 30])
            volume = result["counts"][0] / 30
            np.testing.assert_allclose(result["mean_mass"], [(10e14 + 40e14) / 30], rtol=1e-14)
            self.assertGreater(volume, 0.0)
            with self.assertRaisesRegex(ValueError, "SSC"):
                model.predict(self.fid, with_bias=True)
            with self.assertRaisesRegex(ValueError, "SSC"):
                run_cluster_forecast(
                    model, self.fid, dict(lnA=0.002), dict(lnA=1.0), include_ssc=True
                )
            with self.assertRaisesRegex(ValueError, "tail"):
                model.predict(self.fid | dict(tail_ln_amplitude=0.01))
        for flags in [
            dict(hmf_model="hybrid"),
            dict(hmf_model="castro23"),
            dict(spectral_equivalence=True),
        ]:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                ClusterForecast(
                    dict(area_deg2=100.0), self.z, [1.0], self.mass, [1.0, 1.0], hmf=table, **flags
                )

    def test_pure_formula_and_complete_emulator(self):
        for kind, expected in [("formula", 1.0), ("emulator", 0.0)]:
            with self.subTest(kind=kind):
                arrays = self._table(kind=kind)
                for key in ["formula_weight", "formula_component"]:
                    arrays.pop(key)
                if kind == "formula":
                    arrays.pop("emulator_valid")
                else:
                    arrays.pop("formula_extrapolation_mask")
                np.savez(self.path, **arrays)
                table = ExternalHMF.from_npz(self.path)
                result = self._model(table).predict(self.fid)
                np.testing.assert_allclose(result["actual_formula_count_fraction"], expected)

    def test_hubble_dependent_mass_and_density_unit_conversion(self):
        def producer(arrays):
            col = list(arrays["parameter_names"]).index("H0")
            h = arrays["cosmologies"][:, col, None, None] / 100
            mass_msun = self.mass[None, None, :] / h
            return 1e24 / mass_msun**2 / h**3

        self._table(dict(H0=0.1), kind="formula", phi=producer)
        table = ExternalHMF.from_npz(self.path)

        def forward(x):
            return table.evaluate(self.fid | dict(H0=x[0]), z=self.z, mass=self.mass)[
                "dndlnM"
            ].ravel()

        derivative = numerical_jacobian(forward, [90.0], [0.1])[:, 0]
        np.testing.assert_allclose(derivative, -forward([90.0]) / 90, rtol=1e-10)

    def test_changed_step_and_nuisance_only_reuse(self):
        self._table()
        table = ExternalHMF.from_npz(self.path)

        def forward(x):
            return table.evaluate(self.fid | dict(Omega_m=x[0]), z=self.z, mass=self.mass)[
                "dndlnM"
            ].ravel()

        with self.assertRaisesRegex(ValueError, "missing"):
            numerical_jacobian(forward, [0.31], [0.001])
        table.evaluate(self.fid | dict(lnA=3.1, B=0.7, scatter=0.3), z=self.z, mass=self.mass)
        with self.assertRaisesRegex(ValueError, "coincide"):
            write_hmf_request(self.request, self.fid, dict(H0=1e-20), z=self.z, mass=self.mass)
        with self.assertRaisesRegex(ValueError, "tail"):
            write_hmf_request(
                self.request,
                self.fid | dict(tail_slope=0.0),
                dict(tail_slope=0.01),
                z=self.z,
                mass=self.mass,
            )

    def test_close_stencil_points_are_not_merged(self):
        step = 2 * np.spacing(self.fid["H0"])
        self._table(dict(H0=step))
        table = ExternalHMF.from_npz(self.path)
        self.assertEqual(len(table.cosmologies), 5)
        for row in table.cosmologies:
            p = dict(zip(table.parameter_names, row, strict=True))
            table.evaluate(p, z=self.z, mass=self.mass)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            table.evaluate(self.fid | dict(H0=np.nextafter(90.0, 91.0)), z=self.z, mass=self.mass)

    def test_extreme_finite_value_does_not_allow_nearest_row_matching(self):
        self.fid["ns"] = np.finfo(float).max
        self._table()
        table = ExternalHMF.from_npz(self.path)
        table.evaluate(self.fid, z=self.z, mass=self.mass)
        with self.assertRaisesRegex(ValueError, "missing"):
            table.evaluate(self.fid | dict(ns=0.9665), z=self.z, mass=self.mass)
