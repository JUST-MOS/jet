"""Legacy density-axis metadata upgrades without changing emulator predictions."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from jet.cosmology import Cosmology, cosmo_parameter_spec
from jet.derived import Sigma8FromAs
from jet.emulator import Emulator
from jet.emulator.backends import get_backend
from jet.spec import DataVectorSpec, Param, ParameterSpec

try:
    import sklearn  # noqa: F401

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn is required to build a legacy fixture")
class TestCosmologyAxisMigration(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "legacy.npz"
        self.spec = cosmo_parameter_spec()
        data = self.spec.to_dict()
        data["params"][1]["name"] = "Omegam"
        self.legacy = ParameterSpec.from_dict(data)
        fraction = np.random.default_rng(42).uniform(0.2, 0.8, (16, 8))
        bounds = self.spec.bounds_array()
        self.x = bounds[:, 0] + fraction * (bounds[:, 1] - bounds[:, 0])
        y = np.column_stack([fraction.sum(axis=1), fraction[:, 1] ** 2 + fraction[:, 4]])
        self.model = Emulator(
            self.legacy,
            DataVectorSpec("legacy_fixture", n_bins=2),
            backend=get_backend("gp", optimizer=None),
        ).fit(self.x, y)
        self.model.save(self.path)

    def tearDown(self):
        self.directory.cleanup()

    def _rewrite_manifest(self, update):
        with np.load(self.path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        manifest = json.loads(str(arrays["manifest"]))
        update(manifest)
        arrays["manifest"] = np.asarray(json.dumps(manifest))
        np.savez_compressed(self.path, **arrays)

    def test_upgrade_preserves_predictions_file_and_canonical_verification(self):
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        restored = Emulator.load(self.path, x_spec=self.spec)
        self.assertEqual(restored.x_spec.names, self.spec.names)
        self.assertEqual(restored.manifest["source_x_spec_hash"], self.legacy.hash())
        self.assertEqual(restored.manifest["x_spec_hash"], self.spec.hash())
        self.assertEqual(restored.manifest["x_spec"], self.spec.to_dict())
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), digest)
        np.testing.assert_allclose(
            restored.predict(self.x[:3], return_std=False),
            self.model.predict(self.x[:3], return_std=False),
            rtol=1e-12,
            atol=1e-12,
        )
        canonical_path = Path(self.directory.name) / "canonical.npz"
        restored.save(canonical_path)
        with np.load(canonical_path, allow_pickle=False) as archive:
            saved = json.loads(str(archive["manifest"]))
        self.assertEqual(saved["x_spec"]["params"][1]["name"], "Omegacb")
        self.assertNotIn("source_x_spec_hash", saved)
        Emulator.load(canonical_path, x_spec=self.spec)

    def test_inconsistent_legacy_hash_is_rejected(self):
        def tamper(manifest):
            manifest["x_spec"]["params"][1]["bounds"][0] -= 0.01

        self._rewrite_manifest(tamper)
        with self.assertRaisesRegex(ValueError, "legacy.*hash"):
            Emulator.load(self.path)

    def test_derived_frame_is_rebuilt_after_axis_upgrade(self):
        def add_frame(manifest):
            manifest["x_spec"]["derived"] = [Sigma8FromAs().to_dict()]

        self._rewrite_manifest(add_frame)
        restored = Emulator.load(self.path, x_spec=self.spec)
        frame = restored.x_spec.frame("sigma8")
        self.assertEqual(frame.names[1], "Omegacb")
        self.assertEqual(frame.names[4], "sigma8")

    def test_custom_parameter_layout_is_not_guessed(self):
        custom = ParameterSpec([Param("Omegam", bounds=(0.0, 1.0))])
        x = np.linspace(0.1, 0.9, 12)[:, None]
        model = Emulator(
            custom, DataVectorSpec("custom", n_bins=1), backend=get_backend("gp", optimizer=None)
        ).fit(x, x * x)
        path = Path(self.directory.name) / "custom.npz"
        model.save(path)
        restored = Emulator.load(path, x_spec=custom)
        self.assertEqual(restored.x_spec.names, ("Omegam",))
        self.assertNotIn("source_x_spec_hash", restored.manifest)

    def test_public_background_and_axes_use_only_the_cb_name(self):
        self.assertIn("Omegacb", self.spec.names)
        self.assertNotIn("Omegam", self.spec.names)
        cosmology = Cosmology(Omegab=0.049, Omegacb=0.31, H0=67.66, mnu=0.06)
        self.assertEqual(cosmology.Omegacb, 0.31)
        self.assertFalse(hasattr(cosmology, "Omegam"))
        self.assertAlmostEqual(cosmology.OmegaM, cosmology.Omegacb + cosmology.Omeganu)
