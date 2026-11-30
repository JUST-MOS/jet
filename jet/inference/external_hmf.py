"""Array-only HMF requests and exact-node external forecast tables."""

import hashlib
import json

import numpy as np

from .fisher import _difference_stencils

_COSMO_NAMES = {"Omegab", "Omegacb", "Omega_m", "H0", "ns", "As", "sigma8", "w0", "wa", "mnu"}
_TAIL_NAMES = {"tail_ln_amplitude", "tail_slope"}


def _coordinates(parameters):
    """Validate complete target coordinates without an emulator conversion."""
    values = {k: float(v) for k, v in parameters.items() if k in _COSMO_NAMES}
    for a, b in [("Omegacb", "Omega_m"), ("As", "sigma8")]:
        if (a in values) == (b in values):
            raise ValueError(f"provide exactly one of {a} and {b}")
    density = "Omega_m" if "Omega_m" in values else "Omegacb"
    amplitude = "sigma8" if "sigma8" in values else "As"
    names = ("Omegab", density, "H0", "ns", amplitude, "w0", "wa", "mnu")
    if set(values) != set(names) or not all(np.isfinite(v) for v in values.values()):
        raise ValueError("a complete finite eight-coordinate cosmology is required")
    if values["H0"] <= 0 or values["mnu"] < 0 or values["Omegab"] < 0:
        raise ValueError("invalid background cosmology")
    if values[amplitude] <= 0 or values["ns"] <= 0:
        raise ValueError("positive amplitude and spectral index required")
    cb = values[density]
    if density == "Omega_m":
        cb -= values["mnu"] / (93.14 * (values["H0"] / 100) ** 2)
    if cb <= values["Omegab"]:
        raise ValueError("cold matter must exceed the baryon density")
    return names, np.array([values[name] for name in names])


def _axis(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or a.ndim != 1 or not a.size:
        raise ValueError(f"{name} must be a nonempty numeric vector")
    a = np.array(a, dtype=float, copy=True)
    if not np.isfinite(a).all() or np.any(np.diff(a) <= 0):
        raise ValueError(f"{name} must be finite and strictly increasing")
    if np.any(a < 0) or (name == "mass" and np.any(a == 0)):
        raise ValueError(f"invalid {name} nodes")
    return a


def _digest(names, cosmologies, z, mass):
    h = hashlib.sha256(json.dumps([1, list(names)], separators=(",", ":")).encode())
    for a in [cosmologies, z, mass]:
        a = np.asarray(a, dtype="<f8", order="C")
        h.update(json.dumps(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _roundtrip_equal(a, b):
    """Allow a few ULPs, never a finite-width nearest-neighbour match."""
    a, b = np.asarray(a), np.asarray(b)
    with np.errstate(over="ignore", invalid="ignore"):
        tolerance = 4 * np.maximum(np.spacing(np.abs(a)), np.spacing(np.abs(b)))
        return (a == b) | (np.isfinite(tolerance) & (np.abs(a - b) <= tolerance))


def write_hmf_request(path, fiducial, steps, *, z, mass, bounds=None):
    """Write all target cosmologies used by the forecast's five-point stencil.

    Parameters
    ----------
    path : path-like
        Destination NPZ; only numeric and Unicode arrays are written.
    fiducial, steps : mapping
        Full cosmology plus nuisance parameters, and free-parameter steps.
        Preserve either Omega_m/sigma8 or Omegacb/As coordinates.
    z, mass : array-like
        Exact integration nodes; mass is M200m in Msun/h.
    bounds : array-like, optional
        Bounds in the iteration order of steps, as in numerical_jacobian.

    Returns
    -------
    str
        Content-based request identifier, independent of pure MOR variations.
    """
    z, mass = _axis(z, "z"), _axis(mass, "mass")
    if not steps or any(k not in fiducial for k in steps):
        raise ValueError("free parameters must occur in the fiducial")
    if _TAIL_NAMES & set(steps) or any(fiducial.get(k, 0) != 0 for k in _TAIL_NAMES):
        raise ValueError("external HMF does not support tail nuisances")
    names, row = _coordinates(fiducial)
    rows = [row]
    point, sizes, stencils = _difference_stencils(
        [fiducial[k] for k in steps], list(steps.values()), bounds
    )
    for i, (name, size, (offsets, _)) in enumerate(zip(steps, sizes, stencils, strict=True)):
        if name not in _COSMO_NAMES:
            continue
        for offset in offsets:
            p = dict(fiducial)
            p[name] = point[i] + offset * size
            _, row = _coordinates(p)
            if not any(np.array_equal(row, previous) for previous in rows):
                rows.append(row)
    rows = np.array(rows)
    request_id = _digest(names, rows, z, mass)
    metadata = dict(
        kind="hmf_request",
        amplitude="total_matter_sigma8_at_z0" if "sigma8" in names else "primordial_As",
        density="Omega_m_includes_massive_neutrinos"
        if "Omega_m" in names
        else "Omegacb_baryons_plus_CDM",
        fiducial_sample_id=0,
        free_parameter_names=list(steps),
        stencil="five_point",
    )
    with open(path, "wb") as stream:
        np.savez(
            stream,
            schema_version=1,
            request_id=request_id,
            parameter_names=np.array(names),
            cosmologies=rows,
            sample_id=np.arange(len(rows)),
            z=z,
            mass=mass,
            metadata_json=json.dumps(metadata, allow_nan=False),
        )
    return request_id


def _text(a, name):
    if a.shape != () or a.dtype.kind != "U" or not str(a):
        raise ValueError(f"{name} must be a nonempty Unicode scalar")
    return str(a)


def _array(a, name, shape, *, boolean=False):
    if a.shape != shape or (a.dtype.kind != "b" if boolean else a.dtype.kind not in "fiu"):
        raise ValueError(f"invalid {name} shape or dtype")
    a = np.array(a, dtype=bool if boolean else float, copy=True)
    if not boolean and (not np.isfinite(a).all() or np.any(a < 0)):
        raise ValueError(f"{name} must be finite and nonnegative")
    return a


class ExternalHMF:
    """HMF lookup on requested cosmologies and nodes, without interpolation.

    Use :meth:`from_npz` to validate a producer's completed schema-v1 table.
    Units and provenance are explicit in metadata; no unit guessing occurs.
    """

    @classmethod
    def from_npz(cls, path):
        """Load and validate a completed external HMF without pickle.

        Returns
        -------
        ExternalHMF
            Read-only arrays and JSON provenance for exact-node evaluation.
        """
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        required = {
            "schema_version",
            "request_id",
            "parameter_names",
            "cosmologies",
            "sample_id",
            "z",
            "mass",
            "dndlnM",
            "metadata_json",
        }
        if required - set(arrays):
            raise ValueError(f"missing external HMF fields: {required - set(arrays)}")
        version = arrays["schema_version"]
        if version.shape != () or version.dtype.kind not in "iu" or int(version) != 1:
            raise ValueError("unsupported external HMF schema")
        self = cls.__new__(cls)
        self.z, self.mass = _axis(arrays["z"], "z"), _axis(arrays["mass"], "mass")
        names = arrays["parameter_names"]
        if names.ndim != 1 or names.dtype.kind != "U" or len(set(names)) != len(names):
            raise ValueError("parameter_names must be unique Unicode names")
        self.parameter_names = tuple(names.tolist())
        rows = np.asarray(arrays["cosmologies"])
        if (
            rows.ndim != 2
            or not rows.shape[0]
            or rows.shape[1] != len(names)
            or rows.dtype.kind not in "fiu"
        ):
            raise ValueError("invalid cosmology matrix")
        self.cosmologies = np.array(rows, dtype=float, copy=True)
        for row in self.cosmologies:
            actual_names, _ = _coordinates(dict(zip(names, row, strict=True)))
            if actual_names != self.parameter_names:
                raise ValueError("unsupported cosmology coordinates or order")
        n = len(rows)
        if np.unique(self.cosmologies, axis=0).shape[0] != n:
            raise ValueError("duplicate cosmology rows")
        ids = arrays["sample_id"]
        if (
            ids.shape != (n,)
            or ids.dtype.kind not in "iu"
            or not np.array_equal(np.sort(ids), np.arange(n))
        ):
            raise ValueError("sample_id must be a permutation of request row identifiers")
        self.sample_id = np.array(ids, copy=True)
        self.request_id = _text(arrays["request_id"], "request_id")
        if self.request_id != _digest(names, self.cosmologies[np.argsort(ids)], self.z, self.mass):
            raise ValueError("request_id does not match coordinates and nodes")
        self.metadata_json = _text(arrays["metadata_json"], "metadata_json")

        def invalid_constant(value):
            raise ValueError(f"invalid JSON numeric constant: {value}")

        meta = json.loads(self.metadata_json, parse_constant=invalid_constant)
        self._validate_metadata(meta, n)
        self.native_parameter_names = tuple(meta["native_parameter_names"])
        self.native_cosmologies = np.array(meta["native_cosmologies"], float)
        self.model_kind = meta["model_kind"]
        shape = (n, len(self.z), len(self.mass))
        self.dndlnM = _array(arrays["dndlnM"], "dndlnM", shape)
        extra = {
            "formula_weight",
            "formula_component",
            "emulator_valid",
            "formula_extrapolation_mask",
        }
        needed = (
            extra
            if self.model_kind == "hybrid"
            else (
                {"emulator_valid"}
                if self.model_kind == "emulator"
                else {"formula_extrapolation_mask"}
            )
        )
        if needed - set(arrays):
            raise ValueError(f"missing component fields: {needed - set(arrays)}")
        default_weight = 0.0 if self.model_kind == "emulator" else 1.0
        self.formula_weight = _array(
            arrays.get("formula_weight", np.full(shape[1:], default_weight)),
            "formula_weight",
            shape[1:],
        )
        if np.any(self.formula_weight > 1):
            raise ValueError("formula_weight must lie in [0,1]")
        self.formula_component = _array(
            arrays.get("formula_component", self.dndlnM * default_weight),
            "formula_component",
            shape,
        )
        self.emulator_valid = _array(
            arrays.get("emulator_valid", np.zeros(shape, bool)),
            "emulator_valid",
            shape,
            boolean=True,
        )
        self.formula_extrapolation_mask = _array(
            arrays.get("formula_extrapolation_mask", np.zeros(shape, bool)),
            "formula_extrapolation_mask",
            shape,
            boolean=True,
        )
        w = self.formula_weight
        tolerance = 32 * np.finfo(float).eps * np.maximum(self.dndlnM, self.formula_component)
        if np.any(self.formula_component > self.dndlnM + tolerance):
            raise ValueError("formula_component exceeds the total HMF")
        if np.any(self.formula_component[:, w == 0] != 0) or np.any(
            abs(self.formula_component[:, w == 1] - self.dndlnM[:, w == 1]) > tolerance[:, w == 1]
        ):
            raise ValueError("formula_component inconsistent with pure-component weights")
        if self.model_kind == "hybrid":
            if not np.all(np.any(w < 1, axis=1)) or not np.all(self.emulator_valid[:, w < 1]):
                raise ValueError("hybrid requires a common valid emulator region at each redshift")
        elif self.model_kind == "formula" and np.any(w != 1):
            raise ValueError("formula-only tables require unit formula weights")
        elif self.model_kind == "emulator" and (np.any(w != 0) or not self.emulator_valid.all()):
            raise ValueError("emulator-only tables require complete validated coverage")
        if "mnu" in self.native_parameter_names:
            actual = self.native_cosmologies[:, self.native_parameter_names.index("mnu")]
            reference = self.cosmologies[:, self.parameter_names.index("mnu")]
            if not np.all(_roundtrip_equal(actual, reference)) and not meta["approximations"]:
                raise ValueError(
                    "reference/native neutrino mismatch must be declared in approximations"
                )
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        return self

    @staticmethod
    def _validate_metadata(meta, n):
        if not isinstance(meta, dict):
            raise ValueError("metadata_json must contain an object")
        text = [
            "source",
            "version",
            "model_kind",
            "mass_definition",
            "density_convention",
            "matter_field",
            "halo_finder",
            "particle_treatment",
            "subhalo_treatment",
            "amplitude_method",
            "weights_or_coefficients",
        ]
        if any(not isinstance(meta.get(k), str) or not meta[k].strip() for k in text):
            raise ValueError("missing model, units or provenance metadata")
        if meta["model_kind"] not in ["hybrid", "formula", "emulator"]:
            raise ValueError("unknown external HMF model_kind")
        if (
            meta.get("units") != dict(mass="Msun/h", dndlnM="(h/Mpc)^3")
            or meta["mass_definition"] != "200m"
            or meta["density_convention"] != "comoving"
        ):
            raise ValueError("external tables must use comoving dn/dlnM in JET M200m units")
        if any(
            not isinstance(meta.get(k), dict) or not meta[k] for k in ["validity", "completion"]
        ):
            raise ValueError("explicit validity and completion declarations required")
        names = meta.get("native_parameter_names")
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(k, str) or not k for k in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("native_parameter_names must declare unique coordinates")
        native = np.asarray(meta.get("native_cosmologies"))
        if (
            native.shape != (n, len(names))
            or native.dtype.kind not in "fiu"
            or not np.isfinite(native).all()
        ):
            raise ValueError("native_cosmologies must declare every actual producer input row")
        if not isinstance(meta.get("approximations"), list) or any(
            not isinstance(k, str) or not k.strip() for k in meta["approximations"]
        ):
            raise ValueError("approximations must be an explicit list of descriptions")

    def match_axes(self, z, mass):
        """Reject changed quadrature nodes rather than interpolate the table."""
        for name, supplied, original in [("z", z, self.z), ("mass", mass, self.mass)]:
            supplied = _axis(supplied, name)
            if supplied.shape != original.shape or not np.all(_roundtrip_equal(supplied, original)):
                raise ValueError(f"external HMF {name} nodes differ from the request")

    def evaluate(self, parameters, *, z, mass):
        """Return the exact requested cosmology and its actual components.

        Returns
        -------
        dict
            HMF arrays and source diagnostics; no target or native conversion.
        """
        self.match_axes(z, mass)
        names, row = _coordinates(parameters)
        if names != self.parameter_names:
            raise ValueError("external HMF cosmological coordinate names differ")
        exact = np.flatnonzero(np.all(self.cosmologies == row, axis=1))
        matches = (
            exact
            if exact.size
            else np.flatnonzero(np.all(_roundtrip_equal(self.cosmologies, row), axis=1))
        )
        if len(matches) != 1:
            raise ValueError("external HMF cosmology missing or ambiguous; export this stencil")
        i = int(matches[0])
        return dict(
            dndlnM=self.dndlnM[i],
            formula_component=self.formula_component[i],
            formula_weight=self.formula_weight,
            fallback_mask=self.formula_weight == 1,
            emulator_valid=self.emulator_valid[i],
            formula_extrapolation_mask=self.formula_extrapolation_mask[i],
            sample_id=int(self.sample_id[i]),
            native_cosmology=self.native_cosmologies[i],
        )
