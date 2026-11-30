"""Parameter and observational inputs for cluster forecasts."""

import json
from collections.abc import Mapping

import numpy as np

from jet.cosmology import cosmo_parameter_spec
from jet.derived import Sigma8FromAs
from jet.spec import ParameterSpec

from .external_hmf import _COSMO_NAMES, ExternalHMF, _coordinates


def cosmology_vector(parameters: Mapping[str, float], *, spectral_equivalence=False) -> np.ndarray:
    """Convert a complete named cosmology to the native eight emulator axes.

    Parameters
    ----------
    parameters : mapping
        Native names, allowing sigma8 instead of As and Omega_m (total matter)
        instead of Omegacb (cold matter plus baryons).
    spectral_equivalence : bool, optional
        Permit out-of-box w0/wa and CAMB-backed sigma8 conversion. The
        returned vector is the target; auxiliary mapping occurs downstream.

    Returns
    -------
    ndarray
        Shape (1, 8). With spectral_equivalence=True only dark-energy axes
        may leave the box; sigma8 conversion then permits CAMB fallback.
    """
    spec = cosmo_parameter_spec()
    values = dict(parameters)
    for native, alternate in (("As", "sigma8"), ("Omegacb", "Omega_m")):
        if (native in values) == (alternate in values):
            raise ValueError(f"provide exactly one of {native} and {alternate}")
    amplitude = "sigma8" if "sigma8" in values else "As"
    density = "Omega_m" if "Omega_m" in values else "Omegacb"
    required = set(spec.names) - {"As", "Omegacb"} | {amplitude, density}
    if set(values) != required:
        raise ValueError(f"missing {required - set(values)}; unknown {set(values) - required}")
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("cosmology must be finite")
    if values["H0"] <= 0:
        raise ValueError("H0 must be positive")
    if density == "Omega_m":
        values["Omegacb"] = values.pop("Omega_m") - values["mnu"] / (
            93.14 * (values["H0"] / 100) ** 2
        )
    if values["Omegab"] >= values["Omegacb"]:
        raise ValueError("Omegab must be smaller than cold-matter Omegacb")
    row = np.array([[values[amplitude if name == "As" else name] for name in spec.names]])
    if spectral_equivalence:
        from jet.equivalence import EquivalentCosmology

        return EquivalentCosmology(row, use_sigma8=amplitude == "sigma8").theta_as[None, :]
    if amplitude == "sigma8":
        frame = ParameterSpec(list(spec), derived=[Sigma8FromAs()]).frame("sigma8")
        row = frame.to_base(row)
    spec.require_within_bounds(row)
    return row


def fumagalli2024_inputs() -> dict:
    """Return independent copies of the F24/C19 observational example inputs.

    Returns
    -------
    dict
        Bins, approximate area, and the complete natural-log mass covariance.
        The covariance already includes the shared calibration systematic.
    """
    stat = np.array([0.024, 0.030, 0.033, 0.036, 0.029])
    systematic = np.array([0.026, 0.024, 0.026, 0.028, 0.036])
    return {
        "area_deg2": 10000.0,
        "z_edges": np.array([0.1, 0.3]),
        "richness_edges": np.array([20, 27.9, 37.6, 50.3, 69.3, 140]),
        "photoz_sigma_over_one_plus_z": 0.01,
        "reference_counts": np.array([3604, 1740, 942, 461, 217]),
        "reference_log10_mass": np.array([14.111, 14.263, 14.380, 14.609, 14.928]),
        "mass_stat_dex": stat,
        "mass_systematic_dex": systematic,
        "mass_covariance_ln": np.log(10.0) ** 2
        * (np.diag(stat**2) + np.outer(systematic, systematic)),
        "mass_geometry_slope_ln": np.log(10.0) * np.array([-0.65, -0.66, -0.68, -0.77, -0.65]),
        "mass_geometry_reference_Omega_m": 0.3,
        "mass_geometry_coordinate": "Omega_m",
        "mass_geometry_calibration_range": np.array([0.24, 0.36]),
        "wl_model": "idealized_compressed_mean_mass_Omega_m_response_only",
        "ssc_targets": "counts",
        "scientific_validation": "synthetic_MOR_hybrid_tail_sensitivity_benchmark",
        "sources": ["https://arxiv.org/abs/2310.09146", "https://doi.org/10.1093/mnras/stz1949"],
    }


def integrate_cluster_moments(density, selection, mass, logmass_weights, volume_weights, bias=None):
    """Integrate counts, arithmetic masses and optional density responses.

    Parameters
    ----------
    density : ndarray
        Positive dn/dlnM, shape (n_z, n_mass), in (h/Mpc)^3.
    selection : ndarray
        Bin probabilities, shape (n_bins, n_z, n_mass).
    mass, logmass_weights : ndarray
        Mass in Msun/h and positive dlnM quadrature weights.
    volume_weights : ndarray
        Positive survey dV quadrature weights in (Mpc/h)^3, including area.
    bias : ndarray, optional
        Differential cb halo bias on the same density grid.

    Returns
    -------
    dict
        Counts, arithmetic masses and the mixed linear/log data vector.
        Responses, when requested, include volume quadrature weights.
    """
    phi, q, m, wm, vz = map(np.asarray, (density, selection, mass, logmass_weights, volume_weights))
    if m.ndim != 1 or wm.shape != m.shape or vz.ndim != 1:
        raise ValueError("invalid quadrature axes")
    if phi.shape != (vz.size, m.size) or q.ndim != 3 or q.shape[1:] != phi.shape:
        raise ValueError("invalid density or selection shape")
    if not all(np.isfinite(a).all() for a in (phi, q, m, wm, vz)):
        raise ValueError("finite input required")
    if np.any(phi < 0) or np.any(q < 0) or np.any(q > 1):
        raise ValueError("negative density or invalid selection probability")
    if any(np.any(a <= 0) for a in (m, wm, vz)) or np.any(np.diff(m) <= 0):
        raise ValueError("positive quadrature weights and increasing masses required")
    kernel = q * phi[None, :, :] * wm[None, None, :] * vz[None, :, None]
    counts = kernel.sum(axis=(1, 2))
    if np.any(counts <= 0):
        raise ValueError("empty selected bin: explicitly revise the fixed data mask")
    total_mass = (kernel * m).sum(axis=(1, 2))
    mean_mass = total_mass / counts
    result = dict(counts=counts, mean_mass=mean_mass, data=np.r_[counts, np.log(mean_mass / 1e14)])
    if bias is not None:
        b = np.asarray(bias)
        if b.shape != phi.shape or not np.isfinite(b).all():
            raise ValueError("invalid bias grid")
        rn = (kernel * b).sum(axis=2)
        rh = (kernel * b * m).sum(axis=2)
        result["count_response_weighted"] = rn
        result["logmass_response_weighted"] = rh / total_mass[:, None] - rn / counts[:, None]
    return result


def lognormal_selection(
    mass,
    z,
    z_edges,
    richness_edges,
    ln_amplitude,
    slope,
    evolution=0.0,
    scatter=0.25,
    pivot_mass=1e14,
    pivot_z=0.2,
    photoz_scatter=0.01,
):
    """Return bin probabilities with Gaussian photo-z and lognormal richness.

    Returns
    -------
    ndarray
        Shape (n_z_bins*n_richness_bins, n_z, n_mass), redshift bin outermost.
    """
    from scipy.special import log_ndtr

    m, z, ze, re = map(lambda a: np.asarray(a, float), (mass, z, z_edges, richness_edges))
    if any(a.ndim != 1 or not np.isfinite(a).all() for a in (m, z, ze, re)):
        raise ValueError("finite one-dimensional axes required")
    if ze.size < 2 or re.size < 2 or np.any(np.diff(ze) <= 0) or np.any(np.diff(re) <= 0):
        raise ValueError("bin edges must increase")
    if np.any(m <= 0) or np.any(z < 0) or np.any(ze < 0) or np.any(re <= 0):
        raise ValueError("invalid mass, redshift or richness")
    if not np.isfinite(
        [ln_amplitude, slope, evolution, scatter, pivot_mass, pivot_z, photoz_scatter]
    ).all():
        raise ValueError("finite model parameters required")
    if scatter < 0 or photoz_scatter < 0 or pivot_mass <= 0 or pivot_z < 0:
        raise ValueError("non-negative scatter and valid pivots required")

    def normal_interval(low, high):
        # Reflect positive tails to avoid subtracting probabilities near one.
        reflect = low > 0
        a = np.where(reflect, -high, low)
        b = np.where(reflect, -low, high)
        la, lb = log_ndtr(a), log_ndtr(b)
        return np.exp(lb) * (-np.expm1(la - lb))

    mu = ln_amplitude + slope * np.log(m[None, :] / pivot_mass)
    mu = mu + evolution * np.log((1 + z[:, None]) / (1 + pivot_z))
    if scatter == 0:
        qr = ((mu >= np.log(re[:-1, None, None])) & (mu < np.log(re[1:, None, None]))).astype(float)
    else:
        qr = normal_interval(
            (np.log(re[:-1, None, None]) - mu) / scatter,
            (np.log(re[1:, None, None]) - mu) / scatter,
        )
    if photoz_scatter == 0:
        qz = ((z[None, :] >= ze[:-1, None]) & (z[None, :] < ze[1:, None])).astype(float)
    else:
        width = photoz_scatter * (1 + z)
        qz = normal_interval((ze[:-1, None] - z) / width, (ze[1:, None] - z) / width)
    return (qz[:, None, :, None] * qr[None, :, :, :]).reshape(-1, z.size, m.size)


def builtin_hmf_mass_support(redshifts):
    """Return conservative ratio-knot support for the bundled HMF.

    Parameters
    ----------
    redshifts : array-like
        Every true-redshift quadrature node, including photo-z leakage.

    Returns
    -------
    tuple
        Common lower and upper mass knots in Msun/h. This is a necessary
        support check, not a validation of the HMF interpolation accuracy.
    """
    from jet.emulator.hmf import mass_edges, mass_slices, z_grid

    z = np.atleast_1d(np.asarray(redshifts, float))
    grid = np.asarray(z_grid())
    if z.ndim != 1 or not z.size or not np.isfinite(z).all():
        raise ValueError("finite nonempty redshift vector required")
    if np.any(z < grid[0]) or np.any(z > grid[-1]):
        raise ValueError("redshift outside HMF training knots")
    edges, slices = mass_edges(), mass_slices()
    used = set()
    for value in z:
        right = int(np.searchsorted(grid, value))
        if right < grid.size and grid[right] == value:
            used.add(right)
        else:
            used.update((right - 1, right))
    lower = max(edges[slices[i, 0]] for i in used)
    upper = min(edges[slices[i, 1] - 1] for i in used)
    return float(lower), float(upper)


def forecast_hmf(
    theta,
    redshifts,
    masses,
    hmf=None,
    *,
    transition_dex=0.1,
    safe_mass_upper=None,
    hmf_model="hybrid",
):
    """Blend emulation into revised Castro23 within common high-mass support.

    Parameters
    ----------
    theta : array-like
        One native eight-parameter cosmology, inside the emulator box.
    redshifts, masses : array-like
        Increasing integration axes; masses in Msun/h.
    hmf : HMFEmulator, optional
        Bundled HMF instance. Alternate training layouts are not supported.
    transition_dex : float
        Positive log10 mass width, entirely inside the common support.
    safe_mass_upper : float, optional
        Fixed upper boundary shared by all derivative evaluations. Must not
        exceed common training support for the supplied redshift nodes.
    hmf_model : {"hybrid", "castro23"}, optional
        Default hybrid blends emulation into the revised formula. Castro23
        uses the same recalibrated formula at every mass, without an HMF GP.
        The reference tail-perturbation threshold is retained in both modes.

    Returns
    -------
    dict
        Differential HMF, revised-formula fallback mask, and per-z mass
        supports. Fallback is explicit and does not assert tail accuracy.
    """
    from jet.emulator.hmf import HMFEmulator, castro23_dndlnM

    if hmf_model not in ("hybrid", "castro23"):
        raise ValueError("hmf_model must be hybrid or castro23")
    native = np.atleast_2d(np.asarray(theta, float))
    if native.shape != (1, 8) or not np.isfinite(native).all():
        raise ValueError("one finite native cosmology required")
    cosmo_parameter_spec().require_within_bounds(native)
    z, m = np.atleast_1d(np.asarray(redshifts, float)), np.atleast_1d(np.asarray(masses, float))
    if any(a.ndim != 1 or not a.size or not np.isfinite(a).all() for a in (z, m)):
        raise ValueError("finite nonempty axes required")
    if np.any(np.diff(z) <= 0) or np.any(np.diff(m) <= 0) or np.any(m <= 0):
        raise ValueError("increasing axes and positive masses required")
    supports = np.array([builtin_hmf_mass_support([value]) for value in z])
    lower, upper = float(supports[:, 0].max()), float(supports[:, 1].min())
    if safe_mass_upper is not None:
        boundary = float(safe_mass_upper)
        if not np.isfinite(boundary) or not lower < boundary <= upper:
            raise ValueError("fixed transition boundary must lie inside common support")
        upper = boundary
    if not np.isfinite(transition_dex) or transition_dex <= 0:
        raise ValueError("transition width must be positive and finite")
    transition_lower = upper * 10.0 ** (-transition_dex)
    if transition_lower < lower:
        raise ValueError("transition band leaves common mass support")
    x = np.clip(np.log10(m / transition_lower) / transition_dex, 0.0, 1.0)
    formula_weight = x**3 * (10.0 + x * (-15.0 + 6.0 * x))
    formula_weight[m >= upper] = 1.0
    formula_weight[m < lower] = 1.0
    if hmf_model == "castro23":
        formula_weight[:] = 1.0
    formula = np.asarray(castro23_dndlnM(native, z=z, M=m))[0]
    values = formula.copy()
    mi = np.flatnonzero(formula_weight < 1.0)
    if mi.size:
        emulator = HMFEmulator.load() if hmf is None else hmf
        emulated = emulator.dndlnM(native, z=z, M=m[mi])[0]
        values[:, mi] = (1.0 - formula_weight[mi]) * emulated + formula_weight[mi] * values[:, mi]
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("HMF must be finite and non-negative")
    return {
        "dndlnM": values,
        "formula_component": formula * formula_weight,
        "tail_component": formula * formula_weight * (m >= transition_lower),
        "fallback_mask": np.broadcast_to(formula_weight == 1.0, values.shape).copy(),
        "formula_weight": np.broadcast_to(formula_weight, values.shape).copy(),
        "transition_bounds": np.array([transition_lower, upper]),
        "transition_dex": float(transition_dex),
        "mass_support": supports,
        "fallback_model": "revised_Castro23_RockstarM200m",
        "hmf_model": hmf_model,
    }


class ClusterForecast:
    """Forward model on fixed quadrature nodes, with replaceable selection.

    Parameters
    ----------
    inputs : mapping
        Survey area, bin edges, mass_covariance_ln and optional mass response.
    z, z_weights, mass, logmass_weights : array-like
        Fixed integration nodes and positive dz/dlnM quadrature weights.
    selection : callable, optional
        Function (mass, z, parameters) returning (n_bins, n_z, n_mass).
    transition_dex : float
        Width of the revised-Castro23 high-mass transition.
    spectral_equivalence : bool, optional
        Map halo statistics and SSC power to per-redshift auxiliary cosmologies.
        Target cosmology still supplies distances, volume and WL density response.
        Every derivative evaluation recomputes the mapping. Default is false.
    hmf : ExternalHMF, optional
        Completed target-cosmology table. No spectral mapping or SSC is applied.
        Cannot be combined with an explicit hmf_model selection.
    hmf_model : {"hybrid", "castro23"}, optional
        HMF prediction mode, fixed for the lifetime of this forward model.
        Both modes retain the same analytic cb bias and SSC power treatment.
    """

    def __init__(
        self,
        inputs,
        z,
        z_weights,
        mass,
        logmass_weights,
        *,
        selection=None,
        transition_dex=0.1,
        spectral_equivalence=False,
        hmf_model=None,
        hmf=None,
    ):
        self.inputs = {
            k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v for k, v in inputs.items()
        }
        self.z, self.wz, self.mass, self.wm = (
            np.array(a, dtype=float, copy=True) for a in (z, z_weights, mass, logmass_weights)
        )
        self.area = float(inputs["area_deg2"]) * (np.pi / 180) ** 2
        if not 0 < self.area <= 4 * np.pi:
            raise ValueError("invalid survey area")
        for a in (self.z, self.wz, self.mass, self.wm):
            if a.ndim != 1 or not a.size or not np.isfinite(a).all():
                raise ValueError("finite quadrature vectors required")
        if self.z.shape != self.wz.shape or self.mass.shape != self.wm.shape:
            raise ValueError("quadrature shapes differ")
        if np.any(self.wz <= 0) or np.any(self.wm <= 0):
            raise ValueError("positive quadrature weights required")
        if hmf is not None:
            if not isinstance(hmf, ExternalHMF):
                raise TypeError("hmf must be an ExternalHMF table")
            if hmf_model is not None or spectral_equivalence:
                raise ValueError(
                    "external HMF cannot combine with hmf_model or spectral_equivalence"
                )
            hmf.match_axes(self.z, self.mass)
        self.hmf = hmf
        self.upper = builtin_hmf_mass_support(self.z)[1] if hmf is None else None
        self.transition_dex = transition_dex
        self.selection = selection
        self.spectral_equivalence = bool(spectral_equivalence)
        if hmf_model is None:
            hmf_model = "hybrid"
        if hmf_model not in ("hybrid", "castro23"):
            raise ValueError("hmf_model must be hybrid or castro23")
        self.hmf_model = hmf_model if hmf is None else "external"
        self._cache = {}
        self._target_cache = {}

    def predict(self, parameters, *, with_bias=False):
        """Return means and explicit fitting-formula contribution fractions."""
        from jet.cosmology import Cosmology

        external = getattr(self, "hmf", None)

        if external is not None:
            if with_bias:
                raise ValueError("external HMF does not supply SSC bias or power")
            if any(parameters.get(k, 0.0) != 0 for k in ("tail_ln_amplitude", "tail_slope")):
                raise ValueError("external HMF does not support tail nuisances")
            names = _COSMO_NAMES
            prediction = external.evaluate(parameters, z=self.z, mass=self.mass)
            coordinate_names, values = _coordinates(parameters)
            target = dict(zip(coordinate_names, values, strict=True))
            cb = target.get("Omegacb", target.get("Omega_m"))
            if "Omega_m" in target:
                cb -= target["mnu"] / (93.14 * (target["H0"] / 100) ** 2)
            key = ("external", prediction["sample_id"])
            if key not in self._cache:
                c = Cosmology(
                    Omegab=target["Omegab"],
                    Omegacb=cb,
                    H0=target["H0"],
                    w0=target["w0"],
                    wa=target["wa"],
                    mnu=target["mnu"],
                )
                if c.OmegaL < 0 or not np.isfinite(c.E(self.z)).all():
                    raise ValueError("external target requires a physical flat background")
                h = target["H0"] / 100
                chi = c.comoving_distance(self.z) * h
                volume = self.area * chi**2 * 299792.458 / (target["H0"] * c.E(self.z)) * h
                if len(self._cache) >= 32:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = (prediction, chi, volume)
            prediction, chi, volume = self._cache[key]
            total_density = cb + target["mnu"] / (93.14 * (target["H0"] / 100) ** 2)
        else:
            names = set(cosmo_parameter_spec().names) | {"sigma8", "Omega_m"}
            cosmo_inputs = {k: v for k, v in parameters.items() if k in names}
            target_key = (self.spectral_equivalence, tuple(sorted(cosmo_inputs.items())))
            if target_key not in self._target_cache:
                native = cosmology_vector(
                    cosmo_inputs, spectral_equivalence=self.spectral_equivalence
                )
                if len(self._target_cache) >= 32:
                    self._target_cache.pop(next(iter(self._target_cache)))
                self._target_cache[target_key] = native
            native = self._target_cache[target_key].copy()
            key = tuple(native[0])
            if key not in self._cache:
                row = native[0]
                c = Cosmology(
                    Omegab=row[0], Omegacb=row[1], H0=row[2], w0=row[5], wa=row[6], mnu=row[7]
                )
                h = row[2] / 100
                chi = c.comoving_distance(self.z) * h
                volume = self.area * chi**2 * 299792.458 / (row[2] * c.E(self.z)) * h
                if self.spectral_equivalence:
                    from jet.emulator.hmf import HMFEmulator
                    from jet.equivalence import EquivalentCosmology

                    equivalent = EquivalentCosmology(native, use_sigma8=False)
                    auxiliary = equivalent.theta(self.z)
                    cosmo_parameter_spec().require_within_bounds(auxiliary)
                    emulator = HMFEmulator.load() if self.hmf_model == "hybrid" else None
                    parts = [
                        forecast_hmf(
                            theta,
                            [zz],
                            self.mass,
                            hmf=emulator,
                            transition_dex=self.transition_dex,
                            safe_mass_upper=self.upper,
                            hmf_model=self.hmf_model,
                        )
                        for theta, zz in zip(auxiliary, self.z, strict=True)
                    ]
                    prediction = dict(parts[0])
                    for field in (
                        "dndlnM",
                        "formula_component",
                        "tail_component",
                        "fallback_mask",
                        "formula_weight",
                        "mass_support",
                    ):
                        prediction[field] = np.concatenate([part[field] for part in parts], axis=0)
                    prediction["auxiliary_cosmology"] = auxiliary
                else:
                    prediction = forecast_hmf(
                        native,
                        self.z,
                        self.mass,
                        transition_dex=self.transition_dex,
                        safe_mass_upper=self.upper,
                        hmf_model=self.hmf_model,
                    )
                if len(self._cache) >= (32 if self.spectral_equivalence else 16):
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = (prediction, chi, volume)
            prediction, chi, volume = self._cache[key]
        if self.selection is None:
            allowed = names | {
                "lnA",
                "B",
                "C",
                "scatter",
                "beta_WL",
                "tail_ln_amplitude",
                "tail_slope",
            }
            if set(parameters) - allowed:
                raise ValueError(f"unknown parameters: {set(parameters) - allowed}")
            q = lognormal_selection(
                self.mass,
                self.z,
                self.inputs["z_edges"],
                self.inputs["richness_edges"],
                parameters["lnA"],
                parameters["B"],
                evolution=parameters.get("C", 0.0),
                scatter=parameters["scatter"],
                photoz_scatter=self.inputs.get("photoz_sigma_over_one_plus_z", 0.01),
            )
        else:
            q = self.selection(self.mass, self.z, parameters)
        tail_parameters = np.array(
            [parameters.get("tail_ln_amplitude", 0.0), parameters.get("tail_slope", 0.0)]
        )
        if not np.isfinite(tail_parameters).all():
            raise ValueError("finite tail perturbation parameters required")
        if external is None:
            delta = tail_parameters[0] + tail_parameters[1] * np.log(self.mass / self.upper)
            with np.errstate(over="raise", invalid="raise"):
                tail_change = prediction["tail_component"] * np.expm1(delta)
        else:
            tail_change = np.zeros_like(prediction["dndlnM"])
        density = prediction["dndlnM"] + tail_change
        bias = None
        if with_bias:
            from jet.emulator.hmf import castro23_bias

            if self.spectral_equivalence:
                bias = np.concatenate(
                    [
                        castro23_bias(theta[None, :], z=[zz], M=self.mass)[0]
                        for theta, zz in zip(prediction["auxiliary_cosmology"], self.z, strict=True)
                    ]
                )
            else:
                bias = castro23_bias(native, z=self.z, M=self.mass)[0]
        out = integrate_cluster_moments(density, q, self.mass, self.wm, self.wz * volume, bias)
        counts = out["counts"]
        slope = np.asarray(self.inputs.get("mass_geometry_slope_ln", np.zeros(counts.size)))
        if external is None:
            total_density = native[0, 1] + native[0, 7] / (93.14 * (native[0, 2] / 100) ** 2)
        reference = self.inputs.get("mass_geometry_reference_Omega_m", 0.3)
        if slope.shape != counts.shape:
            raise ValueError("mass geometry response shape differs from data")
        out["data"][counts.size :] += parameters.get("beta_WL", 0.0) - slope * (
            total_density - reference
        )
        component = (
            q
            * density
            * prediction["formula_weight"]
            * self.wm[None, None, :]
            * (self.wz * volume)[None, :, None]
        )
        out["formula_count_fraction"] = component.sum(axis=(1, 2)) / counts
        out["formula_mass_fraction"] = (component * self.mass).sum(axis=(1, 2)) / (
            counts * out["mean_mass"]
        )
        kernel = q * self.wm[None, None, :] * (self.wz * volume)[None, :, None]
        formula = kernel * (prediction["formula_component"] + tail_change)
        out["actual_formula_count_fraction"] = formula.sum(axis=(1, 2)) / counts
        out["actual_formula_mass_fraction"] = (formula * self.mass).sum(axis=(1, 2)) / (
            counts * out["mean_mass"]
        )
        pure = kernel * density * prediction["fallback_mask"]
        out["pure_fallback_count_fraction"] = pure.sum(axis=(1, 2)) / counts
        out["mass_geometry_response"] = slope * (total_density - reference)
        out["chi"] = chi
        if external is None:
            out["native_cosmology"] = native
            if self.spectral_equivalence:
                out["auxiliary_cosmology"] = prediction["auxiliary_cosmology"].copy()
        else:
            out.update(
                hmf_request_id=external.request_id,
                hmf_metadata_json=external.metadata_json,
                hmf_sample_id=prediction["sample_id"],
                external_reference_parameter_names=np.array(coordinate_names),
                external_reference_cosmology=values,
                external_native_parameter_names=np.array(external.native_parameter_names),
                external_native_cosmology=prediction["native_cosmology"].copy(),
                formula_extrapolation_count_fraction=(
                    kernel
                    * prediction["formula_component"]
                    * prediction["formula_extrapolation_mask"]
                ).sum(axis=(1, 2))
                / counts,
            )
        return out

    def ssc(self, prediction, k, k_weights, *, lmax=32):
        """Return counts-only or explicitly requested joint SSC at the fiducial."""
        if getattr(self, "hmf", None) is not None:
            raise ValueError("external HMF does not supply SSC bias or power")
        from jet.emulator.pklin import k_grid, load_pklin_emulator, log_pk_at_k
        from jet.inference.ssc import cap_power, response_covariance

        k = np.asarray(k, float)
        grid = k_grid()
        if not k.size or np.any(k < grid[0]) or np.any(k > grid[-1]):
            raise ValueError("SSC k outside power-spectrum training grid")
        emulator = load_pklin_emulator()
        if self.spectral_equivalence:
            power = np.concatenate(
                [
                    10.0
                    ** log_pk_at_k(
                        np.log10(emulator.predict(theta[None, :], return_std=False)), k, z=[zz]
                    )[0]
                    for theta, zz in zip(prediction["auxiliary_cosmology"], self.z, strict=True)
                ]
            )
        else:
            pk = emulator.predict(prediction["native_cosmology"], return_std=False)
            power = 10.0 ** log_pk_at_k(np.log10(pk), k, z=self.z)[0]
        rn = prediction["count_response_weighted"] / self.wz
        ry = prediction["logmass_response_weighted"] / self.wz
        target = self.inputs.get("ssc_targets", "counts")
        if target not in ("counts", "joint"):
            raise ValueError("ssc_targets must be counts or joint")
        responses = np.r_[rn, ry if target == "joint" else np.zeros_like(ry)]
        mask = self.inputs.get("mask_power")
        if mask is None:
            mask = cap_power(self.area, lmax)
        else:
            mask = np.asarray(mask, float)
            if mask.shape != (lmax + 1,):
                raise ValueError("custom mask_power must have lmax+1 entries")
        return response_covariance(
            self.wz,
            prediction["chi"],
            k,
            k_weights,
            power,
            responses,
            mask,
            self.area,
        )


def run_cluster_forecast(
    model,
    fiducial,
    steps,
    scales,
    *,
    include_ssc=False,
    k=None,
    k_weights=None,
    lmax=32,
    prior_precision=None,
    bounds=None,
    probe="joint",
):
    """Run fixed-covariance local forecast without hiding singular directions.

    Returns
    -------
    dict
        Means, Jacobian, separate covariance/information terms and rank status.
        NaN parameter covariance indicates unresolved rank, not a finite bound.
    """
    from scipy.linalg import block_diag

    from jet.inference.fisher import (
        gaussian_information,
        numerical_jacobian,
        parameter_covariance,
        poisson_information,
    )

    names = tuple(steps)
    if not names or any(name not in fiducial for name in names):
        raise ValueError("free parameter names must occur in fiducial")
    point = np.array([fiducial[name] for name in names], float)
    scale = np.array([scales[name] for name in names], float)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("positive finite parameter scales required")

    def forward(x):
        p = dict(fiducial)
        p.update(zip(names, x, strict=True))
        return model.predict(p)["data"]

    prediction = model.predict(fiducial, with_bias=include_ssc)
    j = numerical_jacobian(forward, point, [steps[name] for name in names], bounds=bounds)
    n = prediction["counts"].size
    wl = np.asarray(model.inputs["mass_covariance_ln"], float)
    if wl.shape != (n, n):
        raise ValueError("mass covariance shape differs from selected bins")
    c0 = block_diag(np.diag(prediction["counts"]), wl)
    cs = model.ssc(prediction, k, k_weights, lmax=lmax) if include_ssc else np.zeros_like(c0)
    if probe not in ("joint", "counts", "wl"):
        raise ValueError("probe must be joint, counts or wl")
    full_covariance = c0 + cs
    counts_fisher = (
        gaussian_information(j[:n], full_covariance[:n, :n])
        if include_ssc
        else poisson_information(j[:n], prediction["counts"])
    )
    wl_fisher = gaussian_information(j[n:], full_covariance[n:, n:])
    rows = np.arange(2 * n)
    if probe == "counts":
        rows = rows[:n]
        data_fisher = counts_fisher
    elif probe == "wl":
        rows = rows[n:]
        data_fisher = wl_fisher
    else:
        data_fisher = (
            gaussian_information(j, full_covariance) if include_ssc else counts_fisher + wl_fisher
        )
    prior = (
        np.zeros_like(data_fisher)
        if prior_precision is None
        else np.asarray(prior_precision, float)
    )
    if prior.shape != data_fisher.shape or not np.isfinite(prior).all():
        raise ValueError("invalid prior precision")
    scaled_prior = prior * scale[:, None] * scale
    if not np.allclose(scaled_prior, scaled_prior.T, rtol=1e-12, atol=1e-14):
        raise ValueError("prior precision must be symmetric")
    if np.linalg.eigvalsh(scaled_prior).min() < -1e-12:
        raise ValueError("prior precision must be positive semidefinite")
    total = data_fisher + prior
    try:
        covariance = parameter_covariance(total, scale)
        status = "full_rank"
    except np.linalg.LinAlgError:
        covariance = np.full_like(total, np.nan)
        status = "unresolved_rank"
    white = (
        np.linalg.solve(np.linalg.cholesky(full_covariance[np.ix_(rows, rows)]), j[rows]) * scale
    )
    singular_values = np.zeros(len(names))
    resolved = np.linalg.svd(white, compute_uv=False)
    singular_values[: resolved.size] = resolved
    result = dict(
        parameter_names=np.array(names),
        hmf_model=getattr(model, "hmf_model", "user_supplied"),
        fiducial=point,
        steps=np.array(list(steps.values())),
        scales=scale,
        data=prediction["data"],
        counts=prediction["counts"],
        mean_mass=prediction["mean_mass"],
        jacobian=j,
        covariance_base=c0,
        covariance_ssc=cs,
        covariance_data=c0 + cs,
        fisher_data=data_fisher,
        fisher_counts=counts_fisher,
        fisher_wl=wl_fisher,
        probe=probe,
        data_indices=rows,
        fisher_prior=prior,
        fisher_total=total,
        covariance_parameters=covariance,
        singular_values=singular_values,
        data_rank=int(np.count_nonzero(singular_values > 1e-5 * singular_values[0])),
        parameter_count=len(names),
        rank_status=status,
        include_ssc=include_ssc,
        min_expected_count=float(np.min(prediction["counts"])),
        sparse_bin_indices=np.flatnonzero(prediction["counts"] < 20),
        ssc_gaussian_approximation=(
            "unvalidated_sparse_bins"
            if np.any(prediction["counts"] < 20)
            else "populated_bin_approximation"
        ),
        formula_count_fraction=prediction["formula_count_fraction"],
        formula_mass_fraction=prediction["formula_mass_fraction"],
        actual_formula_count_fraction=prediction.get("actual_formula_count_fraction", np.nan),
        actual_formula_mass_fraction=prediction.get("actual_formula_mass_fraction", np.nan),
        pure_fallback_count_fraction=prediction.get("pure_fallback_count_fraction", np.nan),
        tail_parameters=np.array(
            [fiducial.get("tail_ln_amplitude", 0.0), fiducial.get("tail_slope", 0.0)]
        ),
        numerical_validation="requires_configuration_specific_convergence_checks",
        scientific_assumptions=np.array(
            [
                "arithmetic_mean_halo_mass_compression",
                "revised_Castro23_tail_not_independently_calibrated_here",
                "analytic_Castro23_cb_bias",
                "spherical_cap_window",
                "fixed_covariance_SSC_mean_information",
                "F24_mass_geometry_slope_only_validated_in_flat_LCDM",
            ]
        ),
        wl_model=model.inputs.get("wl_model", "user_supplied_compressed_mass"),
        wl_response_coordinate="Omega_m_total",
        wl_response_other_directions="no_independent_geometry_terms",
        matter_field="cb",
        neutrino_convention="one_massive_species_for_nonzero_mnu",
        scientific_validation="conditional_on_synthetic_MOR_hybrid_tail_and_Omega_m_only_WL",
    )

    if getattr(model, "hmf", None) is not None:
        result["scientific_assumptions"] = np.array(
            [
                "arithmetic_mean_halo_mass_compression",
                "external_completed_HMF",
                "producer_declared_validity_and_approximations",
                "no_external_SSC",
                "F24_mass_geometry_slope_only_validated_in_flat_LCDM",
            ]
        )
        result["matter_field"] = json.loads(model.hmf.metadata_json)["matter_field"]
        result["neutrino_convention"] = "producer_declared_see_hmf_metadata"
        result["scientific_validation"] = "conditional_on_external_HMF_and_Omega_m_only_WL"
        for name in (
            "hmf_request_id",
            "hmf_metadata_json",
            "hmf_sample_id",
            "external_reference_parameter_names",
            "external_reference_cosmology",
            "external_native_parameter_names",
            "external_native_cosmology",
            "formula_extrapolation_count_fraction",
        ):
            result[name] = prediction[name]
    return result
