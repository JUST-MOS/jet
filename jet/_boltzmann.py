r"""Optional CAMB helpers used by out-of-range fallbacks.

The core package never imports :mod:`camb`; every function here imports it
lazily and raises an actionable :class:`ImportError` when it is missing.

The two spectra are deliberately different:

* :func:`camb_matter_power` supplies the **CDM+baryon** spectrum
  (``delta_nonu``) used by the halo mass function's Castro23 fallback;
* :func:`camb_sigma8` supplies the **total-matter** spectrum (``delta_tot``),
  because :math:`\sigma_8` is defined including massive neutrinos.

Both use ``k`` in :math:`h/\mathrm{Mpc}` and ``P(k)`` in
:math:`(\mathrm{Mpc}/h)^3`, with the same massive-neutrino and ``w0wa``
treatment as the reference.

Massive neutrinos use the reference's ``Nncdm = 1`` convention: one massive
species when ``mnu > 0`` and no massive species otherwise. This matches the
bundled Pcb/ratio emulators; the degenerate three-species split is not
implemented here.
"""

from __future__ import annotations

import numpy as np

__all__ = ["camb_matter_power", "camb_sigma8", "CambPkProvider"]

#: Maximum wavenumber used for sigma8 evaluations, in 1/Mpc.
_SIGMA8_KMAX = 10.0

#: Maximum wavenumber used for halo-mass-function fallbacks, in 1/Mpc. The
#: Castro23 baseline integrates the top-hat window up to the emulator's k grid
#: (~98 h/Mpc); 100/Mpc covers that for every h in the training box.
_HMF_KMAX = 100.0

#: Effective number of relativistic species used by the reference.
_NEFF = 3.046


def _import_camb():
    """Import :mod:`camb`, or explain how to install it."""
    try:
        import camb
    except ImportError:
        raise ImportError(
            "fallback_to_camb=True requires the 'camb' package; install it "
            "with 'pip install jet[camb]' or 'pip install camb'"
        ) from None
    return camb


def _camb_params(theta_row: np.ndarray, kmax: float, redshifts: np.ndarray):
    """Build the CAMB parameters shared by the fallback helpers."""
    camb = _import_camb()
    Omegab, Omegacb, H0, ns, As, w0, wa, mnu = (float(value) for value in theta_row)
    h0 = H0 / 100.0

    params = camb.CAMBparams()
    params.set_cosmology(
        H0=H0,
        omch2=(Omegacb - Omegab) * h0 * h0,
        ombh2=Omegab * h0 * h0,
        num_massive_neutrinos=0 if mnu == 0.0 else 1,
        standard_neutrino_neff=_NEFF,
        mnu=mnu,
    )
    params.InitPower.set_params(ns=ns, As=As)
    params.set_dark_energy(w=w0, wa=wa, dark_energy_model="ppf")
    params.set_matter_power(kmax=kmax, redshifts=np.atleast_1d(redshifts), silent=True)
    # Only the matter transfer is needed. Disabling the CMB spectra also skips
    # CAMB's lensing sanity check, which rejects the large A_s values that a
    # high-sigma8 inversion can visit before it converges.
    params.WantCls = False
    return params


def _redshift_axis(z):
    """Return unique redshifts, their reconstruction indices and CAMB's limit."""
    values = np.atleast_1d(np.asarray(z, dtype=float))
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("redshifts must be a finite nonempty vector")
    unique, inverse = np.unique(values, return_inverse=True)
    return unique, inverse, int(_import_camb().model.max_transfer_redshifts)


def _redshift_indices(available, requested):
    """Match the nearest stored redshift, including closely spaced nodes."""
    available = np.asarray(available, dtype=float)
    indices = []
    for zz in requested:
        index = int(np.argmin(np.abs(available - zz)))
        if not np.isclose(available[index], zz, rtol=1e-10, atol=1e-12):
            raise RuntimeError(f"CAMB did not return results at z={zz}")
        indices.append(index)
    return indices


def camb_sigma8(
    theta_row: np.ndarray,
    R: float = 8.0,
    z: float | np.ndarray = 0.0,
    kmax: float = _SIGMA8_KMAX,
) -> np.ndarray:
    r"""Return the total-matter :math:`\sigma_R(z)` from a linear CAMB run.

    This uses ``delta_tot``: :math:`\sigma_8` is conventionally defined from
    the total matter spectrum, including massive neutrinos. The halo mass
    function's CAMB fallback is separate and keeps ``delta_nonu``.

    Parameters
    ----------
    theta_row : ndarray of shape (8,)
        Cosmological parameters in ``jet`` order.
    R : float, optional
        Smoothing radius in :math:`\mathrm{Mpc}/h`.
    z : float or array-like, optional
        Redshift(s). Large requests are split at CAMB's compiled limit;
        output order and duplicates are preserved.
    kmax : float, optional
        Maximum wavenumber in :math:`1/\mathrm{Mpc}`.

    Returns
    -------
    ndarray
        :math:`\sigma_{R,\mathrm{tot}}` at every requested redshift.
    """
    camb = _import_camb()
    redshifts, inverse, limit = _redshift_axis(z)
    values = np.empty(redshifts.size)
    for start in range(0, redshifts.size, limit):
        batch = redshifts[start : start + limit]
        params = _camb_params(theta_row, kmax, batch)
        results = camb.get_results(params)
        indices = _redshift_indices(results.transfer_redshifts, batch)
        for offset, index in enumerate(indices):
            sigma = results.get_sigmaR(
                R=R,
                z_indices=index,
                hubble_units=True,
                var1="delta_tot",
                var2="delta_tot",
            )
            values[start + offset] = float(np.asarray(sigma).reshape(-1)[0])
    return values[inverse]


def camb_matter_power(
    theta_row: np.ndarray,
    k: np.ndarray,
    z: np.ndarray,
    kmax: float = _HMF_KMAX,
) -> np.ndarray:
    r"""Return linear CDM+baryon :math:`P(k,z)` from CAMB.

    Parameters
    ----------
    theta_row : ndarray of shape (8,)
        Cosmological parameters in ``jet`` order.
    k : ndarray
        Wavenumbers in :math:`h/\mathrm{Mpc}`.
    z : ndarray
        Redshifts. Large requests are split at CAMB's compiled limit;
        output order and duplicates are preserved.
    kmax : float, optional
        Maximum wavenumber in :math:`1/\mathrm{Mpc}`.

    Returns
    -------
    ndarray of shape (n_z, n_k)
        :math:`P(k,z)` in :math:`(\mathrm{Mpc}/h)^3`.
    """
    camb = _import_camb()
    k_values = np.atleast_1d(np.asarray(k, dtype=float))
    redshifts, inverse, limit = _redshift_axis(z)
    if np.any(k_values <= 0.0):
        raise ValueError(f"k must be positive, got {k_values.min()}")

    # Each batch uses the same log-k interpolation and physical conventions.
    out = np.empty((redshifts.size, k_values.size), dtype=float)
    log_k = np.log(k_values)
    for start in range(0, redshifts.size, limit):
        batch = redshifts[start : start + limit]
        params = _camb_params(theta_row, kmax, batch)
        results = camb.get_results(params)
        kh, z_out, pk = results.get_matter_power_spectrum(
            minkh=float(k_values.min()),
            maxkh=float(k_values.max()),
            npoints=max(1000, k_values.size),
            var1="delta_nonu",
            var2="delta_nonu",
        )
        kh = np.asarray(kh, dtype=float)
        pk = np.atleast_2d(np.asarray(pk, dtype=float))
        indices = _redshift_indices(z_out, batch)
        for offset, index in enumerate(indices):
            out[start + offset] = np.exp(np.interp(log_k, np.log(kh), np.log(pk[index])))
    return out[inverse]


class CambPkProvider:
    """A CDM+baryon P(k) provider for the halo-mass-function fallback.

    ``castro23_*`` and the other analytic baselines only need an object with a
    ``predict(X, return_std=False)`` method returning the flattened linear
    spectrum on the emulator's own ``12 x 1000`` grid. This provider supplies
    that layout from CAMB using ``delta_nonu``, so the rest of the baseline
    code is unchanged. Sigma8 fallbacks use ``delta_tot`` instead; see
    :func:`camb_sigma8`.
    """

    def __init__(self, kmax: float = _HMF_KMAX) -> None:
        self.kmax = float(kmax)

    def predict(self, X: np.ndarray, return_std: bool = False) -> np.ndarray:
        """Return CAMB ``P(k, z)`` for every row of ``X`` on the emulator grid."""
        from .emulator.pklin import k_grid, z_grid

        values = np.atleast_2d(np.asarray(X, dtype=float))
        k = k_grid()
        z = np.asarray(z_grid(), dtype=float)
        out = np.empty((values.shape[0], z.size * k.size), dtype=float)
        for row, theta_row in enumerate(values):
            spectrum = camb_matter_power(theta_row, k, z, kmax=self.kmax)
            out[row] = spectrum.reshape(-1)
        return out
