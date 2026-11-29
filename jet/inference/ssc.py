"""Spherical survey-window covariance using NumPy and SciPy."""

import numpy as np
from scipy.special import eval_legendre, spherical_jn


def cap_power(area_sr, lmax):
    """Return binary spherical-cap mask power, including its monopole.

    Returns
    -------
    ndarray
        C_l of the unnormalised angular mask, l=0 through lmax.
    """
    if not np.isfinite(area_sr) or not 0 < area_sr <= 4 * np.pi:
        raise ValueError("area must be in (0, 4*pi] steradians")
    if not isinstance(lmax, (int, np.integer)) or lmax < 0:
        raise ValueError("lmax must be a non-negative integer")
    power = np.zeros(lmax + 1)
    power[0] = area_sr**2 / (4 * np.pi)
    if area_sr < 4 * np.pi:
        ell = np.arange(1, lmax + 1)
        mu = 1 - area_sr / (2 * np.pi)
        integrals = (eval_legendre(ell - 1, mu) - eval_legendre(ell + 1, mu)) / (2 * ell + 1)
        power[1:] = np.pi * integrals**2
    return power


def response_covariance(z_weights, chi, k, k_weights, power_cb, responses, mask_power, area_sr):
    """Integrate SSC as a positive weighted Gram matrix.

    Parameters
    ----------
    z_weights : ndarray
        Positive dz quadrature weights.
    chi : ndarray
        Comoving distances in Mpc/h at the z nodes.
    k, k_weights : ndarray
        Wavenumbers in h/Mpc and positive dk weights.
    power_cb : ndarray
        Linear cb power, shape (n_z, n_k), in (Mpc/h)^3.
    responses : ndarray
        d(observable)/d(delta_cb)/dz, shape (n_observables, n_z).
        Count responses include survey area.
    mask_power : ndarray
        Unnormalised mask angular power starting at l=0.
    area_sr : float
        Mask integral in steradians.

    Returns
    -------
    ndarray
        SSC of the requested observables, including cross-redshift terms.
    """
    wz, chi, k, wk, p, r, cl = map(
        np.asarray, (z_weights, chi, k, k_weights, power_cb, responses, mask_power)
    )
    if wz.ndim != 1 or chi.shape != wz.shape or k.ndim != 1 or wk.shape != k.shape:
        raise ValueError("invalid quadrature axes")
    if p.shape != (wz.size, k.size) or r.ndim != 2 or r.shape[1] != wz.size:
        raise ValueError("invalid power or response shape")
    if cl.ndim != 1 or not cl.size or not 0 < area_sr <= 4 * np.pi:
        raise ValueError("invalid mask")
    if not all(np.isfinite(a).all() for a in (wz, chi, k, wk, p, r, cl)):
        raise ValueError("all arrays must be finite")
    if any(np.any(a <= 0) for a in (wz, k, wk)) or np.any(chi < 0):
        raise ValueError("positive quadrature weights and k required")
    if np.any(p < 0) or np.any(cl < 0):
        raise ValueError("power spectra must be non-negative")
    if not np.isclose(cl[0], area_sr**2 / (4 * np.pi), rtol=1e-10, atol=0):
        raise ValueError("mask monopole does not match area")
    result = np.zeros((r.shape[0], r.shape[0]))
    measure = np.sqrt(wk * k * k * 2 / np.pi) / area_sr
    for ell, angular_power in enumerate(cl):
        if angular_power == 0:
            continue
        kernel = np.sqrt(p) * spherical_jn(ell, chi[:, None] * k[None, :])
        g = (r * wz) @ kernel
        g *= measure * np.sqrt((2 * ell + 1) * angular_power)
        result += g @ g.T
    return result
