"""Local Fisher information with explicit rank diagnostics."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _difference_stencils(point, steps, bounds=None):
    """Share validated five-point stencils between requests and derivatives."""
    point, steps = np.asarray(point, float), np.asarray(steps, float)
    if point.ndim != 1 or steps.shape != point.shape:
        raise ValueError("point and steps must be matching vectors")
    if not np.isfinite(point).all() or not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("finite point and positive finite steps required")
    box = None if bounds is None else np.asarray(bounds, float)
    if box is not None:
        if box.shape != (point.size, 2) or np.isnan(box).any():
            raise ValueError("bounds must have shape (n_parameters, 2)")
        if np.any(box[:, 0] >= box[:, 1]) or np.any(point < box[:, 0]) or np.any(point > box[:, 1]):
            raise ValueError("invalid bounds or point outside bounds")
    stencils = []
    for i, step in enumerate(steps):
        offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        if box is not None and (point[i] - 2 * step < box[i, 0] or point[i] + 2 * step > box[i, 1]):
            if point[i] + 4 * step <= box[i, 1]:
                offsets = np.arange(5, dtype=float)
            elif point[i] - 4 * step >= box[i, 0]:
                offsets = -np.arange(5, dtype=float)
            else:
                raise ValueError("step does not fit a five-point bounded stencil")
        moments = offsets[None, :] ** np.arange(5)[:, None]
        weights = np.linalg.solve(moments, [0.0, 1.0, 0.0, 0.0, 0.0]) / step
        if np.unique(point[i] + offsets * step).size != 5:
            raise ValueError("finite-difference points coincide at floating precision")
        stencils.append((offsets, weights))
    return point, steps, stencils


def numerical_jacobian(model, point, steps, bounds=None):
    """Return a five-point Jacobian on explicitly supplied parameter steps.

    Returns
    -------
    ndarray
        Model outputs by parameters. Model-domain errors propagate unchanged.
    """
    point, steps, stencils = _difference_stencils(point, steps, bounds)
    centre = np.asarray(model(point), float)
    if centre.ndim != 1 or not np.isfinite(centre).all():
        raise ValueError("model must return a finite vector")
    jac = np.empty((centre.size, point.size))
    for i, (step, (offsets, weights)) in enumerate(zip(steps, stencils, strict=True)):
        values = []
        for offset in offsets:
            p = point.copy()
            p[i] += offset * step
            value = centre if offset == 0 else np.asarray(model(p), float)
            if value.shape != centre.shape or not np.isfinite(value).all():
                raise ValueError("model shape or finiteness changed across stencil")
            values.append(value)
        jac[:, i] = weights @ (np.asarray(values) - centre)
    return jac


def gaussian_information(jacobian, covariance):
    """Return mean-only Gaussian Fisher information at fixed covariance."""
    j, c = np.asarray(jacobian, float), np.asarray(covariance, float)
    if j.ndim != 2 or c.shape != (j.shape[0], j.shape[0]):
        raise ValueError("incompatible Jacobian and covariance")
    if not np.isfinite(j).all() or not np.isfinite(c).all():
        raise ValueError("non-finite input")
    if not np.allclose(c, c.T, rtol=1e-12, atol=0):
        raise ValueError("covariance must be symmetric")
    return j.T @ cho_solve(cho_factor(c, lower=True), j)


def poisson_information(jacobian, counts):
    """Return exact independent Poisson mean information."""
    j, n = np.asarray(jacobian, float), np.asarray(counts, float)
    if j.ndim != 2 or n.shape != (j.shape[0],):
        raise ValueError("incompatible Jacobian and counts")
    if not np.isfinite(j).all() or not np.isfinite(n).all() or np.any(n <= 0):
        raise ValueError("finite Jacobian and positive finite means required")
    return j.T @ (j / n[:, None])


def parameter_covariance(information, scales, rtol=1e-10):
    """Invert information only when dimensionless eigenvalues resolve full rank.

    Returns
    -------
    ndarray
        Full parameter covariance. Singular information raises an error.
    """
    f, d = np.asarray(information, float), np.asarray(scales, float)
    if d.ndim != 1 or f.shape != (d.size, d.size):
        raise ValueError("incompatible information and scales")
    if not np.isfinite(f).all() or not np.isfinite(d).all() or np.any(d <= 0):
        raise ValueError("positive finite scales and finite information required")
    scaled = d[:, None] * f * d[None, :]
    norm = np.max(np.abs(scaled))
    if not 0 < rtol < 1 or np.max(np.abs(scaled - scaled.T)) > 1e-12 * norm:
        raise ValueError("invalid rank tolerance or asymmetric information")
    scaled = (scaled + scaled.T) / 2
    eigenvalues = np.linalg.eigvalsh(scaled)
    if eigenvalues[-1] <= 0 or eigenvalues[0] <= rtol * eigenvalues[-1]:
        raise np.linalg.LinAlgError("unresolved or singular Fisher information")
    return d[:, None] * cho_solve(cho_factor(scaled, lower=True), np.eye(d.size)) * d
