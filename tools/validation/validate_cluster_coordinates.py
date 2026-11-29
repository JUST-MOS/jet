"""Check the eight-dimensional native/alternative coordinate Jacobian with actual weights."""

import argparse
import json
from pathlib import Path

import numpy as np
from validate_cluster_forecast import _build, _summary

from jet.cosmology import cosmo_parameter_spec
from jet.inference.cluster import cosmology_vector
from jet.inference.fisher import gaussian_information, numerical_jacobian, parameter_covariance


def _extensions(model, fid, ja, covariance, transform, prior_widths, scales):
    names = ["Omegab", "Omega_m", "H0", "ns", "sigma8", "w0", "wa", "mnu"]
    information = gaussian_information(ja, covariance)
    scan = {}
    for factor in (0.5, 1.0, 2.0):
        prior = transform.T @ np.diag(1 / (factor * prior_widths) ** 2) @ transform
        scan[str(factor)] = _summary(information + prior, names, scales, fid)
    nuisance_names = ["lnA", "B", "C", "scatter"]
    point = [fid[name] for name in nuisance_names]

    def forward(x):
        p = dict(fid)
        p.update(zip(nuisance_names, x, strict=True))
        return model.predict(p)["data"]

    jm = numerical_jacobian(forward, point, [0.002, 0.002, 0.01, 0.002])
    full_information = gaussian_information(np.column_stack([ja, jm]), covariance)
    expanded = _summary(
        full_information, names + nuisance_names, np.r_[scales, [1.0, 1.0, 1.0, 0.1]], fid
    )
    expanded["fisher_data"] = full_information.tolist()
    indices = [1, 4, 8, 9, 10, 11]
    c_free = _summary(
        full_information[np.ix_(indices, indices)],
        ["Omega_m", "sigma8", *nuisance_names],
        [0.1, 0.1, 1.0, 1.0, 1.0, 0.1],
        fid,
    )
    return {
        "illustrative_external_prior_width_factor_scan": scan,
        "all_eight_cosmology_plus_four_MOR": expanded,
        "six_parameter_C_free": c_free,
    }


def main():
    """Compare coordinate-transformed information and explicit illustration priors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "examples" / "cluster_forecast.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    model = _build(config)
    fid = config["fiducial"]
    native_names = list(cosmo_parameter_spec().names)
    alternate_names = ["Omegab", "Omega_m", "H0", "ns", "sigma8", "w0", "wa", "mnu"]
    alternate = np.array([fid[name] for name in alternate_names])

    def convert(x):
        return cosmology_vector(dict(zip(alternate_names, x, strict=True)))[0]

    native = convert(alternate)
    native_steps = [2e-4, 0.002, 0.1, 0.002, 1e-11, 0.005, 0.01, 0.002]
    alternate_steps = [2e-4, 0.002, 0.1, 0.002, 0.002, 0.005, 0.01, 0.002]

    def predict(x, names):
        p = {
            name: value
            for name, value in fid.items()
            if name not in set(native_names) | set(alternate_names)
        }
        p.update(zip(names, x, strict=True))
        return model.predict(p)["data"]

    jn = numerical_jacobian(lambda x: predict(x, native_names), native, native_steps)
    print("native derivatives complete", flush=True)
    ja = numerical_jacobian(lambda x: predict(x, alternate_names), alternate, alternate_steps)
    transform = numerical_jacobian(convert, alternate, np.array(alternate_steps) * 0.5)
    predicted = jn @ transform
    nominal = model.predict(fid)
    from scipy.linalg import block_diag

    covariance = block_diag(np.diag(nominal["counts"]), model.inputs["mass_covariance_ln"])
    whitening = np.linalg.cholesky(covariance)
    error = np.linalg.solve(whitening, ja - predicted)
    reference = np.linalg.solve(whitening, ja)
    relative = np.linalg.norm(error, axis=0) / np.linalg.norm(reference, axis=0)
    fn = gaussian_information(jn, covariance)
    fa = gaussian_information(ja, covariance)
    transformed = transform.T @ fn @ transform
    denom = np.sqrt(np.outer(np.diag(fa), np.diag(fa)))
    prior_widths = np.array([0.003, 0.05, 5.0, 0.02, 2e-10, 0.3, 1.0, 0.1])
    prior_native = np.diag(1 / prior_widths**2)
    prior_alternate = transform.T @ prior_native @ transform
    scales = np.array([0.01, 0.1, 10.0, 0.1, 0.1, 1.0, 1.0, 0.1])
    np.savez(
        args.output / "coordinates_raw.npz",
        jacobian_native=jn,
        jacobian_alternate=ja,
        coordinate_jacobian=transform,
        covariance_data=covariance,
    )
    print("relative coordinate derivative errors", relative.tolist(), flush=True)
    print(
        "normalized information asymmetry",
        float(np.max(np.abs((transformed - transformed.T) * scales[:, None] * scales))),
        flush=True,
    )
    prior_case = _summary(fa + prior_alternate, alternate_names, scales, fid)
    c1 = parameter_covariance(fa + prior_alternate, scales)
    c2 = parameter_covariance(transformed + prior_alternate, scales)
    report = dict(
        configuration=config,
        native_parameter_names=native_names,
        alternate_parameter_names=alternate_names,
        relative_whitened_derivative_error=relative.tolist(),
        max_normalized_information_difference=float(np.max(np.abs(fa - transformed) / denom)),
        coordinate_prior_widths_native=prior_widths.tolist(),
        prior_interpretation="illustrative_assumptions_not_external_measurements",
        prior_case=prior_case,
        extensions=_extensions(model, fid, ja, covariance, transform, prior_widths, scales),
        no_prior_case=_summary(fa, alternate_names, scales, fid),
        relative_prior_sigma_difference=(np.sqrt(np.diag(c1) / np.diag(c2)) - 1).tolist(),
        passed=bool(relative.max() < 0.01),
    )
    (args.output / "coordinates.json").write_text(json.dumps(report, indent=2))
    np.savez(
        args.output / "coordinates.npz",
        jacobian_native=jn,
        jacobian_alternate=ja,
        coordinate_jacobian=transform,
        information_native=fn,
        information_alternate=fa,
        prior_native=prior_native,
        prior_alternate=prior_alternate,
    )
    print(json.dumps(report), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
