"""Compare step-size and quadrature reruns of the dark-energy example."""

import argparse
import json

import numpy as np


def _compare(base, other):
    """Return observable, whitened-derivative and marginal-error changes."""
    chol = np.linalg.cholesky(base["covariance_data"])
    a = np.linalg.solve(chol, base["jacobian"]) * base["scales"]
    b = np.linalg.solve(chol, other["jacobian"]) * base["scales"]
    sa = np.sqrt(np.diag(base["covariance_parameters"]))
    sb = np.sqrt(np.diag(other["covariance_parameters"]))
    return dict(
        whitened_jacobian_column_relative=np.linalg.norm(b - a, axis=0) / np.linalg.norm(a, axis=0),
        sigma_relative=sb / sa - 1,
        counts_max_relative=np.max(np.abs(other["counts"] / base["counts"] - 1)),
        mean_mass_max_relative=np.max(np.abs(other["mean_mass"] / base["mean_mass"] - 1)),
    )


def main():
    """Print comparisons; require finite errors and one-percent stability."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("comparisons", nargs="+")
    args = parser.parse_args()
    passed = True
    with np.load(args.baseline) as base:
        for filename in args.comparisons:
            with np.load(filename) as other:
                np.testing.assert_array_equal(base["parameter_names"], other["parameter_names"])
                np.testing.assert_array_equal(base["fiducial"], other["fiducial"])
                result = _compare(base, other)
                ok = all(np.isfinite(v).all() for v in result.values())
                ok &= np.max(result["whitened_jacobian_column_relative"]) < 0.01
                ok &= np.max(np.abs(result["sigma_relative"])) < 0.01
                passed &= ok
                print(
                    filename,
                    json.dumps({k: np.asarray(v).tolist() for k, v in result.items()}, indent=2),
                )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
