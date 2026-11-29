"""Supplement the cluster report with hierarchical-count and compression diagnostics."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import skew


def main():
    """Check the populated-bin Gaussian approximation and record provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    r = np.load(args.output / "poisson_ssc.npz")
    n = r["counts"].size
    counts = r["counts"]
    ssc = r["covariance_ssc"][:n, :n]
    rng = np.random.default_rng(20261128)
    expected = counts + rng.standard_normal((100000, n)) @ np.linalg.cholesky(ssc).T
    invalid = np.any(expected <= 0, axis=1)
    report = {
        "hierarchical_mock": {
            "draws": 100000,
            "seed": 20261128,
            "min_expected_count": float(counts.min()),
            "invalid_intensity_fraction": float(invalid.mean()),
            "sparse_bins": np.flatnonzero(counts < 20).tolist(),
        },
        "mass_compression_bias": {},
    }
    if not invalid.any():
        draws = rng.poisson(expected)
        covariance = np.cov(draws, rowvar=False)
        target = r["covariance_data"][:n, :n]
        denom = np.sqrt(np.outer(np.diag(target), np.diag(target)))
        delta = float(np.max(np.abs(covariance - target) / denom))
        report["hierarchical_mock"].update(
            max_normalized_covariance_difference=delta,
            marginal_skewness=skew(draws, axis=0).tolist(),
            gaussian_covariance_check_passed=bool(delta < 0.02 and counts.min() >= 20),
            interpretation=(
                "conditional Gaussian-background Poisson mock; not a sparse-sample validation"
            ),
        )
    sigma = np.sqrt(np.diag(r["covariance_parameters"]))
    for amplitude in (-0.02, 0.02):
        residual = np.r_[np.zeros(n), np.full(n, amplitude)]
        bias = (
            r["covariance_parameters"]
            @ r["jacobian"].T
            @ np.linalg.solve(r["covariance_data"], residual)
        )
        report["mass_compression_bias"][str(amplitude)] = {
            "parameter_names": r["parameter_names"].tolist(),
            "linear_bias_over_sigma": (bias / sigma).tolist(),
            "interpretation": (
                "deterministic log-mass offset stress test, no extra covariance or prior"
            ),
        }
    from jet.emulator.emulator import resolve_weights_path

    source_paths = [
        Path("jet/inference/cluster.py"),
        Path("jet/inference/fisher.py"),
        Path("jet/inference/ssc.py"),
        *Path("examples").glob("*cluster*.py"),
        *Path("examples").glob("*cluster*.json"),
        *Path("tools/validation").glob("validate_cluster_*.py"),
        Path("jet/inference/__init__.py"),
        Path("README.md"),
        Path("docs/cluster_forecast.md"),
        Path("tests/test_cluster_forecast.py"),
        Path("tests/test_fisher.py"),
        Path("tests/test_ssc.py"),
    ]
    report["provenance"] = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], text=True),
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        "weight_sha256": {
            name: hashlib.sha256(resolve_weights_path(name).read_bytes()).hexdigest()
            for name in ("hmf_rockstar_m200m.gp.npz", "pklin.gp.npz")
        },
    }
    import scipy

    report["provenance"]["software_versions"] = {
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    report["provenance"]["snapshot_stage"] = "verification_completion"
    for source in source_paths:
        target = args.output / "source" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    (args.output / "supplement.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["hierarchical_mock"]), flush=True)
    return 0 if report["hierarchical_mock"].get("gaussian_covariance_check_passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
