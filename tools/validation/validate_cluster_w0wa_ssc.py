"""Convergence of fiducial dark-energy SSC with a fixed validated mean Jacobian."""

import argparse
import hashlib
import importlib
import inspect
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from jet.inference.cluster import ClusterForecast
from jet.inference.fisher import gaussian_information, parameter_covariance

ROOT = Path(__file__).resolve().parents[2]


def _load(path):
    """Read an array-only checkpoint without pickle."""
    with np.load(path) as arrays:
        return dict(arrays)


def _snapshot(output, z_order, mass_order, example, fingerprint):
    """Cache fiducial responses, retaining the original spectral mapping."""
    path = output / f"responses_z{z_order}_m{mass_order}.npz"
    if path.exists():
        data = _load(path)
        if str(data["fingerprint"]) != fingerprint:
            raise ValueError(f"stale response checkpoint: {path}")
        print(f"Reusing {path.name}", flush=True)
    else:
        print(f"Building responses: z={z_order}, mass={mass_order}", flush=True)
        model, fiducial = example._build(z_order, mass_order)
        prediction = model.predict(fiducial, with_bias=True)
        data = dict(prediction)
        data.update(
            z=model.z,
            wz=model.wz,
            mass=model.mass,
            wm=model.wm,
            mass_covariance_ln=model.inputs["mass_covariance_ln"],
            area_deg2=model.inputs["area_deg2"],
            fingerprint=fingerprint,
        )
        np.savez(path, **data)
        print(f"Saved {path.name}", flush=True)
    model = ClusterForecast(
        {"area_deg2": float(data["area_deg2"]), "ssc_targets": "counts"},
        data["z"],
        data["wz"],
        data["mass"],
        data["wm"],
        spectral_equivalence=True,
    )
    return model, data


def _case(
    output, label, model, prediction, mean, fingerprint, kmax=0.3, nk=2400, lmax=64, kmin=1e-5
):
    """Evaluate the actual SSC API, then propagate with fixed mean/noise inputs."""
    path = output / f"{label}.npz"
    if path.exists():
        result = _load(path)
        if str(result["fingerprint"]) != fingerprint:
            raise ValueError(f"stale covariance checkpoint: {path}")
        if (
            not np.array_equal(result["k"], np.linspace(kmin, kmax, nk))
            or int(result["lmax"]) != lmax
        ):
            raise ValueError(f"checkpoint quadrature differs from request: {path}")
        return result
    print(f"SSC {label}: kmax={kmax}, nk={nk}, lmax={lmax}", flush=True)
    k = np.linspace(kmin, kmax, nk)
    wk = np.full(nk, k[1] - k[0])
    wk[[0, -1]] /= 2
    ssc = model.ssc(prediction, k, wk, lmax=lmax)
    covariance = mean["covariance_base"] + ssc
    fisher = gaussian_information(mean["jacobian"], covariance) + mean["fisher_prior"]
    parameters = parameter_covariance(fisher, mean["scales"])
    result = dict(
        covariance_ssc=ssc,
        covariance_data=covariance,
        fisher_total=fisher,
        covariance_parameters=parameters,
        k=k,
        k_weights=wk,
        lmax=lmax,
        counts=prediction["counts"],
        mean_mass=prediction["mean_mass"],
        mass_covariance_ln=prediction["mass_covariance_ln"],
        fingerprint=fingerprint,
    )
    np.savez(path, **result)
    print(f"Saved {label}: sigma(w0,wa)={np.sqrt(np.diag(parameters))[2:4]}", flush=True)
    return result


def _compare(base, other, ncounts):
    """Compare dimensionless SSC, total-covariance effects and marginal errors."""
    a, b = base["covariance_ssc"], other["covariance_ssc"]
    d = np.sqrt(np.diag(a)[:ncounts])
    scaled_a = a[:ncounts, :ncounts] / d[:, None] / d
    scaled_delta = (b - a)[:ncounts, :ncounts] / d[:, None] / d
    chol = np.linalg.cholesky(base["covariance_data"])
    white = np.linalg.solve(chol, b - a)
    white = np.linalg.solve(chol, white.T).T
    sigma_a = np.sqrt(np.diag(base["covariance_parameters"]))
    sigma_b = np.sqrt(np.diag(other["covariance_parameters"]))
    block_a = base["covariance_parameters"][2:4, 2:4]
    block_b = other["covariance_parameters"][2:4, 2:4]
    metrics = dict(
        ssc_normalized_frobenius_relative=float(
            np.linalg.norm(scaled_delta) / np.linalg.norm(scaled_a)
        ),
        ssc_diagonal_max_relative=float(np.max(np.abs(np.diag(b)[:ncounts] / d**2 - 1))),
        total_covariance_whitened_operator=float(np.linalg.norm(white, ord=2)),
        sigma_relative=(sigma_b / sigma_a - 1).tolist(),
        dark_energy_fom_relative=float(
            np.sqrt(np.linalg.det(block_a) / np.linalg.det(block_b)) - 1
        ),
        counts_max_relative=float(np.max(np.abs(other["counts"] / base["counts"] - 1))),
        mean_mass_max_relative=float(np.max(np.abs(other["mean_mass"] / base["mean_mass"] - 1))),
    )
    metrics["passed"] = bool(
        all(np.isfinite(v).all() for v in metrics.values())
        and metrics["ssc_normalized_frobenius_relative"] < 0.01
        and metrics["ssc_diagonal_max_relative"] < 0.01
        and metrics["total_covariance_whitened_operator"] < 0.01
        and np.max(np.abs(metrics["sigma_relative"])) < 0.01
        and abs(metrics["dark_energy_fom_relative"]) < 0.01
    )
    return metrics


def _save_forecast(output, mean, case, example):
    """Export the fixed-mean SSC forecast with separate integration metadata."""
    result = dict(mean)
    for field in ("covariance_ssc", "covariance_data", "covariance_parameters", "fisher_total"):
        result[field] = case[field]
    n = mean["counts"].size
    result["fisher_data"] = case["fisher_total"] - mean["fisher_prior"]
    result["fisher_counts"] = gaussian_information(
        mean["jacobian"][:n], case["covariance_data"][:n, :n]
    )
    result["fisher_wl"] = gaussian_information(
        mean["jacobian"][n:], case["covariance_data"][n:, n:]
    )
    white = np.linalg.solve(np.linalg.cholesky(case["covariance_data"]), mean["jacobian"])
    singular = np.linalg.svd(white * mean["scales"], compute_uv=False)
    result.update(
        include_ssc=True,
        singular_values=singular,
        data_rank=int(np.count_nonzero(singular > 1e-5 * singular[0])),
        rank_status="full_rank",
        numerical_validation="one_percent_SSC_convergence_with_fixed_validated_mean_Jacobian",
        ssc_k=case["k"],
        ssc_k_weights=case["k_weights"],
        ssc_lmax=case["lmax"],
        quadrature_method="mean/Jacobian z16; fiducial SSC z32; shared mass256",
    )
    responses = _load(output / "responses_z32_m256.npz")
    result.update(
        ssc_z=responses["z"],
        ssc_z_weights=responses["wz"],
        ssc_auxiliary_cosmology=responses["auxiliary_cosmology"],
        ssc_chi=responses["chi"],
    )
    result.update(example._redshift_information(result, mean["scales"], True))
    np.savez(output / "forecast_ssc_validated.npz", **result)
    example.plt.switch_backend("Agg")
    example._plot_contours(
        result,
        [0, 1, 2, 3],
        output / "contours_cosmology_ssc.png",
        "Poisson + SSC (MOR marginalized)",
    )
    example._plot_observables(result, {"z_edges": mean["z_edges"]}, output / "observables_ssc.png")


def main():
    """Run independent SSC quadrature scans and save an auditable report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mean-forecast", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comparison-mean", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mean = _load(args.mean_forecast)
    expected = ["Omega_m", "sigma8", "w0", "wa", "lnA", "B", "scatter"]
    np.testing.assert_array_equal(mean["parameter_names"], expected)
    np.testing.assert_allclose(mean["fiducial"][2:4], [-0.42, -1.75], rtol=0, atol=1e-14)
    if (
        str(mean["probe"]) != "joint"
        or np.any(mean["fisher_prior"])
        or np.any(mean["covariance_ssc"])
    ):
        raise ValueError("use the joint seven-parameter example without priors")
    if not np.isfinite(mean["covariance_parameters"]).all():
        raise ValueError("the supplied mean forecast is unresolved")

    other_mean = _load(args.comparison_mean)
    np.testing.assert_array_equal(other_mean["parameter_names"], mean["parameter_names"])
    np.testing.assert_array_equal(other_mean["fiducial"], mean["fiducial"])
    sys.path.insert(0, str(ROOT / "examples"))
    example = importlib.import_module("cluster_forecast_w0wa")
    sources = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            ROOT / "jet/inference/cluster.py",
            ROOT / "jet/_boltzmann.py",
            ROOT / "jet/inference/ssc.py",
            ROOT / "jet/inference/fisher.py",
            ROOT / "jet/equivalence.py",
            ROOT / "jet/emulator/hmf.py",
            ROOT / "jet/emulator/pklin.py",
        ]
    }
    from jet.emulator.emulator import resolve_weights_path

    weights = {
        name: hashlib.sha256(resolve_weights_path(name).read_bytes()).hexdigest()
        for name in ("hmf_rockstar_m200m.gp.npz", "pklin.gp.npz", "pknn_ratio.gp.npz")
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            [sources, weights, inspect.getsource(example._build)],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    # Include the Jacobian/noise artifact in covariance checkpoints.
    case_fingerprint = hashlib.sha256(
        (fingerprint + hashlib.sha256(args.mean_forecast.read_bytes()).hexdigest()).encode()
    ).hexdigest()
    cases = {}
    for z_order, mass_order, label in [
        (16, 256, "z_coarse"),
        (32, 256, "default"),
        (64, 256, "z_refined"),
        (64, 512, "mass_refined"),
    ]:
        model, snapshot = _snapshot(args.output, z_order, mass_order, example, fingerprint)
        np.testing.assert_allclose(
            snapshot["native_cosmology"], mean["target_cosmology"], rtol=1e-10, atol=0
        )
        cases[label] = _case(args.output, label, model, snapshot, mean, case_fingerprint)
        if label == "z_coarse":
            cases["z_coarse_khigh"] = _case(
                args.output,
                "z_coarse_khigh",
                model,
                snapshot,
                mean,
                case_fingerprint,
                kmax=0.4,
                nk=3200,
            )
        if label == "default":
            cases["default_ell128"] = _case(
                args.output,
                "default_ell128",
                model,
                snapshot,
                mean,
                case_fingerprint,
                lmax=128,
            )
        if label == "mass_refined":
            for name, options in [
                ("k_refined", dict(nk=4800)),
                ("k_min_raised", dict(kmin=2e-5)),
                ("k_cut_low", dict(kmax=0.2, nk=1600)),
                ("k_cut_high", dict(kmax=0.4, nk=3200)),
                ("ell_refined", dict(lmax=128)),
            ]:
                cases[name] = _case(
                    args.output, name, model, snapshot, mean, case_fingerprint, **options
                )
    n = mean["counts"].size
    alternate = dict(cases["default"])
    information = gaussian_information(other_mean["jacobian"], alternate["covariance_data"])
    alternate["covariance_parameters"] = parameter_covariance(information, mean["scales"])
    comparisons = {
        "default_window_64_to_128": _compare(cases["default"], cases["default_ell128"], n),
        "mean_jacobian_quadrature_with_ssc": _compare(cases["default"], alternate, n),
        "kmin_1em5_to_2em5": _compare(cases["mass_refined"], cases["k_min_raised"], n),
        "redshift_32_to_64": _compare(cases["default"], cases["z_refined"], n),
        "mass_256_to_512": _compare(cases["z_refined"], cases["mass_refined"], n),
        "k_nodes_2400_to_4800": _compare(cases["mass_refined"], cases["k_refined"], n),
        "kmax_0p3_to_0p4": _compare(cases["mass_refined"], cases["k_cut_high"], n),
        "lmax_64_to_128": _compare(cases["mass_refined"], cases["ell_refined"], n),
    }
    report = dict(
        acceptance_threshold=0.01,
        software_versions=dict(
            python=sys.version, numpy=np.__version__, scipy=version("scipy"), camb=version("camb")
        ),
        methodology="fixed validated mean Jacobian and mass noise; fiducial SSC only",
        parameter_names=expected,
        comparisons=comparisons,
        coarse_redshift_diagnostics=dict(
            z16_to_z32=_compare(cases["default"], cases["z_coarse"], n),
            z16_kmax_0p3_to_0p4=_compare(cases["z_coarse"], cases["z_coarse_khigh"], n),
        ),
        kmax_lower_cut_diagnostic=_compare(cases["mass_refined"], cases["k_cut_low"], n),
        baseline_sigma=np.sqrt(np.diag(cases["default"]["covariance_parameters"])).tolist(),
        mean_counts_max_relative=float(
            np.max(np.abs(cases["default"]["counts"] / mean["counts"] - 1))
        ),
        mean_mass_max_relative=float(
            np.max(np.abs(cases["default"]["mean_mass"] / mean["mean_mass"] - 1))
        ),
        comparison_mean_sha256=hashlib.sha256(args.comparison_mean.read_bytes()).hexdigest(),
        validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        mean_forecast_sha256=hashlib.sha256(args.mean_forecast.read_bytes()).hexdigest(),
        source_sha256=sources,
        weight_sha256=weights,
        fingerprint=case_fingerprint,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        git_status=subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
    )
    report["matrix_checks"] = {}
    for name, result in cases.items():
        ssc = result["covariance_ssc"]
        positive = np.linalg.eigvalsh(
            ssc[:n, :n] / np.sqrt(np.diag(ssc)[:n, None]) / np.sqrt(np.diag(ssc)[None, :n])
        ).min()
        increment = result["covariance_parameters"] - mean["covariance_parameters"]
        increment /= mean["scales"][:, None] * mean["scales"]
        eigen_increment = np.linalg.eigvalsh(increment).min()
        report["matrix_checks"][name] = dict(
            normalized_ssc_min_eigenvalue=float(positive),
            scaled_parameter_covariance_increment_min_eigenvalue=float(eigen_increment),
            masses_have_no_ssc=bool(np.all(ssc[n:] == 0) and np.all(ssc[:, n:] == 0)),
            symmetric=bool(np.allclose(ssc, ssc.T, rtol=1e-12, atol=1e-12)),
        )
    report["passed"] = bool(
        all(c["passed"] for c in comparisons.values())
        and report["mean_counts_max_relative"] < 0.001
        and report["mean_mass_max_relative"] < 0.001
        and all(
            c["normalized_ssc_min_eigenvalue"] >= -1e-10
            and c["scaled_parameter_covariance_increment_min_eigenvalue"] >= -1e-10
            and c["masses_have_no_ssc"]
            and c["symmetric"]
            for c in report["matrix_checks"].values()
        )
    )
    report["case_sha256"] = {
        name: hashlib.sha256((args.output / f"{name}.npz").read_bytes()).hexdigest()
        for name in cases
    }
    if report["passed"]:
        _save_forecast(args.output, mean, cases["default"], example)
    archive = sorted((ROOT / "jet").rglob("*.py")) + [
        Path(__file__).resolve(),
        ROOT / "examples/cluster_forecast_w0wa.py",
        ROOT / "examples/cluster_forecast_minimal.py",
        ROOT / "tests/test_boltzmann.py",
        ROOT / "tests/test_cluster_ssc_validation.py",
        ROOT / "docs/cluster_forecast.md",
        ROOT / "tools/validation/README.md",
    ]
    report["source_snapshot_sha256"] = {}
    for path in archive:
        relative = path.relative_to(ROOT)
        target = args.output / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        report["source_snapshot_sha256"][str(relative)] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
