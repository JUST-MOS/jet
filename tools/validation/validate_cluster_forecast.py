"""Validate the conditional synthetic cluster benchmark and write diagnostic figures."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import xlogy
from scipy.stats import chi2

from jet.cosmology import cosmo_parameter_spec
from jet.inference.cluster import (
    ClusterForecast,
    cosmology_vector,
    fumagalli2024_inputs,
    run_cluster_forecast,
)
from jet.inference.fisher import gaussian_information, parameter_covariance
from jet.inference.ssc import cap_power


def _build(config, factor=1):
    z, wz = [], []
    x, w = leggauss(config["z_order"] * factor)
    for lo, hi in zip(config["z_breaks"][:-1], config["z_breaks"][1:], strict=True):
        z.extend((hi - lo) * x / 2 + (lo + hi) / 2)
        wz.extend(w * (hi - lo) / 2)
    x, w = leggauss(config["mass_order"] * factor)
    lo, hi = np.log(config["mass_range"])
    inputs = fumagalli2024_inputs()
    inputs.update(config.get("survey", {}))
    return ClusterForecast(
        inputs,
        z,
        wz,
        np.exp((hi - lo) * x / 2 + (lo + hi) / 2),
        w * (hi - lo) / 2,
        transition_dex=config["transition_dex"],
    )


def _summary(information, names, scales, fiducial):
    result = {
        "parameter_names": list(names),
        "interpretation": "local_information_only_no_emulator_box_prior",
    }
    try:
        covariance = parameter_covariance(information, scales)
    except np.linalg.LinAlgError:
        result["rank_status"] = "unresolved_rank"
        return result
    result.update(rank_status="full_rank", sigma=np.sqrt(np.diag(covariance)).tolist())
    if "Omega_m" in names and "sigma8" in names:
        indices = [list(names).index(name) for name in ("Omega_m", "sigma8")]
        c = covariance[np.ix_(indices, indices)]
        om, s8 = fiducial["Omega_m"], fiducial["sigma8"]
        gradient = np.array([s8 / (2 * np.sqrt(0.3 * om)), np.sqrt(om / 0.3)])
        result.update(
            target_covariance=c.tolist(),
            fom=float(1 / np.sqrt(np.linalg.det(c))),
            sigma_S8=float(np.sqrt(gradient @ c @ gradient)),
            optimal_alpha=float(-om / s8 * c[0, 1] / c[0, 0]),
        )
    return result


def _likelihood_check(model, config, results, output):
    fiducial = dict(config["fiducial"])
    native = cosmology_vector(
        {
            k: v
            for k, v in fiducial.items()
            if k in set(cosmo_parameter_spec().names) | {"sigma8", "Omega_m"}
        }
    )
    fiducial.pop("Omega_m")
    fiducial.pop("sigma8")
    fiducial.update(zip(cosmo_parameter_spec().names, native[0], strict=True))
    base = results["poisson"]
    indices = [base["parameter_names"].tolist().index(name) for name in ("lnA", "B")]
    centre = np.array([fiducial["lnA"], fiducial["B"]])
    covariances = {
        mode: parameter_covariance(
            result["fisher_total"][np.ix_(indices, indices)], result["scales"][indices]
        )
        for mode, result in results.items()
    }
    extent = np.max([np.sqrt(np.diag(c)) for c in covariances.values()], axis=0) * 5
    axes = [np.linspace(c - e, c + e, 51) for c, e in zip(centre, extent, strict=True)]
    points = np.array(np.meshgrid(*axes, indexing="ij")).reshape(2, -1).T
    means = []
    for point in points:
        p = dict(fiducial, lnA=point[0], B=point[1])
        means.append(model.predict(p)["data"])
    means = np.asarray(means)
    checks = {}
    n = base["counts"].size
    for mode, result in results.items():
        residual = means - result["data"]
        if mode == "poisson":
            count_loglike = np.sum(
                xlogy(result["counts"], means[:, :n] / result["counts"])
                - (means[:, :n] - result["counts"]),
                axis=1,
            )
            wl = result["covariance_data"][n:, n:]
            ll = count_loglike - 0.5 * np.einsum(
                "ni,ij,nj->n", residual[:, n:], np.linalg.inv(wl), residual[:, n:]
            )
        else:
            ll = -0.5 * np.einsum(
                "ni,ij,nj->n", residual, np.linalg.inv(result["covariance_data"]), residual
            )
        probability = np.exp(ll - ll.max())
        weights = np.ones((51, 51))
        weights[[0, -1], :] *= 0.5
        weights[:, [0, -1]] *= 0.5
        probability *= weights.ravel()
        probability /= probability.sum()
        mean = probability @ points
        centred = points - mean
        covariance = (centred * probability[:, None]).T @ centred
        edge = np.zeros((51, 51), bool)
        edge[[0, -1], :] = True
        edge[:, [0, -1]] = True
        fractional = np.sqrt(np.diag(covariance) / np.diag(covariances[mode])) - 1
        checks[mode] = dict(
            parameters=["lnA", "B"],
            cosmology_and_other_MOR="fixed",
            relative_width_change=fractional.tolist(),
            mean_offset_in_fisher_sigma=(
                (mean - centre) / np.sqrt(np.diag(covariances[mode]))
            ).tolist(),
            edge_probability=float(probability[edge.ravel()].sum()),
            passed=bool(
                np.max(np.abs(fractional)) < 0.1 and probability[edge.ravel()].sum() < 0.001
            ),
        )
        np.savez(
            output / f"likelihood_{mode}.npz",
            axis0=axes[0],
            axis1=axes[1],
            loglike=ll.reshape(51, 51),
            fisher_covariance=covariances[mode],
            grid_covariance=covariance,
            centre=centre,
        )
    return checks


def _plots(results, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    angle = np.linspace(0, 2 * np.pi, 250)
    for mode, result in results.items():
        centre = result["fiducial"][:2]
        for label, indices, style in (
            ("MOR marginalized", np.arange(len(result["fiducial"])), "-"),
            ("MOR fixed", np.arange(2), "--"),
        ):
            cov = parameter_covariance(
                result["fisher_total"][np.ix_(indices, indices)], result["scales"][indices]
            )[:2, :2]
            val, vec = np.linalg.eigh(cov)
            curve = centre[:, None] + vec @ (
                np.sqrt(val * chi2.ppf(0.68, 2))[:, None] * np.array([np.cos(angle), np.sin(angle)])
            )
            ax.plot(*curve, linestyle=style, label=f"{mode}: {label}")
    ax.set(
        xlabel=r"$\Omega_m$",
        ylabel=r"$\sigma_8$",
        title="Conditional synthetic forecast (68% Gaussian contours)",
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "forecast.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, mode in zip(axes, results, strict=True):
        grid = np.load(output / f"likelihood_{mode}.npz")
        x, y = np.meshgrid(grid["axis0"], grid["axis1"], indexing="ij")
        ax.contour(x, y, -2 * grid["loglike"], levels=chi2.ppf([0.68, 0.95], 2), colors="C0")
        delta = np.stack([x - grid["centre"][0], y - grid["centre"][1]], axis=-1)
        quadratic = np.einsum(
            "...i,ij,...j->...", delta, np.linalg.inv(grid["fisher_covariance"]), delta
        )
        ax.contour(x, y, quadratic, levels=chi2.ppf([0.68, 0.95], 2), colors="C1", linestyles="--")
        ax.set(xlabel="lnA", ylabel="B", title=mode)
    fig.suptitle("Fixed cosmology: exact model likelihood (blue) / local Fisher (orange)")
    fig.tight_layout()
    fig.savefig(output / "likelihood_check.png", dpi=180)
    plt.close(fig)


def main():
    """Run acceptance checks; preserve failed checks in the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "examples" / "cluster_forecast.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all", action="store_true", dest="all_checks")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    required = ["Omega_m", "sigma8", "lnA", "B", "scatter"]
    if list(config["steps"]) != required or config.get("prior_precision") is not None:
        raise ValueError(
            "this validation suite requires the ordered five-parameter, no-prior "
            "benchmark; use cluster_forecast.py for arbitrary configurations"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    model = _build(config)
    np.savez(
        args.output / "quadrature.npz",
        z=model.z,
        z_weights=model.wz,
        mass=model.mass,
        logmass_weights=model.wm,
    )
    k = np.linspace(*config["k_range"], config["k_nodes"])
    wk = np.full(k.size, k[1] - k[0])
    wk[[0, -1]] /= 2
    fid = config["fiducial"]
    names = list(config["steps"])
    scales = np.array([config["scales"][name] for name in names])

    def run(current=model, point=fid, step_factor=1.0, include=False):
        return run_cluster_forecast(
            current,
            point,
            {name: step * step_factor for name, step in config["steps"].items()},
            config["scales"],
            include_ssc=include,
            k=k,
            k_weights=wk,
            lmax=config["lmax"],
            bounds=config.get("bounds"),
            prior_precision=config.get("prior_precision"),
        )

    results = {}
    report = {
        "scope": "synthetic_MOR_hybrid_HMF_literature_Omega_m_only_WL",
        "configuration": config,
        "probes": {},
        "scatter_priors": {},
        "MOR_centres": {},
    }

    def save():
        (args.output / "validation.json").write_text(json.dumps(report, indent=2))

    for mode, include in (("poisson", False), ("poisson_ssc", True)):
        r = run(include=include)
        results[mode] = r
        np.savez(args.output / f"{mode}.npz", **r)
        report["probes"][mode] = {
            probe: _summary(r[key], names, scales, fid)
            for probe, key in (
                ("counts", "fisher_counts"),
                ("wl", "fisher_wl"),
                ("joint", "fisher_total"),
            )
        }
        report["scatter_priors"][mode] = {}
        for width in (0.1, 0.05, 0.02):
            prior = np.zeros((len(names), len(names)))
            prior[names.index("scatter"), names.index("scatter")] = 1 / width**2
            report["scatter_priors"][mode][str(width)] = _summary(
                r["fisher_data"] + prior, names, scales, fid
            )
        fixed = r["fisher_data"][:2, :2]
        report["probes"][mode]["fixed_MOR"] = _summary(fixed, names[:2], scales[:2], fid)
        save()
        print("baseline", mode, flush=True)
    report["likelihood"] = _likelihood_check(model, config, results, args.output)
    save()
    print("likelihood", report["likelihood"], flush=True)
    base = results["poisson"]
    base_summary = _summary(base["fisher_total"], names, scales, fid)
    report["convergence"] = {}
    for label, factor, current in (
        ("half_step", 0.5, model),
        ("larger_step", 1.5, model),
        ("double_quadrature", 1.0, _build(config, 2)),
    ):
        r = run(current=current, step_factor=factor)
        np.savez(args.output / f"convergence_{label}.npz", **r)
        check = _summary(r["fisher_total"], names, scales, fid)
        check["relative_sigma_change"] = (
            np.array(check["sigma"][:2]) / np.array(base_summary["sigma"][:2]) - 1
        ).tolist()
        check["relative_fom_change"] = check["fom"] / base_summary["fom"] - 1
        check["max_count_change"] = float(np.max(np.abs(r["counts"] / base["counts"] - 1)))
        check["max_mass_change"] = float(np.max(np.abs(r["mean_mass"] / base["mean_mass"] - 1)))
        check["passed"] = bool(
            np.max(np.abs(check["relative_sigma_change"])) < 0.02
            and abs(check["relative_fom_change"]) < 0.05
            and check["max_count_change"] < 0.001
            and check["max_mass_change"] < 0.001
        )
        report["convergence"][label] = check
        save()
        print("convergence", label, check, flush=True)
    for name, values in (
        ("lnA", (fid["lnA"] - 0.1, fid["lnA"] + 0.1)),
        ("B", (fid["B"] * 0.9, fid["B"] * 1.1)),
        ("scatter", (0.15, 0.35)),
    ):
        for value in values:
            point = dict(fid)
            point[name] = value
            r = run(point=point)
            report["MOR_centres"][f"{name}={value}"] = _summary(
                r["fisher_total"], names, scales, point
            )
            save()
            print("MOR", name, value, r["rank_status"], flush=True)
    report["assumption_sensitivity"] = {}
    original_photoz = model.inputs["photoz_sigma_over_one_plus_z"]
    for photoz in (0.8 * original_photoz, 1.2 * original_photoz):
        model.inputs["photoz_sigma_over_one_plus_z"] = photoz
        r = run()
        report["assumption_sensitivity"][f"photoz={photoz}"] = _summary(
            r["fisher_total"], names, scales, fid
        )
    model.inputs["photoz_sigma_over_one_plus_z"] = original_photoz
    r = results["poisson_ssc"]
    for bias_scale in (0.9, 1.1):
        info = gaussian_information(
            r["jacobian"], r["covariance_base"] + bias_scale**2 * r["covariance_ssc"]
        )
        report["assumption_sensitivity"][f"bias_scale={bias_scale}"] = _summary(
            info, names, scales, fid
        )
    cl = cap_power(model.area / 2, config["lmax"]) * 4
    cl[1::2] = 0
    model.inputs["mask_power"] = cl
    mask_result = run(include=True)
    report["assumption_sensitivity"]["two_antipodal_caps"] = _summary(
        mask_result["fisher_total"], names, scales, fid
    )
    model.inputs.pop("mask_power")
    report["ssc_psd_increment_min_eigenvalue"] = float(
        np.linalg.eigvalsh(
            results["poisson_ssc"]["covariance_parameters"] - base["covariance_parameters"]
        ).min()
    )
    _plots(results, args.output)
    save()
    if args.all_checks:
        import sys

        for filename in ("validate_cluster_coordinates.py", "validate_cluster_mocks.py"):
            command = [
                sys.executable,
                str(Path(__file__).with_name(filename)),
                "--output",
                str(args.output),
            ]
            if filename == "validate_cluster_coordinates.py":
                command.extend(["--config", str(args.config)])
            subprocess.run(command, check=True)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parents[2] / "examples" / "cluster_forecast.py"),
                "--output",
                str(args.output / "tail"),
                "--config",
                str(args.config),
                "--tail-sensitivity",
            ],
            check=True,
        )
    passed = all(check["passed"] for check in report["convergence"].values())
    passed &= all(check["passed"] for check in report["likelihood"].values())
    report["acceptance_status"] = "passed" if passed else "failed_checks_preserved"
    save()
    print("complete", args.output, report["acceptance_status"], flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
