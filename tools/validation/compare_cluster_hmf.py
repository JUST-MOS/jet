"""Compare hybrid and recalibrated Castro23 forecasts at the DESI example point."""

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from jet.inference.cluster import ClusterForecast, fumagalli2024_inputs, run_cluster_forecast
from jet.inference.fisher import gaussian_information, parameter_covariance

ROOT = Path(__file__).resolve().parents[2]


def _load(path):
    """Load array-only artifacts."""
    with np.load(path) as arrays:
        return dict(arrays)


def _checkpoint(path, fingerprint, calculate):
    """Reuse only matching physics and comparison inputs."""
    if path.exists():
        result = _load(path)
        if str(result["comparison_fingerprint"]) != fingerprint:
            raise ValueError(f"stale checkpoint: {path}")
        print("Reusing", path.name, flush=True)
        return result
    result = calculate()
    result["comparison_fingerprint"] = fingerprint
    np.savez(path, **result)
    print("Saved", path.name, flush=True)
    return result


def _with_covariance(mean, covariance, ssc):
    """Recompute mean-only information and all parameter diagnostics."""
    result = dict(mean)
    n = mean["counts"].size
    information = gaussian_information(mean["jacobian"], covariance)
    try:
        parameters = parameter_covariance(information, mean["scales"])
        rank = "full_rank"
    except np.linalg.LinAlgError:
        parameters = np.full_like(information, np.nan)
        rank = "unresolved_rank"
    singular = np.linalg.svd(
        np.linalg.solve(np.linalg.cholesky(covariance), mean["jacobian"]) * mean["scales"],
        compute_uv=False,
    )
    result.update(
        covariance_base=covariance - ssc,
        covariance_data=covariance,
        covariance_ssc=ssc,
        fisher_total=information,
        fisher_data=information,
        covariance_parameters=parameters,
        rank_status=rank,
        fisher_counts=gaussian_information(mean["jacobian"][:n], covariance[:n, :n]),
        fisher_wl=gaussian_information(mean["jacobian"][n:], covariance[n:, n:]),
        include_ssc=bool(np.any(ssc)),
        singular_values=singular,
        data_rank=int(np.count_nonzero(singular > 1e-5 * singular[0])),
    )
    return result


def _summary(result):
    """Summarize marginalized cosmological and MOR errors."""
    cov = result["covariance_parameters"]
    return dict(
        rank_status=str(result["rank_status"]),
        sigma=np.sqrt(np.diag(cov)).tolist(),
        dark_energy_fom=float(1 / np.sqrt(np.linalg.det(cov[2:4, 2:4]))),
    )


def _plot_contours_comparison(hybrid, formula, path, title):
    """Overlay four cosmological marginals after the full seven-parameter inverse."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from scipy.stats import chi2

    point = hybrid["fiducial"][:4]
    results = [hybrid, formula]
    colors = ["#0072B2", "#D55E00"]
    labels = [r"$\Omega_m$", r"$\sigma_8$", r"$w_0$", r"$w_a$"]
    sigma = np.stack([np.sqrt(np.diag(r["covariance_parameters"]))[:4] for r in results])
    width = 3 * sigma.max(axis=0)
    angle = np.linspace(0, 2 * np.pi, 240)
    circle = np.array([np.cos(angle), np.sin(angle)])
    fig, axes = plt.subplots(4, 4, figsize=(10, 10), squeeze=False)
    for row in range(4):
        for col in range(4):
            ax = axes[row, col]
            if col > row:
                ax.set_visible(False)
                continue
            ax.set_xlim(point[col] - width[col], point[col] + width[col])
            for which, (result, color) in enumerate(zip(results, colors, strict=True)):
                cov = result["covariance_parameters"]
                if row == col:
                    x = np.linspace(*ax.get_xlim(), 240)
                    sd = sigma[which, col]
                    ax.plot(
                        x,
                        np.exp(-0.5 * ((x - point[col]) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd),
                        color=color,
                    )
                    ax.set_yticks([])
                else:
                    block = cov[np.ix_([col, row], [col, row])]
                    values, vectors = np.linalg.eigh(block)
                    for probability, alpha in [(0.95, 0.07), (0.68, 0.14)]:
                        curve = point[[col, row], None] + vectors @ (
                            np.sqrt(values * chi2.ppf(probability, 2))[:, None] * circle
                        )
                        ax.fill(*curve, color=color, alpha=alpha)
                        ax.plot(*curve, color=color, lw=1.0)
                    ax.set_ylim(point[row] - width[row], point[row] + width[row])
                    ax.yaxis.set_major_locator(MaxNLocator(3))
                    if col == 0:
                        ax.set_ylabel(labels[row])
                    else:
                        ax.tick_params(labelleft=False)
            if row == col:
                ax.set_title(f"sigma: {sigma[0, col]:.3g} / {sigma[1, col]:.3g}", fontsize=9)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.tick_params(labelsize=8)
            if row == 3:
                ax.set_xlabel(labels[col])
            else:
                ax.tick_params(labelbottom=False)
    fig.legend(
        [Line2D([], [], color=c, lw=2) for c in colors],
        ["Hybrid: HMF emulator + tail", "Recalibrated Castro23-only"],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.9),
        frameon=False,
        fontsize=10,
    )
    fig.suptitle(
        title + "\nSame survey and WL mass errors; MOR marginalized; 68% / 95%", fontsize=13
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for extension in ["png", "pdf"]:
        fig.savefig(path.with_suffix("." + extension), dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plots(output, base, base_ssc, castro, formula_ssc):
    """Plot cosmological constraints, fiducial observables and raw HMF responses."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for mode, a, b in [("poisson", base, castro), ("poisson_ssc", base_ssc, formula_ssc)]:
        if str(b["rank_status"]) == "full_rank":
            _plot_contours_comparison(
                a,
                b,
                output / f"contours_{mode}",
                "Hybrid vs Castro23-only: " + mode.replace("_", " + "),
            )
    _plot_hmf_derivatives(output)
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), layout="constrained")
    n = base["counts"].size
    errors = np.sqrt(np.diag(base_ssc["covariance_data"]))
    for iz in range(3):
        ind = np.arange(5 * iz, 5 * (iz + 1))
        for col in range(2):
            ax = axes[iz, col]
            ii = ind if col == 0 else n + ind
            a, b = base["data"][ii], castro["data"][ii]
            err = errors[ii]
            if col == 1:
                a, b, err = 14 + a / np.log(10), 14 + b / np.log(10), err / np.log(10)
            ax.errorbar(
                np.arange(5),
                a,
                yerr=err,
                fmt="o-",
                color="#0072B2",
                label="Hybrid; reference SSC errors",
            )
            ax.plot(np.arange(5), b, "s--", color="#D55E00", label="Castro23-only")
            ax.set(
                xlabel="Richness bin index",
                title=f"z in [{base['z_edges'][iz]:g},{base['z_edges'][iz + 1]:g}]",
            )
            ax.set_ylabel("Counts" if col == 0 else r"$\log_{10}[M_{\rm WL}/(M_\odot/h)]$")
            if col == 0:
                ax.set_yscale("log")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Predictions at the common fiducial; no model refit")
    for ext in ["png", "pdf"]:
        fig.savefig(output / f"observables_comparison.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_hmf_derivatives(output):
    """Plot both HMF response definitions from a common stencil artifact."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    d = _load(output / "hmf_derivatives_comparison.npz")
    colors = ["#0072B2", "#D55E00", "#009E73"]
    labels = [r"\Omega_m", r"\sigma_8", r"w_0", r"w_a"]
    for kind, fields in [
        ("logarithmic", ("hybrid", "castro23")),
        ("absolute", ("hybrid_absolute", "castro23_absolute")),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        for i, ax in enumerate(axes.ravel()):
            ax.axvspan(*d["transition_bounds"], color="#F2CC8F", alpha=0.35)
            for iz, _zz in enumerate(d["redshifts"]):
                for field, style in zip(fields, ["-", "--"], strict=True):
                    ax.plot(d["mass"], d[field][iz, :, i], color=colors[iz], ls=style, lw=1.8)
            ax.set(
                xscale="log",
                xlim=(d["mass"][0], d["mass"][-1]),
                xlabel=r"$M_{200m}\ [M_\odot/h]$",
                title=r"$\theta=" + labels[i] + "$",
            )
            if kind == "absolute":
                values = np.concatenate([d[f][:, :, i].ravel() for f in fields])
                if np.min(values) > 0:
                    ax.set_yscale("log")
                    ax.set_ylim(np.min(values) * 0.7, np.max(values) * 1.4)
                else:
                    ax.set_yscale("symlog", linthresh=np.max(np.abs(values)) * 1e-5)
                    ax.set_ylim(np.min(values) * 1.4, np.max(values) * 1.4)
                ax.set_ylabel(
                    r"$\partial\phi/\partial " + labels[i] + "$\n" + r"$[(h/\mathrm{Mpc})^3]$"
                )
            else:
                ax.set_ylabel(r"$\partial\ln\phi/\partial " + labels[i] + "$")
            ax.axhline(0, color=".5", lw=0.7)
            ax.grid(alpha=0.15)
        handles = [
            Line2D([], [], color=c, lw=2, label=rf"$z={zz:.2f}$")
            for c, zz in zip(colors, d["redshifts"], strict=True)
        ]
        handles += [
            Line2D([], [], color=".25", ls="-", label="Hybrid"),
            Line2D([], [], color=".25", ls="--", label="Castro23-only"),
            Patch(facecolor="#F2CC8F", alpha=0.35, label="Hybrid transition"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
        fig.suptitle(
            "HMF derivative comparison: "
            + kind
            + "\n"
            + r"$\Omega_m=0.31,\ \sigma_8=0.81,\ w_0=-0.42,\ w_a=-1.75$"
            + "\nSame spectral-equivalence mapping; other forecast coordinates fixed",
            fontsize=12,
        )
        for ext in ["png", "pdf"]:
            fig.savefig(output / f"hmf_derivatives_{kind}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main():
    """Hold survey and mass noise fixed while changing the HMF prediction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-ssc", type=Path, required=True)
    parser.add_argument("--ssc-responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hmf-stencils", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base, base_ssc = _load(args.reference), _load(args.reference_ssc)
    accepted = _load(args.ssc_responses)
    names = base["parameter_names"].tolist()
    expected = ["Omega_m", "sigma8", "w0", "wa", "lnA", "B", "scatter"]
    if names != expected or np.any(base["fisher_prior"]):
        raise ValueError("the comparison requires the seven-parameter, no-prior benchmark")
    fiducial = dict(
        Omegab=0.049,
        Omega_m=0.31,
        H0=67.66,
        ns=0.9665,
        sigma8=0.81,
        w0=-0.42,
        wa=-1.75,
        mnu=0.06,
        lnA=np.log(19.484),
        B=0.6485,
        C=0.0,
        scatter=0.25,
    )
    np.testing.assert_array_equal(base["fiducial"], [fiducial[name] for name in names])
    np.testing.assert_array_equal(base_ssc["fiducial"], base["fiducial"])
    np.testing.assert_array_equal(base_ssc["jacobian"], base["jacobian"])
    from jet.emulator.emulator import resolve_weights_path

    weights = {
        name: hashlib.sha256(resolve_weights_path(name).read_bytes()).hexdigest()
        for name in ("hmf_rockstar_m200m.gp.npz", "pklin.gp.npz", "pknn_ratio.gp.npz")
    }
    provenance_path = args.reference_ssc.parent / "report.json"
    if provenance_path.exists():
        reference_weights = json.loads(provenance_path.read_text())["weight_sha256"]
        for name, digest in weights.items():
            if reference_weights[name] != digest:
                raise ValueError(f"reference weight mismatch: {name}")
    sources = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT / "jet").rglob("*.py"))
    }
    reference_hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in [
            ("poisson", args.reference),
            ("ssc", args.reference_ssc),
            ("responses", args.ssc_responses),
        ]
    }
    fingerprint = hashlib.sha256(
        json.dumps([sources, weights, reference_hashes], sort_keys=True).encode()
    ).hexdigest()
    n = base["counts"].size
    wl = base["covariance_base"][n:, n:]
    inputs = fumagalli2024_inputs()
    inputs.update(
        z_edges=base["z_edges"],
        mass_geometry_slope_ln=np.tile(inputs["mass_geometry_slope_ln"], 3),
        mass_covariance_ln=wl.copy(),
    )
    model = ClusterForecast(
        inputs,
        base["z"],
        base["z_weights"],
        base["mass"],
        base["logmass_weights"],
        spectral_equivalence=True,
        hmf_model="castro23",
    )
    steps = dict(zip(names, base["steps"], strict=True))
    scales = dict(zip(names, base["scales"], strict=True))

    def calculate(factor):
        print("Calculating Castro23 mean/Jacobian; step factor", factor, flush=True)
        result = run_cluster_forecast(
            model, fiducial, {k: factor * v for k, v in steps.items()}, scales
        )
        result.update(
            z=model.z,
            z_weights=model.wz,
            mass=model.mass,
            logmass_weights=model.wm,
            z_edges=inputs["z_edges"],
            mass_covariance_ln=wl,
            reference_mass_noise="identical hybrid benchmark",
            mapping_method="same per-redshift spectral equivalence in both HMF modes",
        )
        return result

    castro = _checkpoint(args.output / "castro23_poisson.npz", fingerprint, lambda: calculate(1.0))
    half = _checkpoint(args.output / "castro23_half_steps.npz", fingerprint, lambda: calculate(0.5))
    chol = np.linalg.cholesky(castro["covariance_data"])
    j0 = np.linalg.solve(chol, castro["jacobian"]) * castro["scales"]
    j1 = np.linalg.solve(chol, half["jacobian"]) * castro["scales"]
    convergence = dict(
        jacobian_column_relative=(
            np.linalg.norm(j1 - j0, axis=0) / np.linalg.norm(j0, axis=0)
        ).tolist(),
        sigma_relative=(
            np.sqrt(
                np.diag(half["covariance_parameters"]) / np.diag(castro["covariance_parameters"])
            )
            - 1
        ).tolist(),
    )
    np.testing.assert_array_equal(castro["covariance_base"][n:, n:], wl)
    np.testing.assert_allclose(castro["actual_formula_count_fraction"], 1.0, rtol=1e-13)
    k = np.linspace(1e-5, 0.3, 2400)
    wk = np.full(k.size, k[1] - k[0])
    wk[[0, -1]] /= 2

    def ssc_snapshot(z_order):
        if z_order == 32:
            z, wz = accepted["z"], accepted["wz"]
        else:
            sys.path.insert(0, str(ROOT / "examples"))
            example = importlib.import_module("cluster_forecast_w0wa")
            edges = np.array(
                [0.0001, 0.025, 0.1, 0.175, 0.2, 0.25, 0.3, 0.375, 0.4, 0.5, 0.6, 0.625, 0.75]
            )
            z, wz = example._quadrature(z_order, edges)
        m = ClusterForecast(
            inputs,
            z,
            wz,
            base["mass"],
            base["logmass_weights"],
            spectral_equivalence=True,
            hmf_model="castro23",
        )
        print("Calculating Castro23 SSC responses at z-order", z_order, flush=True)
        prediction = m.predict(fiducial, with_bias=True)
        ssc = m.ssc(prediction, k, wk, lmax=64)
        return dict(
            covariance_ssc=ssc,
            counts=prediction["counts"],
            mean_mass=prediction["mean_mass"],
            z=z,
            wz=wz,
            count_response_weighted=prediction["count_response_weighted"],
            logmass_response_weighted=prediction["logmass_response_weighted"],
            auxiliary_cosmology=prediction["auxiliary_cosmology"],
            chi=prediction["chi"],
            native_cosmology=prediction["native_cosmology"],
        )

    s32 = _checkpoint(args.output / "castro23_ssc_z32.npz", fingerprint, lambda: ssc_snapshot(32))
    s64 = _checkpoint(args.output / "castro23_ssc_z64.npz", fingerprint, lambda: ssc_snapshot(64))
    np.testing.assert_allclose(s32["counts"], castro["counts"], rtol=1e-3)
    ff_ssc = _with_covariance(
        castro, castro["covariance_base"] + s32["covariance_ssc"], s32["covariance_ssc"]
    )
    ff_ssc.update(ssc_z=s32["z"], ssc_z_weights=s32["wz"], ssc_k=k, ssc_k_weights=wk, ssc_lmax=64)
    fine = _with_covariance(
        castro, castro["covariance_base"] + s64["covariance_ssc"], s64["covariance_ssc"]
    )
    ff_half_ssc = _with_covariance(half, ff_ssc["covariance_data"], s32["covariance_ssc"])
    fixed0 = _with_covariance(
        castro, base["covariance_data"], np.zeros_like(base["covariance_ssc"])
    )
    fixedssc = _with_covariance(castro, base_ssc["covariance_data"], base_ssc["covariance_ssc"])
    for label, result in [
        ("castro23_poisson_ssc", ff_ssc),
        ("castro23_reference_covariance_poisson", fixed0),
        ("castro23_reference_covariance_ssc", fixedssc),
    ]:
        result["comparison_fingerprint"] = fingerprint
        np.savez(args.output / f"{label}.npz", **result)
    # Verify the default hybrid still reproduces the saved HMF derivative stencils.
    from jet.inference.cluster import forecast_hmf

    previous_path = args.hmf_stencils
    previous = _load(previous_path)
    np.testing.assert_array_equal(previous["fiducial"], base["fiducial"][:4])
    np.testing.assert_array_equal(previous["parameter_names"], base["parameter_names"][:4])
    np.testing.assert_equal(previous["transition_bounds"][1], model.upper)
    from jet.emulator.hmf import HMFEmulator, castro23_dndlnM

    hmf = HMFEmulator.load()
    original = previous["hmf_fiducial"]
    baseline_index = int(
        np.flatnonzero(np.all(previous["evaluated_parameters"] == previous["fiducial"], axis=1))[0]
    )
    native_aux = previous["evaluated_auxiliary"][baseline_index]
    reproduced = np.stack(
        [
            forecast_hmf(
                theta,
                [zz],
                previous["mass"],
                hmf=hmf,
                safe_mass_upper=previous["transition_bounds"][1],
            )["dndlnM"][0]
            for theta, zz in zip(native_aux, previous["redshifts"], strict=True)
        ]
    )
    np.testing.assert_array_equal(reproduced, original)
    phi_formula = []
    for rows in previous["evaluated_auxiliary"]:
        phi_formula.append(
            np.stack(
                [
                    castro23_dndlnM(theta[None, :], z=[zz], M=previous["mass"])[0, 0]
                    for theta, zz in zip(rows, previous["redshifts"], strict=True)
                ]
            )
        )
    phi_formula = np.stack(phi_formula)

    def derivative(column, step, logarithmic):
        values = []
        for offset in [-2, -1, 1, 2]:
            x = previous["fiducial"].copy()
            x[column] += offset * step
            ii = np.flatnonzero(
                np.all(np.isclose(previous["evaluated_parameters"], x, rtol=0, atol=1e-14), axis=1)
            )
            if ii.size != 1:
                raise ValueError("ambiguous HMF derivative stencil")
            value = phi_formula[int(ii[0])]
            values.append(np.log(value) if logarithmic else value)
        return (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * step)

    raw = np.stack([derivative(i, h, False) for i, h in enumerate(previous["steps"])], axis=-1)
    logs = np.stack([derivative(i, h, True) for i, h in enumerate(previous["steps"])], axis=-1)
    logs_half = np.stack(
        [derivative(i, h / 2, True) for i, h in enumerate(previous["steps"])], axis=-1
    )
    np.savez(
        args.output / "hmf_derivatives_comparison.npz",
        mass=previous["mass"],
        redshifts=previous["redshifts"],
        parameter_names=previous["parameter_names"],
        steps=previous["steps"],
        hybrid=previous["derivative_ln_hmf"],
        castro23=logs,
        castro23_half=logs_half,
        hybrid_absolute=previous["derivative_dndlnM"],
        castro23_absolute=raw,
        hybrid_hmf=original,
        castro23_hmf=phi_formula[baseline_index],
        transition_bounds=previous["transition_bounds"],
    )
    summaries = {
        "hybrid_poisson": _summary(base),
        "castro23_poisson": _summary(castro),
        "hybrid_poisson_ssc": _summary(base_ssc),
        "castro23_poisson_ssc": _summary(ff_ssc),
        "castro23_reference_covariance_poisson": _summary(fixed0),
        "castro23_reference_covariance_ssc": _summary(fixedssc),
    }
    ssc_diagonal = float(
        np.max(np.abs(np.diag(s64["covariance_ssc"])[:n] / np.diag(s32["covariance_ssc"])[:n] - 1))
    )
    ssc_sigma = (
        np.sqrt(np.diag(fine["covariance_parameters"]) / np.diag(ff_ssc["covariance_parameters"]))
        - 1
    )
    half_ssc_sigma = (
        np.sqrt(
            np.diag(ff_half_ssc["covariance_parameters"]) / np.diag(ff_ssc["covariance_parameters"])
        )
        - 1
    )
    log_error = np.max(np.abs(logs - logs_half), axis=1) / np.max(np.abs(logs_half), axis=1)
    report = dict(
        parameter_names=names,
        fiducial=fiducial,
        summaries=summaries,
        controlled_configuration=(
            "same mass covariance, survey, selection, free parameters and SE mapping"
        ),
        covariance_policy=(
            "own fiducial Poisson variance and own counts-only SSC; "
            "fixed-reference controls also saved"
        ),
        convergence=convergence,
        ssc_redshift_diagonal_max_relative=ssc_diagonal,
        ssc_redshift_sigma_relative=ssc_sigma.tolist(),
        half_step_sigma_relative_with_ssc=half_ssc_sigma.tolist(),
        hmf_derivative_half_step_max_relative=float(np.max(log_error)),
        count_relative=(castro["counts"] / base["counts"] - 1).tolist(),
        mean_mass_relative=(castro["mean_mass"] / base["mean_mass"] - 1).tolist(),
        unchanged_hybrid_hmf_bitwise=True,
        source_sha256=sources,
        weight_sha256=weights,
        reference_sha256=reference_hashes,
        comparison_fingerprint=fingerprint,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        git_status=subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
    )
    report["passed"] = bool(
        all(v["rank_status"] == "full_rank" for v in summaries.values())
        and np.max(convergence["jacobian_column_relative"]) < 0.01
        and np.max(np.abs(convergence["sigma_relative"])) < 0.01
        and ssc_diagonal < 0.01
        and np.max(np.abs(ssc_sigma)) < 0.01
        and np.max(np.abs(half_ssc_sigma)) < 0.01
        and np.max(log_error) < 0.01
    )
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    _plots(args.output, base, base_ssc, castro, ff_ssc)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
