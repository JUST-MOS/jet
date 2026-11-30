"""Compare zero-photo-z forecasts jointly and in independent redshift bins."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from jet.inference.cluster import ClusterForecast, fumagalli2024_inputs, run_cluster_forecast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_cluster_hmf import _load, _plot_contours_comparison, _summary, _with_covariance

ROOT = Path(__file__).resolve().parents[2]
EDGES = np.array([0.0, 0.2, 0.4, 0.6])
BREAKS = np.array([0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6])
FIDUCIAL = dict(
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


def _quadrature(order, edges):
    """Integrate separately across all selection and interpolation boundaries."""
    x, w = leggauss(order)
    z = np.concatenate(
        [(a + b) / 2 + (b - a) * x / 2 for a, b in zip(edges[:-1], edges[1:], strict=True)]
    )
    wz = np.concatenate([(b - a) * w / 2 for a, b in zip(edges[:-1], edges[1:], strict=True)])
    return z, wz


def _save(path, **arrays):
    """Atomically publish numerical checkpoints."""
    temp = path.with_name(path.stem + f".{os.getpid()}.npz")
    np.savez(temp, **arrays)
    temp.replace(path)


def _checkpoint(args, name, calculate):
    """Reject checkpoints from different sources, weights or references."""
    path = args.output / (name + ".npz")
    if path.exists():
        result = _load(path)
        if str(result["fingerprint"]) != args.fingerprint:
            raise ValueError(f"Stale checkpoint: {path}")
        print("Reusing", name, flush=True)
        return result
    print("Calculating", name, flush=True)
    result = calculate()
    result["fingerprint"] = args.fingerprint
    _save(path, **result)
    print("Saved", name, flush=True)
    return result


def _inputs():
    inputs = fumagalli2024_inputs()
    inputs.update(
        z_edges=EDGES,
        photoz_sigma_over_one_plus_z=0.0,
        representative_redshifts=np.array([0.1, 0.3, 0.5]),
        mass_geometry_slope_ln=np.tile(inputs["mass_geometry_slope_ln"], 3),
    )
    return inputs


def _model(args, order, model, wl=None):
    inputs = _inputs()
    if wl is not None:
        inputs["mass_covariance_ln"] = wl
    z, wz = _quadrature(order, BREAKS)
    mass = args.reference_arrays["mass"]
    wm = args.reference_arrays["logmass_weights"]
    return ClusterForecast(inputs, z, wz, mass, wm, spectral_equivalence=True, hmf_model=model)


def _calibration(args):
    """Keep the previous F24 reference noise normalization and scaling rule."""
    m = _model(args, 16, "hybrid")
    prediction = m.predict(FIDUCIAL)
    inputs = fumagalli2024_inputs()
    reference = args.reference_arrays["noise_reference_counts"]
    stat = np.tile(inputs["mass_stat_dex"], 3) * np.sqrt(
        np.tile(reference, 3) / prediction["counts"]
    )
    systematic = np.tile(inputs["mass_systematic_dex"], 3)
    wl = np.log(10.0) ** 2 * (np.diag(stat**2) + np.outer(systematic, systematic))
    return dict(
        mass_covariance_ln=wl,
        mass_stat_dex=stat,
        mass_systematic_dex=systematic,
        noise_reference_counts=reference,
        hybrid_counts=prediction["counts"],
        z=m.z,
        z_weights=m.wz,
        mass=m.mass,
        logmass_weights=m.wm,
        photoz_sigma_over_one_plus_z=0.0,
        z_edges=EDGES,
        reference_normalization="unchanged original photo-z F24-reference counts",
    )


def _mean(args, calibration):
    """Compute full and half-step Jacobians with identical mass covariance."""
    m = _model(args, args.z_order, args.model, calibration["mass_covariance_ln"])
    steps = dict(
        zip(args.reference_arrays["parameter_names"], args.reference_arrays["steps"], strict=True)
    )
    scales = dict(zip(steps, args.reference_arrays["scales"], strict=True))
    for factor, suffix in [(1.0, ""), (0.5, "_half")]:

        def calculate(factor=factor):
            result = run_cluster_forecast(
                m, FIDUCIAL, {k: v * factor for k, v in steps.items()}, scales
            )
            result.update(
                z=m.z,
                z_weights=m.wz,
                mass=m.mass,
                logmass_weights=m.wm,
                z_edges=EDGES,
                photoz_sigma_over_one_plus_z=0.0,
                safe_mass_upper=m.upper,
                mass_covariance_ln=calibration["mass_covariance_ln"],
            )
            return result

        _checkpoint(args, f"{args.model}_mean_z{args.z_order}" + suffix, calculate)
        if args.z_order != 16:
            break


def _ssc(args, calibration):
    """Compute fiducial counts-only SSC, with the old k and mask settings."""
    m = _model(args, args.z_order, args.model, calibration["mass_covariance_ln"])
    k = np.linspace(1e-5, 0.3, 2400)
    wk = np.full(k.size, k[1] - k[0])
    wk[[0, -1]] /= 2

    def calculate():
        prediction = m.predict(FIDUCIAL, with_bias=True)
        covariance = m.ssc(prediction, k, wk, lmax=64)
        return dict(
            covariance_ssc=covariance,
            counts=prediction["counts"],
            z=m.z,
            z_weights=m.wz,
            k=k,
            k_weights=wk,
            lmax=64,
            count_response_weighted=prediction["count_response_weighted"],
            auxiliary_cosmology=prediction["auxiliary_cosmology"],
            chi=prediction["chi"],
            safe_mass_upper=m.upper,
        )

    _checkpoint(args, f"{args.model}_ssc_z{args.z_order}", calculate)


def _single(result, index):
    """Marginalize seven parameters using only this bin's marginal data block."""
    chosen = np.arange(5 * index, 5 * (index + 1))
    rows = np.r_[chosen, chosen + 15]
    reduced = dict(result)
    for key in ["counts", "mean_mass"]:
        reduced[key] = result[key][chosen]
    reduced.update(
        data=result["data"][rows],
        jacobian=result["jacobian"][rows],
        z_edges=EDGES[index : index + 2],
        data_indices=np.arange(10),
    )
    reduced = _with_covariance(
        reduced,
        result["covariance_data"][np.ix_(rows, rows)],
        result["covariance_ssc"][np.ix_(rows, rows)],
    )
    reduced["min_expected_count"] = reduced["counts"].min()
    reduced["sparse_bin_indices"] = np.flatnonzero(reduced["counts"] < 20)
    for key in [
        "formula_count_fraction",
        "formula_mass_fraction",
        "actual_formula_count_fraction",
        "actual_formula_mass_fraction",
        "pure_fallback_count_fraction",
    ]:
        if key in result and np.shape(result[key]) == (15,):
            reduced[key] = result[key][chosen]
    return reduced


def _error_change(a, b):
    """Compare invertible covariances without turning singularities into bounds."""
    if str(a["rank_status"]) != "full_rank" or str(b["rank_status"]) != "full_rank":
        return None
    return (
        np.sqrt(np.diag(b["covariance_parameters"]) / np.diag(a["covariance_parameters"])) - 1
    ).tolist()


def _jacobian_change(a, b):
    """Measure column changes in the same dimensionless data metric."""
    chol = np.linalg.cholesky(a["covariance_data"])
    ja = np.linalg.solve(chol, a["jacobian"]) * a["scales"]
    jb = np.linalg.solve(chol, b["jacobian"]) * a["scales"]
    return (np.linalg.norm(jb - ja, axis=0) / np.linalg.norm(ja, axis=0)).tolist()


def _report(args, calibration):
    """Save joint and independent-bin comparisons and convergence diagnostics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results, checks = {}, {}
    for model in ["hybrid", "castro23"]:
        mean = _checkpoint(args, f"{model}_mean_z16", lambda: None)
        half = _checkpoint(args, f"{model}_mean_z16_half", lambda: None)
        fine = _checkpoint(args, f"{model}_mean_z32", lambda: None)
        ssc = _checkpoint(args, f"{model}_ssc_z32", lambda: None)
        ssc_fine = _checkpoint(args, f"{model}_ssc_z64", lambda: None)
        np.testing.assert_array_equal(
            mean["covariance_base"][15:, 15:], calibration["mass_covariance_ln"]
        )
        np.testing.assert_allclose(ssc["counts"], mean["counts"], rtol=1e-3)
        np.testing.assert_array_equal(mean["photoz_sigma_over_one_plus_z"], 0.0)
        for covariance in ["poisson", "poisson_ssc"]:
            cs = (
                ssc["covariance_ssc"]
                if covariance == "poisson_ssc"
                else np.zeros_like(mean["covariance_ssc"])
            )
            current = _with_covariance(mean, mean["covariance_base"] + cs, cs)
            other_step = _with_covariance(half, current["covariance_data"], cs)
            other_mean = _with_covariance(fine, current["covariance_data"], cs)
            cs2 = ssc_fine["covariance_ssc"] if covariance == "poisson_ssc" else cs
            other_ssc = _with_covariance(mean, mean["covariance_base"] + cs2, cs2)
            for index in [None, 0, 1, 2]:
                scope = "joint" if index is None else f"bin{index + 1}"
                r, h, q, s = [
                    v if index is None else _single(v, index)
                    for v in [current, other_step, other_mean, other_ssc]
                ]
                label = f"{model}_{covariance}_{scope}"
                r.update(
                    ssc_z=ssc["z"],
                    ssc_z_weights=ssc["z_weights"],
                    ssc_k=ssc["k"],
                    ssc_k_weights=ssc["k_weights"],
                    ssc_lmax=ssc["lmax"],
                    shared_hmf_mass_upper=mean["safe_mass_upper"],
                )
                _save(args.output / (label + ".npz"), **r)
                results[label] = r
                changes = dict(
                    step_sigma_relative=_error_change(r, h),
                    mean_quadrature_sigma_relative=_error_change(r, q),
                    ssc_quadrature_sigma_relative=_error_change(r, s),
                    step_jacobian_relative=_jacobian_change(r, h),
                    mean_quadrature_jacobian_relative=_jacobian_change(r, q),
                )
                finite_changes = [np.max(np.abs(v)) for v in changes.values() if v is not None]
                changes["numerically_stable"] = bool(max(finite_changes) < 0.01)
                checks[label] = changes
        checks[model + "_ssc_diagonal_relative"] = float(
            np.max(
                np.abs(
                    np.diag(ssc_fine["covariance_ssc"])[:15] / np.diag(ssc["covariance_ssc"])[:15]
                    - 1
                )
            )
        )
    summaries = {k: _summary(v) for k, v in results.items()}
    for covariance in ["poisson", "poisson_ssc"]:
        for scope in ["joint", "bin1", "bin2", "bin3"]:
            h, c = [results[f"{m}_{covariance}_{scope}"] for m in ["hybrid", "castro23"]]
            if all(
                str(r["rank_status"]) == "full_rank"
                and checks[f"{m}_{covariance}_{scope}"]["numerically_stable"]
                for m, r in zip(["hybrid", "castro23"], [h, c], strict=True)
            ):
                _plot_contours_comparison(
                    h,
                    c,
                    args.output / f"contours_{covariance}_{scope}.png",
                    f"Zero photo-z; {scope}; {covariance}",
                )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, covariance in zip(axes, ["poisson", "poisson_ssc"], strict=True):
        for model, color, dx in [("hybrid", "#0072B2", -0.06), ("castro23", "#D55E00", 0.06)]:
            for i, scope in enumerate(["bin1", "bin2", "bin3", "joint"]):
                s = summaries[f"{model}_{covariance}_{scope}"]
                if (
                    s["rank_status"] == "full_rank"
                    and checks[f"{model}_{covariance}_{scope}"]["numerically_stable"]
                ):
                    ax.scatter(i + dx, s["sigma"][3], color=color, label=model if i == 3 else None)
                else:
                    ax.text(
                        i + dx,
                        0.95 if model == "hybrid" else 0.85,
                        model + " unresolved",
                        rotation=90,
                        transform=ax.get_xaxis_transform(),
                        color=color,
                        va="top",
                        ha="center",
                        fontsize=8,
                    )
        ax.set(
            yscale="log",
            xticks=range(4),
            xticklabels=["0–0.2", "0.2–0.4", "0.4–0.6", "joint"],
            ylabel=r"$\sigma(w_a)$, MOR marginalized",
            title=covariance,
        )
        ax.legend()
        ax.grid(alpha=0.2)
    fig.savefig(args.output / "redshift_information.png", dpi=200)
    fig.savefig(args.output / "redshift_information.pdf")
    plt.close(fig)

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    report = dict(
        fiducial=FIDUCIAL,
        z_edges=EDGES.tolist(),
        photoz_sigma_over_one_plus_z=0.0,
        parameter_names=args.reference_arrays["parameter_names"].tolist(),
        summaries=summaries,
        convergence=checks,
        fingerprint=args.fingerprint,
        provenance=args.provenance,
        covariance_policy="same count-scaled F24 WL noise; own Poisson and counts-only SSC",
        single_bin_policy=(
            "marginal data/covariance block, seven free parameters, no priors; "
            "same HMF mass blend as joint"
        ),
        all_numerically_stable=all(
            v["numerically_stable"] for v in checks.values() if isinstance(v, dict)
        ),
    )
    (args.output / "report.json").write_text(json.dumps(clean(report), indent=2) + "\n")
    print(json.dumps(clean(report), indent=2), flush=True)


def main():
    """Run independent numerical stages or summarize all completed checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--stage", choices=["mean", "ssc", "report"], required=True)
    parser.add_argument("--model", choices=["hybrid", "castro23"], default="hybrid")
    parser.add_argument("--z-order", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.reference_arrays = _load(args.reference)
    from jet.emulator.emulator import resolve_weights_path

    files = sorted((ROOT / "jet").rglob("*.py")) + [
        Path(__file__),
        Path(__file__).with_name("compare_cluster_hmf.py"),
    ]
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    weights = {
        name: hashlib.sha256(resolve_weights_path(name).read_bytes()).hexdigest()
        for name in ["hmf_rockstar_m200m.gp.npz", "pklin.gp.npz", "pknn_ratio.gp.npz"]
    }
    args.provenance = dict(
        source_sha256=sources,
        weight_sha256=weights,
        reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    args.fingerprint = hashlib.sha256(
        json.dumps(args.provenance, sort_keys=True).encode()
    ).hexdigest()
    calibration = _checkpoint(args, "calibration", lambda: _calibration(args))
    if args.stage == "mean":
        _mean(args, calibration)
    elif args.stage == "ssc":
        _ssc(args, calibration)
    else:
        _report(args, calibration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
