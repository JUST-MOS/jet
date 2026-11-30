"""Multi-redshift dark-energy Fisher forecast using spectral equivalence.

Run from the repository root:
    python examples/cluster_forecast_w0wa.py --output /tmp/cluster-w0wa
    python examples/cluster_forecast_w0wa.py --include-ssc --output /tmp/cluster-w0wa-ssc

CAMB and the bundled emulator weights are required. Mass errors are a synthetic
count-scaled benchmark, not measurements at the additional redshifts.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from cluster_forecast_minimal import _plot_contours
from numpy.polynomial.legendre import leggauss

from jet.inference import ClusterForecast, run_cluster_forecast
from jet.inference.cluster import fumagalli2024_inputs
from jet.inference.fisher import gaussian_information, parameter_covariance, poisson_information


def _quadrature(order, edges):
    """Return composite Gauss-Legendre nodes and integration weights."""
    x, w = leggauss(order)
    half = np.diff(edges)[:, None] / 2
    return (
        (half * x + (edges[:-1, None] + edges[1:, None]) / 2).ravel(),
        (half * w).ravel(),
    )


def _build(z_order=16, mass_order=256, hmf_model="hybrid"):
    """Build the synthetic survey and calibrate its fixed mass noise."""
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
    inputs = fumagalli2024_inputs()
    inputs["z_edges"] = np.array([0.025, 0.175, 0.375, 0.625])
    inputs["representative_redshifts"] = np.array([0.1, 0.25, 0.5])
    # Include photo-z leakage and split at selection edges and HMF z knots.
    edges = np.unique(
        np.r_[
            0.0001,
            0.025,
            0.1,
            0.175,
            0.2,
            0.25,
            0.3,
            0.375,
            0.4,
            0.5,
            0.6,
            0.625,
            0.75,
        ]
    )
    z, wz = _quadrature(z_order, edges)
    logmass, wm = _quadrature(mass_order, np.log([1e12, 1e16]))
    mass = np.exp(logmass)
    # The reference and new survey share quadrature and cosmology, so reuse
    # the cached density and volume when changing only observed-redshift bins.
    reference_inputs = fumagalli2024_inputs()
    model = ClusterForecast(reference_inputs, z, wz, mass, wm, spectral_equivalence=True)
    reference = model.predict(fiducial)
    model.inputs["z_edges"] = inputs["z_edges"]
    model.inputs["representative_redshifts"] = inputs["representative_redshifts"]
    model.inputs["mass_geometry_slope_ln"] = np.tile(inputs["mass_geometry_slope_ln"], 3)
    prediction = model.predict(fiducial)
    stat = np.tile(inputs["mass_stat_dex"], 3) * np.sqrt(
        np.tile(reference["counts"], 3) / prediction["counts"]
    )
    systematic = np.tile(inputs["mass_systematic_dex"], 3)
    model.inputs["mass_covariance_ln"] = np.log(10.0) ** 2 * (
        np.diag(stat**2) + np.outer(systematic, systematic)
    )
    model.inputs["mass_stat_dex"] = stat
    model.inputs["mass_systematic_dex"] = systematic
    model.inputs["noise_reference_counts"] = reference["counts"]
    # Anchor measurement noise to the same hybrid benchmark in both HMF modes.
    if hmf_model != "hybrid":
        model = ClusterForecast(
            model.inputs,
            z,
            wz,
            mass,
            wm,
            spectral_equivalence=True,
            hmf_model=hmf_model,
        )
    return model, fiducial


def _redshift_information(result, scales, include_ssc):
    """Recompute cumulative-bin information with the same fiducial noise."""
    n = result["counts"].size
    output = {}
    for nz in (1, 2, 3):
        indices = np.r_[np.arange(5 * nz), n + np.arange(5 * nz)]
        j = result["jacobian"][indices]
        covariance = result["covariance_data"][np.ix_(indices, indices)]
        if include_ssc:
            fisher = gaussian_information(j, covariance)
        else:
            fisher = poisson_information(j[: 5 * nz], result["counts"][: 5 * nz])
            fisher += gaussian_information(j[5 * nz :], covariance[5 * nz :, 5 * nz :])
        output[f"fisher_first_{nz}_redshift_bins"] = fisher
        try:
            cov = parameter_covariance(fisher, scales)
        except np.linalg.LinAlgError:
            cov = np.full_like(fisher, np.nan)
        output[f"covariance_first_{nz}_redshift_bins"] = cov
        print(
            f"First {nz} redshift bins: sigma(w0), sigma(wa) = {np.sqrt(np.diag(cov))[2:4]}",
            flush=True,
        )
    return output


def _plot_observables(result, inputs, filename):
    """Show Asimov counts and compressed masses in each redshift bin."""
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), layout="constrained")
    n = result["counts"].size
    errors = np.sqrt(np.diag(result["covariance_data"]))
    for row in range(3):
        index = np.arange(5 * row, 5 * (row + 1))
        for col in range(2):
            value = result["data"][index if col == 0 else n + index]
            error = errors[index if col == 0 else n + index]
            if col == 1:
                value, error = 14 + value / np.log(10), error / np.log(10)
            ax = axes[row, col]
            ax.errorbar(np.arange(5), value, yerr=error, fmt="o", capsize=3, label="Asimov data")
            ax.plot(np.arange(5), value, "x--", label="Fiducial best fit")
            ax.set(
                xlabel="Richness bin index",
                title=f"z in [{inputs['z_edges'][row]:g}, {inputs['z_edges'][row + 1]:g}]",
            )
            if col == 0:
                ax.set(yscale="log", ylabel="Cluster counts")
            else:
                ax.set_ylabel(r"$\log_{10}[M_{\rm WL}/(M_\odot h^{-1})]$")
    axes[0, 0].legend()
    fig.savefig(filename, dpi=180)
    plt.close(fig)


def main():
    """Save seven-parameter Fisher results and marginalized cosmology contours."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("cluster_forecast_w0wa"))
    parser.add_argument("--include-ssc", action="store_true")
    parser.add_argument("--hmf-model", choices=("hybrid", "castro23"), default="hybrid")
    parser.add_argument("--step-factor", type=float, default=1.0)
    parser.add_argument("--z-order", type=int, default=None)
    parser.add_argument("--mass-order", type=int, default=256)
    args = parser.parse_args()
    if args.z_order is None:
        args.z_order = 32 if args.include_ssc else 16
    if args.step_factor <= 0 or args.z_order < 2 or args.mass_order < 2:
        parser.error("step factor must be positive; quadrature orders must be >= 2")
    plt.switch_backend("Agg")
    args.output.mkdir(parents=True, exist_ok=True)
    print("Building fiducial spectral-equivalence forecast...", flush=True)
    model, fiducial = _build(args.z_order, args.mass_order, args.hmf_model)
    print("Computing seven-parameter derivatives...", flush=True)
    steps = dict(Omega_m=0.002, sigma8=0.002, w0=0.01, wa=0.02, lnA=0.002, B=0.002, scatter=0.002)
    steps = {name: value * args.step_factor for name, value in steps.items()}
    scales = dict(Omega_m=0.1, sigma8=0.1, w0=1.0, wa=1.0, lnA=1.0, B=1.0, scatter=0.1)
    k = np.linspace(1e-5, 0.3, 2400)
    wk = np.full(k.size, k[1] - k[0])
    wk[[0, -1]] /= 2
    result = run_cluster_forecast(
        model,
        fiducial,
        steps,
        scales,
        include_ssc=args.include_ssc,
        k=k,
        k_weights=wk,
        lmax=64,
    )
    prediction = model.predict(fiducial)
    result.update(
        z=model.z,
        z_weights=model.wz,
        mass=model.mass,
        logmass_weights=model.wm,
        z_edges=model.inputs["z_edges"],
        richness_edges=model.inputs["richness_edges"],
        area_deg2=model.inputs["area_deg2"],
        photoz_sigma_over_one_plus_z=model.inputs["photoz_sigma_over_one_plus_z"],
        mass_geometry_slope_ln=model.inputs["mass_geometry_slope_ln"],
        transition_dex=model.transition_dex,
        safe_mass_upper=model.upper,
        ssc_k=k,
        ssc_k_weights=wk,
        ssc_lmax=64,
        representative_redshifts=model.inputs["representative_redshifts"],
        mass_stat_dex=model.inputs["mass_stat_dex"],
        mass_systematic_dex=model.inputs["mass_systematic_dex"],
        noise_reference_counts=model.inputs["noise_reference_counts"],
        target_cosmology=prediction["native_cosmology"],
        auxiliary_cosmology=prediction["auxiliary_cosmology"],
        mapping_method="per-redshift spectral equivalence, remapped for every stencil point",
        mass_noise_assumption="fixed fiducial N^-1/2 statistical scaling; globally shared systematic",
        mor_evolution_assumption="C=0 fixed; lnA, B, scatter shared and marginalized",
    )
    result.update(_redshift_information(result, np.array(list(scales.values())), args.include_ssc))
    np.savez(args.output / "forecast.npz", **result)
    _plot_observables(result, model.inputs, args.output / "observables.png")
    print("Rank:", result["rank_status"], flush=True)
    if result["rank_status"] != "full_rank":
        return 1
    for name, error in zip(
        result["parameter_names"], np.sqrt(np.diag(result["covariance_parameters"])), strict=True
    ):
        print(f"sigma({name}) = {error:.6g}", flush=True)
    _plot_contours(
        result,
        [0, 1, 2, 3],
        args.output / "contours_cosmology.png",
        "Multi-redshift cosmology (MOR marginalized; " + args.hmf_model + " HMF)",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
