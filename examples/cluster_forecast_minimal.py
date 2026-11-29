"""Minimal abundance + compressed-mass forecast with three diagnostic figures."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from numpy.polynomial.legendre import leggauss
from scipy.stats import chi2

from jet.cosmology import cosmo_parameter_spec
from jet.inference import ClusterForecast, run_cluster_forecast
from jet.inference.cluster import fumagalli2024_inputs


def _plot_observables(result, inputs, fiducial, prefix):
    """Plot synthetic observables and the fiducial conditional richness relation."""
    n = result["counts"].size
    x = np.arange(n)
    bins = inputs["richness_edges"]
    labels = [f"{low:g}–{high:g}" for low, high in zip(bins[:-1], bins[1:], strict=True)]
    values = (result["data"][:n], 14 + result["data"][n:] / np.log(10))
    errors = np.sqrt(np.diag(result["covariance_data"]))
    errors = (errors[:n], errors[n:] / np.log(10))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    for ax, value, error in zip(axes[:2], values, errors, strict=True):
        ax.errorbar(
            x,
            value,
            yerr=error,
            fmt="o",
            capsize=3,
            color="C0",
            label="Asimov data (forecast errors)",
        )
        ax.plot(x, value, "x--", color="C1", label="Fiducial model / best fit")
        ax.set(xticks=x, xticklabels=labels, xlabel=r"Richness bin $\lambda$")
        ax.tick_params(axis="x", labelsize=9)
    axes[0].set(ylabel="Cluster counts", yscale="log")
    axes[1].set(
        ylabel=r"$\log_{10}[M_{\rm WL}/(M_\odot h^{-1})]$", title="Reference-cosmology mass"
    )
    axes[0].legend(fontsize=8)
    mass = np.geomspace(1e13, 3e15, 200)
    median = np.exp(fiducial["lnA"] + fiducial["B"] * np.log(mass / 1e14))
    scatter = fiducial["scatter"]
    axes[2].fill_between(
        mass,
        median * np.exp(-scatter),
        median * np.exp(scatter),
        color="C1",
        alpha=0.2,
        label=r"Intrinsic $1\sigma$ scatter",
    )
    axes[2].plot(mass, median, color="C1", label=r"Median $\lambda\mid M$")
    axes[2].set(
        xscale="log",
        yscale="log",
        xlabel=r"$M_{200m}\ [M_\odot h^{-1}]$",
        ylabel=r"Richness $\lambda$",
        title=r"MOR at $z=0.2$",
    )
    axes[2].legend(fontsize=8)
    fig.suptitle("Synthetic observables: data = fiducial best fit")
    fig.savefig(f"{prefix}_observables.png", dpi=180)
    plt.close(fig)


def _plot_contours(result, indices, filename, title):
    """Plot 1D and pairwise Gaussian marginals from the full covariance."""
    names = result["parameter_names"][indices]
    centre = result["fiducial"][indices]
    covariance = result["covariance_parameters"][np.ix_(indices, indices)]
    sigma = np.sqrt(np.diag(covariance))
    labels = {
        "Omega_m": r"$\Omega_m$",
        "sigma8": r"$\sigma_8$",
        "w0": r"$w_0$",
        "wa": r"$w_a$",
        "lnA": r"$\ln A_\lambda$",
        "B": r"$B_\lambda$",
        "scatter": r"$\sigma_{\ln\lambda}$",
    }
    n = len(indices)
    fig, axes = plt.subplots(n, n, figsize=(2.3 * n, 2.3 * n), squeeze=False)
    angle = np.linspace(0, 2 * np.pi, 240)
    circle = np.array([np.cos(angle), np.sin(angle)])
    for row in range(n):
        for col in range(n):
            ax = axes[row, col]
            if col > row:
                ax.set_visible(False)
                continue
            ax.set_xlim(centre[col] - 3 * sigma[col], centre[col] + 3 * sigma[col])
            if row == col:
                x = np.linspace(*ax.get_xlim(), 240)
                ax.plot(
                    x,
                    np.exp(-0.5 * ((x - centre[col]) / sigma[col]) ** 2)
                    / (np.sqrt(2 * np.pi) * sigma[col]),
                    color="C0",
                )
                ax.set_title(f"{centre[col]:.3g} ± {sigma[col]:.2g}", fontsize=10)
                ax.set_yticks([])
            else:
                sub = covariance[np.ix_([col, row], [col, row])]
                values, vectors = np.linalg.eigh(sub)
                for probability, alpha in ((0.95, 0.12), (0.68, 0.25)):
                    curve = centre[[col, row], None] + vectors @ (
                        np.sqrt(values * chi2.ppf(probability, 2))[:, None] * circle
                    )
                    ax.fill(*curve, color="C0", alpha=alpha)
                    ax.plot(*curve, color="C0", linewidth=1)
                ax.set_ylim(centre[row] - 3 * sigma[row], centre[row] + 3 * sigma[row])
                ax.yaxis.set_major_locator(MaxNLocator(3))
                if col == 0:
                    ax.set_ylabel(labels.get(names[row], names[row]))
                else:
                    ax.tick_params(labelleft=False)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            if row == n - 1:
                ax.set_xlabel(labels.get(names[col], names[col]))
            else:
                ax.tick_params(labelbottom=False)
            ax.tick_params(labelsize=8)
    fig.suptitle(title + "\nLocal Gaussian Fisher: 68% / 95% contours", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(filename, dpi=180)
    plt.close(fig)


def main():
    """Run a five-parameter synthetic forecast and save results and figures."""
    plt.switch_backend("Agg")
    fiducial = dict(
        Omegab=0.049,
        Omega_m=0.31,
        H0=67.66,
        ns=0.9665,
        sigma8=0.81,
        w0=-1.0,
        wa=0.0,
        mnu=0.06,
        lnA=np.log(19.484),
        B=0.6485,
        C=0.0,
        scatter=0.25,
    )
    steps = dict(Omega_m=0.002, sigma8=0.002, lnA=0.002, B=0.002, scatter=0.002)
    scales = dict(Omega_m=0.1, sigma8=0.1, lnA=1.0, B=1.0, scatter=0.1)
    include_ssc = False

    # Split at selection boundaries and interpolation knots, including photo-z leakage.
    edges = np.array([0.03, 0.1, 0.2, 0.25, 0.3, 0.4])
    x, w = leggauss(32)
    half_width = np.diff(edges)[:, None] / 2
    z = (half_width * x + (edges[:-1, None] + edges[1:, None]) / 2).ravel()
    wz = (half_width * w).ravel()
    x, w = leggauss(256)
    low, high = np.log([1e12, 1e16])
    mass = np.exp((high - low) * x / 2 + (high + low) / 2)
    wm = w * (high - low) / 2
    model = ClusterForecast(fumagalli2024_inputs(), z, wz, mass, wm)

    k = np.linspace(1e-5, 0.3, 2400)
    wk = np.full(k.size, k[1] - k[0])
    wk[[0, -1]] /= 2
    result = run_cluster_forecast(
        model,
        fiducial,
        steps,
        scales,
        include_ssc=include_ssc,
        k=k,
        k_weights=wk,
        lmax=64,
    )
    prefix = "cluster_forecast_ssc" if include_ssc else "cluster_forecast"
    np.savez(f"{prefix}.npz", **result)
    _plot_observables(result, model.inputs, fiducial, prefix)
    print("rank:", result["rank_status"])
    if result["rank_status"] != "full_rank":
        return 1
    sigma = np.sqrt(np.diag(result["covariance_parameters"]))
    for name, error in zip(result["parameter_names"], sigma, strict=True):
        print(f"sigma({name}) = {error:.6g}")
    _plot_contours(
        result, list(range(len(steps))), f"{prefix}_contours_all.png", "Cosmology and MOR"
    )
    cosmology_names = set(cosmo_parameter_spec().names) | {"Omega_m", "sigma8"}
    cosmology = [i for i, name in enumerate(result["parameter_names"]) if name in cosmology_names]
    if cosmology:
        _plot_contours(
            result, cosmology, f"{prefix}_contours_cosmology.png", "Cosmology (MOR marginalized)"
        )
    print(f"Saved {prefix}.npz and diagnostic figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
