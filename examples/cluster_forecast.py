"""Run the F24-conditions example; results remain conditional on model assumptions."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from jet.inference.cluster import ClusterForecast, fumagalli2024_inputs, run_cluster_forecast


def main():
    """Run both covariance modes and save numerical results and provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_suffix(".json"))
    parser.add_argument("--tail-sensitivity", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    inputs = fumagalli2024_inputs()
    inputs.update(config.get("survey", {}))
    z, wz = [], []
    x, w = leggauss(config["z_order"])
    breaks = config["z_breaks"]
    for lo, hi in zip(breaks[:-1], breaks[1:], strict=True):
        z.extend((hi - lo) * x / 2 + (lo + hi) / 2)
        wz.extend(w * (hi - lo) / 2)
    x, w = leggauss(config["mass_order"])
    lo, hi = np.log(config["mass_range"])
    mass, wm = np.exp((hi - lo) * x / 2 + (lo + hi) / 2), w * (hi - lo) / 2
    model = ClusterForecast(inputs, z, wz, mass, wm, transition_dex=config["transition_dex"])
    k = np.linspace(*config["k_range"], config["k_nodes"])
    wk = np.full(k.size, k[1] - k[0])
    wk[[0, -1]] /= 2
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output / "quadrature.npz",
        z=z,
        z_weights=wz,
        mass=mass,
        logmass_weights=wm,
        k=k,
        k_weights=wk,
    )
    from jet.emulator.emulator import resolve_weights_path

    provenance = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], text=True),
        "weights": {},
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(__file__).resolve().parents[1] / "jet/inference/cluster.py",
                Path(__file__).resolve().parents[1] / "jet/inference/fisher.py",
                Path(__file__).resolve().parents[1] / "jet/inference/ssc.py",
            )
        },
        "resolved_survey": {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in inputs.items()
        },
    }
    for name in ("hmf_rockstar_m200m.gp.npz", "pklin.gp.npz"):
        path = resolve_weights_path(name)
        provenance["weights"][name] = {
            "path": str(path),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    modes = config.get("covariance_modes", ["poisson", "poisson_ssc"])
    if not modes or any(mode not in ("poisson", "poisson_ssc") for mode in modes):
        raise ValueError("covariance_modes must select poisson and/or poisson_ssc")
    for mode in modes:
        include = mode == "poisson_ssc"
        result = run_cluster_forecast(
            model,
            config["fiducial"],
            config["steps"],
            config["scales"],
            include_ssc=include,
            k=k,
            k_weights=wk,
            lmax=config["lmax"],
            bounds=config.get("bounds"),
            prior_precision=config.get("prior_precision"),
        )
        np.savez(args.output / f"{mode}.npz", **result)
        print(mode, result["rank_status"], flush=True)
        if args.tail_sensitivity:
            cases = config.get(
                "tail_sensitivity",
                [
                    {"tail_ln_amplitude": -0.05},
                    {"tail_ln_amplitude": 0.05},
                    {"tail_slope": -0.05},
                    {"tail_slope": 0.05},
                ],
            )
            summaries = []
            for index, change in enumerate(cases):
                if set(change) - {"tail_ln_amplitude", "tail_slope"}:
                    raise ValueError("tail sensitivity may only change tail parameters")
                point = dict(config["fiducial"])
                point.update(change)
                varied = run_cluster_forecast(
                    model,
                    point,
                    config["steps"],
                    config["scales"],
                    include_ssc=include,
                    k=k,
                    k_weights=wk,
                    lmax=config["lmax"],
                    bounds=config.get("bounds"),
                    prior_precision=config.get("prior_precision"),
                )
                shift = varied["data"] - result["data"]
                bias = (
                    result["covariance_parameters"]
                    @ result["jacobian"].T
                    @ np.linalg.solve(result["covariance_data"], shift)
                )
                sigma = np.sqrt(np.diag(result["covariance_parameters"]))
                varied_sigma = np.sqrt(np.diag(varied["covariance_parameters"]))
                np.savez(args.output / f"{mode}_tail_{index}.npz", **varied)
                summaries.append(
                    {
                        "perturbation": change,
                        "rank_status": str(varied["rank_status"]),
                        "parameter_names": result["parameter_names"].tolist(),
                        "relative_sigma_change": (varied_sigma / sigma - 1).tolist(),
                        "linear_bias_over_sigma": (bias / sigma).tolist(),
                        "relative_count_change": (varied["counts"] / result["counts"] - 1).tolist(),
                        "relative_mean_mass_change": (
                            varied["mean_mass"] / result["mean_mass"] - 1
                        ).tolist(),
                    }
                )
                print(mode, "tail", index, varied["rank_status"], flush=True)
            (args.output / f"{mode}_tail_sensitivity.json").write_text(
                json.dumps(
                    {
                        "interpretation": "deterministic_stress_test_not_a_calibrated_prior",
                        "cases": summaries,
                    },
                    indent=2,
                )
            )

    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
