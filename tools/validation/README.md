# Cluster forecast development validation

These scripts are developer acceptance tools, separate from user examples.
Run from the repository root in the JET environment:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/validation/validate_cluster_forecast.py --output /tmp/cluster-validation --all
```

- `validate_cluster_forecast.py`: probe/prior diagnostics, convergence, likelihood and sensitivity checks.
- `validate_cluster_coordinates.py`: native/alternative eight-parameter coordinates and prior transformations.
- `validate_cluster_mocks.py`: hierarchical count mocks, mass-offset diagnostics and source/weight provenance; requires forecast outputs in the specified directory.

The default configuration remains `examples/cluster_forecast.json`.
The full suite invokes the two sibling validators and the user-facing
`examples/cluster_forecast.py` tail-sensitivity entry point.

### Dark-energy example

Compare completed runs with
`python tools/validation/validate_cluster_w0wa.py BASELINE/forecast.npz OTHER/forecast.npz ...`.
This checks finite marginalized errors and changes below one percent in both
whitened Jacobian columns and marginalized errors. Generate step and quadrature
reruns using the options documented in `docs/cluster_forecast.md`.
Reduced-order runs are diagnostics, not converged SSC forecasts.


### Dark-energy SSC convergence

Run from the repository root:

```bash
python tools/validation/validate_cluster_w0wa_ssc.py --mean-forecast BASELINE/forecast.npz --comparison-mean OTHER_QUADRATURE/forecast.npz --output OUTPUT
```

 The two input artifacts are the validated seven-parameter
Poisson runs. This holds their mean/noise inputs fixed and independently scans
fiducial SSC redshift and mass quadrature, k sampling/cutoffs and mask lmax.
Acceptance requires changes below one percent in normalized SSC, propagated
parameter errors and the w0-wa FoM. It also compares the two mean Jacobians
under the SSC covariance, checks PSD and counts-only SSC, and records source,
weight and input hashes. Fiducial response and covariance checkpoints support
resuming the calculation; a source/weight mismatch is rejected.


The current dark-energy benchmark passes. Defaults remain z-order 32,
mass-order 256, k in [1e-5,0.3] h/Mpc with 2400 samples and lmax=64.
The report retains the failed lower-resolution cutoff diagnostic to explain
why z-order 16 is not the SSC default. Completed checks produce a fixed-mean
SSC forecast and its observables/cosmology figures. The mean/Jacobian and
SSC quadrature grids are explicitly separate in the exported NPZ.


### HMF-model control

`compare_cluster_hmf.py` compares the seven-parameter DESI-fiducial hybrid
forecast against recalibrated Castro23 at all masses, holding the supplied
hybrid mass covariance fixed. Required artifacts are passed with
`--reference` (Poisson), `--reference-ssc` (the accepted fixed-mean SSC forecast),
`--ssc-responses` (z32 response checkpoint), `--hmf-stencils` (the same
fiducial HMF derivative stencils), and `--output`.

The driver computes formula-only mean/Jacobian and half-step forecasts,
recomputes SSC at z32 and z64, saves fixed-reference covariance controls, and
overlays cosmology contours, observables and four HMF parameter derivatives.
It checks that the unchanged hybrid reproduces its saved HMF values bitwise,
that mass noise is identical, and that step and SSC refinements change the
errors by less than one percent. The standard example supports the simpler
user-facing `--hmf-model castro23` switch.
