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
