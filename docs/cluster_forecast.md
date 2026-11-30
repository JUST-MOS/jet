# Cluster forecast interface and notation

## Forward model

```python
from jet.inference import ClusterForecast, run_cluster_forecast

model = ClusterForecast(
    inputs,
    z,
    z_weights,
    mass,
    logmass_weights,
    spectral_equivalence=False,
    hmf_model="hybrid",
)
result = run_cluster_forecast(model, fiducial, steps, scales, include_ssc=False)
```

`z` and `mass` are fixed quadrature nodes; weights integrate dz and dlnM.
Mass is Rockstar M200m in Msun/h and HMF is comoving dn/dlnM in (h/Mpc)^3.
`inputs` supplies `area_deg2`, redshift/richness bin edges,
`mass_covariance_ln`, and optional mass-calibration/selection settings.
`selection=` may supply a callable `(mass,z,parameters)` returning
`(n_bins,n_z,n_mass)` bin probabilities. Integration weights must be positive.

Cosmological inputs are complete named coordinates: `Omegab`, `H0`, `ns`,
`w0`, `wa`, `mnu`, exactly one of `Omegacb`/`Omega_m`, and exactly one of
`As`/`sigma8`. `Omegacb` includes baryons and CDM; total `Omega_m` also includes
massive neutrinos. `sigma8` denotes total-matter sigma8 at z=0.

Parameters in `steps` are free; other fiducial parameters remain fixed.
`scales` supplies positive coordinate scales for dimensionless rank checks.
`bounds` optionally selects valid central or one-sided five-point stencils.

## Observables and selection notation

The data vector is ordered as all counts N, followed by all
ln(arithmetic mean M / 1e14 Msun/h), with observed-redshift bin outermost and
richness bin innermost. This is ln(mean M), not mean(ln M).

Default MOR parameters are `lnA`, `B`, `C`, and `scatter`:

```
mean(ln richness | M,z) = lnA + B ln(M/1e14) + C ln((1+z)/1.2)
std(ln richness | M,z) = scatter
```

`photoz_sigma_over_one_plus_z` sets Gaussian observed-redshift scatter as a
fraction of 1+z. Set it explicitly to zero for deterministic bins with the
lower boundary included and upper boundary excluded. Omitting it defaults to
0.01. Integrals must split at selection boundaries and retain continuous
redshift coverage; representative redshifts are plot labels only.

`mass_covariance_ln` is the complete covariance of the natural-log compressed
mass observable. `mass_geometry_slope_ln` and
`mass_geometry_reference_Omega_m` define the linear total-density response:

```
y_mass = ln(mean M / 1e14) + beta_WL - slope * (Omega_m - reference)
```

`fumagalli2024_inputs()` supplies the F24/C19 illustrative area, bins, mass
covariance and response. Statistical log10 mass errors are converted by ln(10);
shared systematics enter as an outer product. Its Omega_m response slopes are
ln(10) times [-0.65,-0.66,-0.68,-0.77,-0.65], referenced to Omega_m=0.3.
These encode the published approximate lensing-mass calibration dependence,
not a recomputed shear profile. Other directions have no independent lensing
geometry term. This approximation and the synthetic MOR are assumptions of
the example, not a survey-specific calibration.

## HMF selection and high-mass component

The default `hmf_model="hybrid"` combines the bundled HMF GP and recalibrated
Castro23 RockstarM200m formula. `hmf_model="castro23"` uses that formula at all
masses. The common upper support is held fixed across derivatives; the default
high-mass transition is 0.1 dex wide with quintic smoothstep weights entirely
inside common emulator support. Low-mass unsupported cells also use the formula.

`tail_ln_amplitude` and `tail_slope` perturb the built-in high-mass formula
component by exp(a+b ln(M/M_upper)); they do not perturb the emulator component.
They are not an independently calibrated theory-error model.

Legacy `formula_*_fraction` fields integrate blend-weighted total HMF, whereas
`actual_formula_*_fraction` integrates the actual additive formula component.
`pure_fallback_count_fraction` reports counts in pure-formula cells. Fractions
are diagnostics, not uncertainty estimates.

External tables use `hmf=ExternalHMF.from_npz(...)`; the schema, provenance,
component rules and supported operations are specified in
[the external HMF interface](external_hmf.md).

## Information and covariance

Poisson mode uses exact independent-count mean information plus Gaussian
log-mass information. SSC mode uses a fixed fiducial covariance and mean-only
Gaussian Fisher information; there is no covariance-derivative trace term.
`probe="counts"`, `"wl"` or `"joint"` selects the observable block.
`prior_precision` is a Gaussian precision matrix in free-parameter coordinates;
emulator bounds are not priors.

Default F24-like inputs apply SSC only to counts, keeping the complete fixed
WL budget. `ssc_targets="joint"` additionally requests mass response and needs
a separately justified mass-noise budget. The default angular mask is a
spherical cap; `mask_power` of length lmax+1 may replace its spectrum.
SSC arguments are `k`, `k_weights`, `lmax`, and `include_ssc`.

Matrices are inverted only when dimensionless eigenvalues resolve full rank
at relative threshold 1e-10. Unresolved directions return NaN parameter
covariance and `rank_status="unresolved_rank"`; no pseudoinverse is substituted.
The returned Gaussian covariance is local information, not a validation of
broad parameter-space posteriors. Correlated data blocks cannot generally be
combined by summing independently marginalized cosmology Fisher matrices.

## Multi-redshift w0-wa example

`examples/cluster_forecast_w0wa.py` uses fiducial w0=-0.42, wa=-1.75, with
Omega_m, sigma8, w0, wa, lnA, B and scatter free, C=0 fixed. Its default
observed edges are [0.025,0.175,0.375,0.625], with representative redshifts
[0.1,0.25,0.5]. These are example assumptions, not JUST calibration.

`spectral_equivalence=True` recomputes per-redshift auxiliary cosmologies for
built-in halo statistics and SSC power at every derivative point. Target
cosmology supplies distances, volume and the compressed-mass density response.
The example rescales F24 statistical mass errors with predicted counts and
keeps the calibration systematic fully correlated across redshift bins.

CLI options include `--hmf-model hybrid|castro23`, `--include-ssc`,
`--step-factor`, `--z-order`, `--mass-order`, and `--output`.
Mean/Jacobian defaults use z-order16, mass-order256; the SSC example uses
z-order32 with k in [1e-5,0.3], 2400 linear nodes and lmax64. Saved results
record the actual grids. CAMB transfer requests exceeding its compiled node
limit are batched without deleting nodes or changing their order.

## User examples and result fields

- `examples/cluster_forecast_minimal.py`: direct Python configuration, observables
  and MOR plot, all-parameter and cosmology-only contours.
- `examples/cluster_forecast.py`: `--config`, `--output`, `--tail-sensitivity`.
- `examples/cluster_forecast_w0wa.py`: multi-redshift dark-energy configuration.

Plots use noiseless synthetic observations at their fiducial best fit. Contours
marginalize all free MOR parameters and enclose 68%/95% in two dimensions;
the MOR scatter band denotes intrinsic scatter, not parameter uncertainty.

Results include data, Jacobian, separate count/mass information, priors,
covariances, rank/singular values, sparse-bin and HMF-component diagnostics,
plus physical-assumption labels. Developer commands and numerical records are
kept outside docs, in `tools/validation/` and `development/`.
