# Historical cluster forecast validation record

Archived from docs/cluster_forecast.md on 2026-11-30. Current API and notation live in that document; the numerical history below is retained as a development record.

# Cluster cosmology Fisher forecast

This feature is a conditional synthetic benchmark, developed on
`feature/cluster-forecast`. It uses abundance plus compressed mean lensing
masses, with configurable native eight-parameter cosmology and MOR parameters.
It does not reproduce the complete SDSS observational analysis.

## Minimal Python example

Run `python examples/cluster_forecast_minimal.py` from the repository root.
It is self-contained: set the fiducial, free-parameter steps/scales and
`include_ssc` directly in Python. It builds the validated quadrature,
runs the API, prints marginalized errors and writes `cluster_forecast.npz`
plus three PNG figures: synthetic counts/masses and their fiducial best fit plus the MOR,
all free cosmology/MOR parameter marginals, and cosmology-only marginals.
The default is Poisson with Omega_m, sigma8, lnA, B and scatter free; set
`include_ssc=True` for Poisson+SSC. Parameters absent from `steps` stay fixed.
No JSON config or provenance workflow is required. Plotting uses Matplotlib.
The MOR panel shows the conditional median richness at the pivot z=0.2 and
the intrinsic lognormal +/-1 sigma band, not a Fisher parameter-error band.
The observations are noiseless Asimov data, so the best fit is the fiducial by
construction; no observational optimization is performed. Error bars show the
diagonal forecast uncertainties, with mass means and errors converted from the
fixed-reference natural-log data frame to log10 mass. Both contour figures use
the full inverse Fisher covariance: the cosmology-only figure retains MOR
marginalization rather than fixing nuisance parameters. Contours enclose 68%
and 95% in two dimensions, with 1D Gaussian marginals on the diagonal.
Setting `include_ssc=True` adds `_ssc` to output filenames.

## Run

From the repository root with the JET environment and weights available:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/cluster_forecast.py --output /tmp/cluster-forecast
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/cluster_forecast.py --output /tmp/cluster-tail --tail-sensitivity
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/validation/validate_cluster_forecast.py --output /tmp/cluster-validation --all
```

The last command runs the numerical, likelihood, coordinate, hierarchical
count-mock and tail checks. Matplotlib is an example-only dependency.
Failed acceptance checks retain their diagnostics and return a nonzero status;
an unresolved scientific parameter direction is reported rather than inverted.

Configurations:
- `examples/cluster_forecast.json`: Omega_m, sigma8, lnA, B and scatter free;
  C=0 and the other cosmological parameters fixed.
- `examples/cluster_forecast_fixed_mor.json`: two cosmological parameters,
  all MOR parameters fixed; conditional diagnostic only.
- `examples/cluster_forecast_marginalized.json`: also free C; a single-redshift
  evolution degeneracy diagnostic.

The MOR centre is a specified synthetic input, not an observed calibration.
F24 supplies area, bins and lensing precision. Matching its actual counts or
masses is not an acceptance requirement of this user-selected benchmark.

## Model and coordinates

`ClusterForecast` integrates dn/dlnM times a selection probability and the
survey volume. It predicts counts and arithmetic mean mass in each bin.
The default richness distribution is lognormal; redshift errors are Gaussian.
Both zero-scatter limits are defined. A selection callback can replace this
kernel with any finite probability array of shape (bins, z, mass).

All eight native parameters can be fixed, freed or assigned explicit priors:
Omegab, Omegacb, H0, ns, As, w0, wa and mnu.
Native Omegacb is Omega_cb; alternative Omega_m is total matter. Alternative
sigma8 is total-matter sigma8. Supply exactly one coordinate from each pair.
Conversion uses the current H0 and mnu, including their derivative couplings.
The power/halo response field is cb, with one massive neutrino species for
nonzero mnu, matching the bundled training convention.

The example adopts about 10000 deg2, observed z=[0.1,0.3], richness boundaries
[20,27.9,37.6,50.3,69.3,140], and photo-z sigma/(1+z)=0.01.
WL mass covariance is (ln 10)^2 times
diag(stat_dex^2)+outer(systematic_dex, systematic_dex), preserving the C19
shared systematic. No extra prior for the same calibration is added.

## Literature lensing approximation

The user selected idealized compressed mean masses and only the literature
total-Omega_m mass remapping, without a new xihm or observational recalibration.
F24 Section 2.2 Eqs.6-8 defines the mean-mass prediction; the observed-mass
remapping is in Section 3 Eq.18, inherited from C19 Section 2.3 Eq.1/Table 1.
C19 re-estimated masses over Omega_m=0.24-0.36, setting Omega_Lambda=1-Omega_m,
and fitted the log10-mass response about Omega_m=0.3 in each bin.
Footnote 7 reports an additional verification down to Omega_m=0.15.
The targeted text does not specify grid spacing or fit residuals.

The five slopes are [-0.65,-0.66,-0.68,-0.77,-0.65] dex per unit total Omega_m.
With fixed reference data the prediction is

`y = ln(mean_M/Mp) + beta_WL - ln(10)*s*(Omega_m-0.3)`.

This estimator response differs from the simulation correction mapping
stacked-profile fitted masses to mean halo masses. Other independent geometry
response terms are omitted as an explicit idealization. H0/mnu can still enter
through the conversion Omega_m=Omega_cb+mnu/(93.14*h^2). Population-model
cosmological dependence remains active in every parameter.

Sources: [F24](https://arxiv.org/html/2310.09146v1#S3),
[C19](https://doi.org/10.1093/mnras/stz1949).

## Hybrid high-mass tail

The safe upper mass is common to all true-redshift nodes and frozen across
derivative stencils. Support is taken from the ratio training knots and their
redshift brackets, not the final interpolator grid. At this example it is
7.943282e14 Msun/h.

Within 0.1 dex below this boundary, use the quintic formula weight
w=6x^5-15x^4+10x^3, linear x in log mass. Above it use revised Castro23
unchanged. Coefficients match the reference
get_dndlnM_Castro23(revisted=True, massdef="RockstarM200m").
Changing the band to 0.05/0.2 dex changed the fixed-MOR conditional errors by
at most about 0.30%. Smoothness is not independent validation of tail accuracy.

Sensitivity parameters a=tail_ln_amplitude and b=tail_slope modify only the
high-mass formula component:
`n = n_hybrid + w*n_FF*(exp(a+b*ln(M/M_upper))-1)`.
The low-mass fallback is unchanged; defaults a=b=0. Stress-test values +/-0.05
are configurable and are not calibrated theory-error priors. SSC is recomputed
for the perturbed HMF while holding the adopted bias prescription fixed.

The highest-richness bin has about 38.04% actual formula count contribution;
about 28.33% is in pure fallback cells. Legacy formula_count_fraction is a
blend-weighted diagnostic, not the literal component fraction or an error.
The separate actual_formula_* and pure_fallback_* fields remove that ambiguity.

Five-parameter tail tests: amplitude +/-0.05 changed target errors by at most
6.8% and induced a linear bias of about 0.16 sigma; slope +/-0.05 gave about
2.9% and 0.033 sigma. These sensitivities are conditional on the specified MOR.

## Information, SSC and rank

Poisson mode uses exact independent-count mean information plus Gaussian
log-mass information. SSC mode uses fixed fiducial covariance, mean-only
Gaussian information; there is no covariance-derivative trace contribution.
`probe="counts"`, `"wl"` or `"joint"` selects the information block.
Marginal blocks do not add to joint information if a joint SSC cross block exists.

The F24-like example applies SSC only to counts, preserving its complete fixed
WL error budget. General joint SSC is supported but requires an independently
specified WL noise budget that avoids double counting.
The default angular mask is a spherical cap; custom mask_power of length
lmax+1 can replace its angular spectrum, with monopole normalization checked.

The example uses z_order=32, mass_order=256, lmax=64, kmax=0.3 h/Mpc and
2400 linear k nodes. At z_order=16, increasing kmax produced radial aliasing.
With z_order=32, kmax 0.2/0.3/0.4 gave normalized SSC differences below 2e-6.
New survey configurations require their own joint z/k/l convergence checks.

Five-point finite differences share fixed nodes, mass boundary and data mask.
Explicit bounds select one-sided boundary stencils. Gaussian priors are in the
listed free-parameter coordinates; emulator bounds are not priors.
Rank checks use dimensionless information with relative eigenvalue threshold
1e-10. Roundoff symmetry is checked in that same scaled space.
Unresolved directions return NaN covariance and a rank flag, not a pseudoinverse.
Formal subprobe errors spanning beyond training support are only local
information diagnostics. Plotted Gaussian contours do not impose an emulator-box prior.

## Validation evidence and outputs

The reproducible suite provides:
- counts-only, WL-only and joint information, MOR-fixed/marginalized comparisons;
- explicit scatter-prior and synthetic MOR-centre scans;
- step-size and doubled-quadrature checks of the five-parameter marginalized
  errors and two-dimensional FoM;
- same-model lnA/B likelihood grids at fixed cosmology, for exact Poisson and
  fixed-covariance SSC modes (not a full cosmological-posterior validation);
- native/alternative eight-dimensional Jacobian and information transformations;
- illustrative external-cosmology priors, with their assumed widths disclosed;
- photo-z, angular-window, bias, mass-compression and high-mass-tail stress tests;
- hierarchical Poisson/Gaussian-background count mocks at the example counts;
- independent power-law mass integrals, area scaling, zero scatter/response,
  full-sky and direct plane-wave spherical-cap integrals, and equivalence of
  shared systematic covariance to nuisance marginalization.

Current five-parameter errors are approximately (0.04865,0.08427) for Poisson
and (0.04867,0.08430) with SSC, in (Omega_m,sigma8). Corresponding S8 errors
are about 0.03378 and 0.03389. Fixed-MOR errors are much smaller and must not
be presented as marginalized results.

Step changes altered marginalized errors by less than 0.02%; doubling z/mass
quadrature changed them by less than 0.081%, with FoM change below 0.078%.
The fixed-cosmology MOR likelihood widths agree with Fisher within 0.1%.
A 100000-draw hierarchical count mock matched the target covariance within
0.60% normalized difference; the smallest expected bin count is about 239.
Sparse configurations remain explicitly unvalidated rather than inheriting
this populated-bin conclusion.

Example outputs contain full data/Jacobians, covariance and Fisher terms,
rank, priors, component fractions and assumption labels. Validation additionally
writes JSON reports, likelihood grids and figures. The full suite records Git,
source and weight hashes. Configurations and actual quadrature are saved.
No new release/version bump or publication is part of this feature.

Independent validation of the extrapolated tail, a realistic optical selection
and survey-specific lensing calibration remain future real-data work, not
blocking requirements of this explicitly synthetic benchmark.



## Completed acceptance record (2026-11-28)

For the explicitly approved synthetic scope, the remaining numerical and
delivery checks are complete. Full regression: 515 passed, 19 skipped and
six subtests. Affected-module analytic/assembly tests: 26 passed and six
subtests. Ruff and whitespace checks pass.

Actual-weight eight-dimensional coordinate comparisons gave maximum relative
whitened derivative error 0.1030%, maximum normalized information difference
0.1923%, and maximum illustrative-prior error difference 0.0528%.
The eight-cosmology/four-MOR data-only case correctly returns unresolved rank.
A factor 0.5/1/2 scan of the explicitly illustrative native cosmology prior
widths is recorded separately; it is not an external-data constraint.
The no-prior eight-cosmology/MOR-fixed case has very large formal local
errors; it is not evidence of a useful global posterior.

Result snapshots include figures, JSON reports, NPZ arrays, configuration,
quadrature and the verification-completion source/weight provenance.
The tail stress results retained from the earlier accepted run preserve
their own configuration and provenance under the tail subdirectory.


## Multi-redshift w0-wa example

Run `python examples/cluster_forecast_w0wa.py --output /tmp/cluster-w0wa`.
Add `--include-ssc` for Poisson + counts SSC. The default is Poisson counts
plus compressed lensing masses. CAMB is required for the out-of-box target.

The target has `w0=-0.42, wa=-1.75` (user-specified DESI best-fit example),
with the other fiducials inherited from the minimal synthetic benchmark.
The free parameters are total `Omega_m`, total-matter `sigma8(z=0)`, `w0`,
`wa`, `lnA`, `B`, and `scatter`. MOR evolution `C=0` and the remaining
cosmological parameters are fixed. The four-parameter cosmology triangle uses
the full seven-parameter inverse, marginalizing the three MOR parameters.
This does not marginalize uncertainties in MOR evolution.

Representative redshifts are `[0.1,0.25,0.5]`; the explicitly chosen continuous
observed-redshift boundaries are `[0.025,0.175,0.375,0.625]`. The representatives
are labels, not quadrature nodes or the geometric midpoints of these bins.
The area remains 10000 square degrees and the five richness bins are unchanged.
The prediction integrates the true-redshift distribution with photo-z leakage,
including the regions outside the observed bin edges.

For every cosmology in the five-point derivative stencil, `EquivalentCosmology`
recomputes an auxiliary model at every true-redshift quadrature node, matching
distance from that redshift to recombination and total-matter sigma8(z).
Both the emulated HMF and its revised Castro23 mass-tail completion use that
auxiliary model. Distances, volume and the literature total-Omega_m mass remapping
use the original target model. The transition mass is fixed across the stencil.
The auxiliary eight-parameter rows must be in the training box, including As;
failure is explicit. An out-of-box target in w0/wa is intentional and is not
evaluated directly by the halo emulator. Optional SSC uses the same auxiliary
models for bias and Pcb, with target distances, and includes cross-redshift
covariance; it is an equivalence approximation, not a separately calibrated SSC
model.

The mass noise is a synthetic extension of the original F24-inspired benchmark,
not new F24 observations. For richness bin r and redshift bin i,
stat_dex(i,r) = stat_dex_F24(r) sqrt(N_ref(r)/N_fid(i,r)), where N_ref is
predicted at the same fiducial in the original observed interval [0.1,0.3].
This assumes unchanged per-cluster mass-measurement quality with redshift.
All statistical terms are independent and calibration systematics are fully
correlated across all richness and redshift bins. The resulting covariance is
fixed at the fiducial during differentiation. The literature Omega_m-only
compressed-mass response is also extrapolated to the added redshift bins;
no independent w0/wa lensing-geometry response is introduced.

Outputs are `forecast.npz`, `observables.png` (Asimov data and fiducial best fit)
and `contours_cosmology.png`. The NPZ includes the full Fisher/Jacobian,
target and fiducial auxiliary cosmologies, mass-noise terms, quadrature, and
cumulative first-one/two/three-redshift-bin Fisher matrices using the same fixed
fiducial noise. An unresolved cumulative Fisher is stored as NaN covariance,
without a pseudoinverse. Local Gaussian contours are not bounded posteriors.

The default per-segment redshift order is 16 for Poisson and 32 with SSC.
Use `--step-factor 0.5` and `--step-factor 1.5` for derivative checks, and
`--z-order 32 --mass-order 512` for quadrature checks. Spectral-equivalence
auxiliary solutions are selected by the existing bounded optimizer and are
not unique; derivative stability must be checked before scientific use.

The saved actual_formula_count_fraction should be inspected for the added
redshift bins. High-richness bins can be dominated by the fitting-formula
completion. Earlier tail-sensitivity results for the low-redshift Omega_m-sigma8
benchmark do not validate the new w0-wa constraints.

Completed reruns can be compared using
`python tools/validation/validate_cluster_w0wa.py BASELINE/forecast.npz OTHER/forecast.npz`.
The validator requires finite errors and less than one-percent changes in
whitened Jacobian columns and marginalized parameter errors.


Validation of this example (2026-11-29): the Poisson seven-parameter run is full
rank, with marginalized sigma(Omega_m)=0.0141929, sigma(sigma8)=0.0154417,
sigma(w0)=0.223523 and sigma(wa)=1.24955. Comparing z-order 16 / mass-order 256
against z-order 8 / mass-order 512 changes any marginal error by at most
0.043% and a whitened Jacobian column by at most 0.042%. A reduced-order
(z-order 2 / mass-order 64) half-step check changes any marginal error by at
most 0.012%; it is a derivative diagnostic, not the delivered forecast.
The dark-energy SSC integral has now passed the one-percent numerical acceptance
checks described below.


The shared CAMB helpers automatically split large redshift requests at CAMB's
compiled transfer-redshift limit. This preserves all quadrature nodes, original
ordering and duplicates for both total-matter sigma_R and cb P(k). Close
redshift nodes are matched by their nearest stored value. Regression tests
include real-CAMB 384-node requests across the batch boundary.

The SSC-specific acceptance driver is
`tools/validation/validate_cluster_w0wa_ssc.py`; it uses the already validated
Poisson mean Jacobians and fixes the mean/noise while independently refining the
fiducial SSC integral. Its numerical acceptance threshold is one percent for
normalized SSC, all seven marginal errors and the w0-wa ellipse FoM.


SSC acceptance uses the validated z-order 16 mean/Jacobian and its fixed mass
noise, with fiducial SSC responses at z-order 32 (384 nodes) and mass-order 256.
The same Jacobian is used for all SSC scans, isolating covariance integration;
the independent z8/m512 versus z16/m256 Jacobian comparison is also propagated
through SSC. This is not a new full derivative run on every refined SSC grid.

| Refinement | Max SSC diagonal change | Max marginal-error change |
|---|---:|---:|
| Redshift order 32 to 64 | 0.000000674% | 0.0000000593% |
| Mass order 256 to 512 | 0.023985% | 0.002199% |
| k samples 2400 to 4800 | 0.0000321% | 0.0000132% |
| kmax 0.3 to 0.4 h/Mpc | 0.001142% | 0.000202% |
| lmax 64 to 128 | 0.311063% | 0.015892% |

Raising kmin from 1e-5 to 2e-5 h/Mpc also passes. The Jacobian cross-check under
SSC changes any marginal error by at most 0.0416%. The largest dark-energy FoM
change in the accepted scans is 0.0165%. All SSC matrices are symmetric and PSD;
parameter covariance increases relative to the no-SSC case, and lensing masses
receive no SSC in the default counts-only configuration.

The default Poisson + SSC marginalized errors are sigma(Omega_m)=0.0220149,
sigma(sigma8)=0.0204345, sigma(w0)=0.408767 and sigma(wa)=1.98449.
These remain conditional on the synthetic MOR, C=0, idealized mass noise,
Omega_m-only lensing response and the hybrid HMF.

A lower redshift order of 16 is not robust to the high-k cutoff check: changing
kmax from 0.3 to 0.4 produces a 5.48% SSC diagonal change, whereas the converged
higher-order result changes by only 0.00114%. Keep the SSC default z-order 32.
The compiled CAMB redshift limit is handled by batching, not by removing nodes.

The acceptance driver writes report.json, source/response checkpoints,
forecast_ssc_validated.npz, observables_ssc.png and contours_cosmology_ssc.png.
The exported forecast explicitly records separate mean and SSC redshift grids.
This verifies the fixed-covariance SSC calculation; it does not calibrate the
scientific approximations or replace a full posterior analysis.


## Recalibrated Castro23-only control

The dark-energy example accepts `--hmf-model hybrid` (the default) or
`--hmf-model castro23`. The latter evaluates the same bundled, recalibrated
RockstarM200m Castro23 formula at all masses; it removes the HMF GP correction
and the HMF mass blend. Both modes use the same target geometry, per-redshift
spectral-equivalence mapping, Pcb calculation, and analytic cb halo bias.
The reference high-mass tail-perturbation threshold is retained; comparison
benchmarks keep the tail-perturbation parameters at zero.

For example:

```bash
python examples/cluster_forecast_w0wa.py --hmf-model castro23 --output /tmp/w0wa-castro23
python examples/cluster_forecast_w0wa.py --hmf-model castro23 --include-ssc --output /tmp/w0wa-castro23-ssc
```

Measurement noise is anchored to the same hybrid benchmark in both modes.
The example first constructs the hybrid count-scaled mass covariance, then
uses that covariance unchanged for the selected HMF. Each model uses its own
fiducial counts for Poisson variance and recomputes counts-only SSC. All
fiducial cosmological/MOR parameters, survey bins, area and photo-z model are
unchanged. The pure-formula forward model does not evaluate the HMF GP;
the example's shared measurement-noise calibration still uses the hybrid
reference. The formula uses its recalibrated coefficients throughout this
control, not a new coefficient fit at each perturbed cosmology.

The developer comparison driver `tools/validation/compare_cluster_hmf.py`
also keeps a fixed-reference-covariance control. It applies the Castro23
Jacobian to the hybrid covariance to separate derivative changes from noise
changes. These controls are diagnostic mean-information comparisons, whereas
the primary results use each model's own Poisson/SSC covariance. All displayed
cosmological marginals come from the full seven-parameter inverse. Both models'
Fisher forecasts are centered at their common fiducial; the comparison does
not refit one model to the other's mock observations.

For the DESI fiducial `(w0, wa) = (-0.42, -1.75)` and the unchanged
three-redshift benchmark, the marginalized 1-sigma errors are:

| Count covariance | HMF | Omega_m | sigma8 | w0 | wa | DE FoM |
| --- | --- | --- | --- | --- | --- | --- |
| Poisson | hybrid | 0.01419 | 0.01544 | 0.2235 | 1.2495 | 7.853 |
| Poisson | recalibrated Castro23 | 0.01443 | 0.02231 | 0.2269 | 1.4829 | 5.157 |
| Poisson + SSC | hybrid | 0.02201 | 0.02043 | 0.4088 | 1.9845 | 4.232 |
| Poisson + SSC | recalibrated Castro23 | 0.02146 | 0.02663 | 0.3966 | 2.0580 | 2.884 |

Every row includes the same compressed lensing-mass covariance and marginalizes
over all three free MOR parameters. DE FoM is `1/sqrt(det(C[w0, wa]))`, without
a confidence-area factor. Holding the hybrid covariance fixed changes the
Castro23 errors by less than 0.2%, so this difference is dominated by the
mean-observable Jacobian rather than the noise prescription. Half-step
parameter errors change by less than 0.001%; doubling the SSC redshift order
from 32 to 64 changes errors by less than 1e-7%. Both matrices are full rank
without additional priors. These are local, conditional Fisher forecasts;
smoother formula derivatives alone do not establish a more accurate HMF
cosmological response.
