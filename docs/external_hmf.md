# External HMF interface

## Public API

```python
from jet.inference import ExternalHMF, write_hmf_request
from jet.inference import ClusterForecast, run_cluster_forecast

request_id = write_hmf_request(
    "hmf_request.npz",
    fiducial,
    steps,
    z=z,
    mass=mass,
    bounds=bounds,
)
# An independent producer reads the request and writes the completed table.
hmf = ExternalHMF.from_npz("hmf_completed.npz")
model = ClusterForecast(inputs, z, wz, mass, wm, hmf=hmf)
result = run_cluster_forecast(model, fiducial, steps, scales, include_ssc=False)
```

`fiducial` contains the complete eight-coordinate cosmology and any MOR
parameters. Use exactly one density coordinate (`Omega_m` or `Omegacb`) and
one amplitude coordinate (`sigma8` or `As`), plus `Omegab`, `H0`, `ns`, `w0`,
`wa`, and `mnu`. Fixed cosmological parameters are included in each request row.
`Omega_m` includes massive neutrinos; `Omegacb` is baryons plus CDM.
`sigma8` is total-matter sigma8 at z=0. `As` is the primordial scalar amplitude.

`steps` and `bounds` have the same ordering and meaning as
`numerical_jacobian`. Request export and differentiation share the same
five-point stencil: central offsets -2,-1,0,1,2, or one-sided offsets 0..4.
MOR variations reuse cosmological rows. Changing only MOR steps can reuse a
table; changing cosmology, cosmic steps, the required boundary stencil, or
integration nodes requires exporting the corresponding rows and nodes.
Coincident floating-point stencil locations are rejected.

`write_hmf_request` returns the SHA256 request ID and writes exactly the
specified path. It does not convert sigma8 to As, query bundled HMF support,
require emulator-box membership, or compute an external model.

`ExternalHMF.from_npz` loads only numeric/boolean/Unicode arrays, using
`allow_pickle=False`; no external HMF package or model deserializer is imported.
`evaluate(parameters, z=z, mass=mass)` returns the matching HMF and component
arrays. `match_axes(z, mass)` checks the grid without evaluating a model.
A forward-model instance keeps one table for its lifetime; construct a new
instance when replacing the table. Arrays are read-only. Queries retain the requested coordinates, with exact
matches preferred and at most four ULPs allowed for a round trip. Missing or
ambiguous rows are errors. There is no cosmology interpolation, nearest-row
substitution, grid interpolation, extrapolation, or unit inference.

## NPZ schema, version 1

| Field | Shape / dtype | Contract |
|---|---|---|
| `schema_version` | scalar integer | 1 |
| `request_id` | scalar Unicode | Content digest of schema, names, cosmological rows and nodes |
| `parameter_names` | `(8,)` Unicode | `Omegab`, density, `H0`, `ns`, amplitude, `w0`, `wa`, `mnu` |
| `cosmologies` | `(n_samples,8)` numeric | Reference cosmologies, including fixed parameters; unique rows |
| `sample_id` | `(n_samples,)` integer | Original row IDs 0..n_samples-1; row reordering must preserve IDs |
| `z` | `(n_z,)` numeric | Nonnegative, strictly increasing integration nodes |
| `mass` | `(n_mass,)` numeric | Positive, strictly increasing M200m nodes in Msun/h |
| `metadata_json` | scalar Unicode | JSON object; completed-result contract below |
| `dndlnM` | `(n_samples,n_z,n_mass)` numeric | Completed finite, nonnegative comoving dn/dlnM in (h/Mpc)^3 |

Requests contain the header fields and request metadata but no `dndlnM`.
The producer copies the header fields unchanged. The digest is independent of
NPZ compression and nuisance steps. It hashes JSON `[1, parameter_names]`,
then each canonical cosmology/z/mass array's JSON shape and contiguous
little-endian float64 bytes. Cosmological rows are canonicalized by ascending
`sample_id`; native-parameter metadata and sample-dependent results follow the
file's row order. Altered nodes or rows do not retain the original request ID.

## Completed-result metadata

All of the following fields are required. String fields must be nonempty;
`validity` and `completion` are nonempty JSON objects. Additional provenance
fields are allowed. JSON NaN/Infinity and object arrays are rejected.

```python
metadata = {
    "source": "external producer/model name",
    "version": "package version or code revision",
    "model_kind": "hybrid",  # hybrid, formula, or emulator
    "units": {"mass": "Msun/h", "dndlnM": "(h/Mpc)^3"},
    "mass_definition": "200m",
    "density_convention": "comoving",
    "matter_field": "cb",  # actual producer convention
    "halo_finder": "Rockstar",
    "particle_treatment": "unbound particles excluded",
    "subhalo_treatment": "distinct host haloes only",
    "weights_or_coefficients": "weight hash / coefficient revision",
    "native_parameter_names": native_names,
    "native_cosmologies": actual_native_rows.tolist(),
    "amplitude_method": "description of the actual amplitude matching",
    "validity": {"description": "actual emulator/formula validity definition"},
    "completion": {"description": "fixed common-domain blending or no completion"},
    "approximations": [],
}
```

`native_parameter_names` is a nonempty list of unique strings, in the
producer's own coordinates. `native_cosmologies` is a finite numeric matrix
with one row per sample in file order. These are actual inputs, not copies of
reference coordinates unless the producer used exactly those inputs.
`approximations` is an explicit list of nonempty descriptions, or an empty
list if none are used. If native coordinates include `mnu`, a mismatch with
reference `mnu` requires a declared approximation.

The accepted Aletheia comparison keeps reference requests and existing JET
results at mnu=0.06 eV, while recording actual Aletheia inputs at mnu=0.00 eV
and the accepted approximation in this list. The reader does not relabel
reference coordinates or recompute existing results. Reference cosmology
supplies JET background geometry and the compressed-mass Omega_m response.

## Component arrays and domain masks

For `model_kind="hybrid"`, all four arrays are required:

| Field | Shape / dtype | Meaning |
|---|---|---|
| `formula_weight` | `(n_z,n_mass)` numeric | Fixed across all cosmologies, between zero and one |
| `formula_component` | `(n_samples,n_z,n_mass)` numeric | Actual `weight * phi_formula`, not `weight * phi_total` |
| `emulator_valid` | `(n_samples,n_z,n_mass)` boolean | Original per-sample emulator domain |
| `formula_extrapolation_mask` | same boolean shape | Cells outside the formula's declared validation domain |

Every cell with weight below one must be valid for every sampled cosmology.
Each redshift must use some common valid emulator cells: an all-formula row
cannot be labeled a hybrid prediction. Formula components are nonnegative,
no greater than the total HMF up to roundoff, zero at weight zero, and equal
to the total at weight one.

The producer is responsible for constructing fixed smooth transitions wholly
inside its common emulator window, including both low- and high-mass ends,
and evaluating the emulator only on legal inputs. For step-size comparisons
across files, keep the same blending function using the common validity region
over the union of those requests. The reader validates the stored nodes and masks; it cannot establish the physical accuracy of a formula
or reconstruct an emulator's continuous validity boundary.

For `model_kind="formula"`, `formula_extrapolation_mask` remains required;
weights and components may be omitted and then mean one and the complete HMF.
`emulator_valid` may be omitted and defaults to false, since no emulator is used.
For `model_kind="emulator"`, `emulator_valid` must cover the entire grid;
formula weights/components may be omitted and then mean zero. The unused
formula mask may be omitted. Provided optional fields must satisfy the same
shape and component checks.

## Units and h dependence

No conversion is performed inside the reader. For an external calculator with
physical Msun input and comoving Mpc^-3 output, each cosmological row uses its
own h=H0/100:

```python
mass_physical = mass_jet / h
phi_jet = phi_physical / h**3
```

Convert `dn/dlog10M` to `dn/dlnM` by dividing by ln(10); convert `dn/dM` by
multiplying by mass in that output's coordinate. A result already in dn/dlnM
needs no ln(10) factor. H0 differentiation must retain both mass-coordinate
and volume-unit conversions. Amplitude matching is the producer's responsibility;
sigma8 and sigma12 are not interchangeable.

## Forecast behavior and diagnostics

The default built-in API remains `hmf_model="hybrid"` or `"castro23"`;
omitting both selectors uses hybrid. Supplying external `hmf=` together with
an explicit `hmf_model` or `spectral_equivalence=True` raises an error.
External target HMF values are never remapped to JET auxiliary cosmologies.

Selection, abundance integration, arithmetic mean mass, compressed-mass
response, Gaussian/Poisson mean information and rank checks are shared with
built-in models. Nonzero `tail_ln_amplitude`/`tail_slope` are rejected for
external tables because their built-in reference threshold has no external
meaning. This interface provides no bias or P(k): `with_bias=True`, external
`ssc(...)`, and `include_ssc=True` raise explicit errors.

`formula_count_fraction` and `formula_mass_fraction` retain their legacy
blend-weighted-total definitions. `actual_formula_*` integrates the supplied
component, and `pure_fallback_count_fraction` integrates cells of weight one.
`formula_extrapolation_count_fraction` integrates only actual formula
contribution in extrapolated cells; it is not a theoretical error estimate.

External predictions/results include `hmf_request_id`, `hmf_sample_id`,
`hmf_metadata_json`, `external_reference_parameter_names`,
`external_reference_cosmology`, `external_native_parameter_names`, and
`external_native_cosmology`. External native coordinates need not be JET's
eight axes. `matter_field` and scientific-assumption labels use producer
metadata rather than claiming bundled cb bias or a Castro23 tail.
