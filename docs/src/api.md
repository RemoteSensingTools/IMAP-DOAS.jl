# Julia API

## Read and inspect a run

A `RetrievalModel` constructed from physical components and a `Recipe` loaded from TOML share the same representation. A `Run` binds that recipe to data and an execution backend. Call `inspect` to see the state ordering before fitting or simulating a spectrum.

```@docs
RetrievalModel
ColumnScale
GasProfile
PressureLayers
ArchivedOCOSubcolumns
ProfileModes
ProfilePrior
eigenprofile
read_recipe
read_run
Recipe
Run
FullLayerOptics
ArchivedAbscoSubcolumnOptics
BatchedLayerOptics
IMAPDOAS.TableNodePolicy
WarnTableNodes
ErrorTableNodes
AllowTableNodes
Window
State
inspect
validate
```

## Prepare, fit and simulate

Use `prepare_retrieval` and `retrieve` to inspect a fit in memory. Use `run_retrieval` to write a product with provenance; it returns the product path. `simulate` accepts coefficients in the order printed by `inspect`. Every retrieval entry checks that its recipe prepared the scenes, using the fingerprint that each prepared window records.

```@docs
prepare_retrieval
PreparedRetrieval
prepare
SpectralScene
retrieve
retrieve_batch
IMAPDOAS.check_prepared_with
IMAPDOAS.prepared_fingerprint
compare_models
profile_diagnostics
ColumnRatio
column_ratio
IDPCloudScreen
simulate
run_retrieval
IMAPDOAS.main
```

## Physical model and fitting coordinates

```@docs
RadianceSpace
LogRadianceSpace
RelativeSIF
Gas
Isotopologue
gas_id
GasScale
GasLogScale
Shift
SolarStretch
IMAPDOAS.fitted_origin
ResidualSolarVelocity
ResidualAtmosphericVelocity
IMAPDOAS.recession_delta
WavelengthCalibration
DetectorOffset
FlatShape
TabulatedShape
ReflectorPressure
EffectiveOxygenPath
PotassiumWidth
ReflectedSun
DirectSun
Polynomial
Legendre
Chebyshev
Monomial
DetectorPolynomial
BeforeILS
AfterILS
PotassiumLine
SpikeEOFPolicy
PotassiumDetection
EmissionScreen
NoEmissionScreen
PotassiumResidualScreen
PotassiumScreenParameters
potassium_screen_parameters
NoEmission
ApparentSIF
SurfaceSIF
```

## Fit acceptance

One policy decides which finished fits the downstream products use (SIF and
potassium-width usability, potassium detection, the walking shift prior, column
ratios, the cloud screen and model comparisons). Recipes select it with
`solver.acceptance`. To add a policy, define a subtype of `FitAcceptance`, an
`accepted_fit` method and its name, parser and product attributes.

```@docs
FitAcceptance
ConvergedOnly
DecrementBounded
ReducedChi2Ceiling
IMAPDOAS.DEFAULT_DECREMENT_BOUND
IMAPDOAS.DEFAULT_REDUCED_CHI2_CEILING
IMAPDOAS.accepted_fit
IMAPDOAS.StateBound
IMAPDOAS.WALK_BOUND_MARGIN_FRACTION
```

## First guess

A state's first-guess source sets only where its solver iteration starts;
recipes select it with the state key `first_guess`.

```@docs
AbstractFirstGuess
RecipeFirstGuess
PreviousFootprintMedian
IMAPDOAS.FIRST_GUESS_UNLIMITED_FRAME_GAP
IMAPDOAS.FIRST_GUESS_UNLIMITED_CHI2
IMAPDOAS.carries_first_guess
IMAPDOAS.FirstGuessMemory
```

## Fitted continuum

The fitted continuum of a window at any wavelength, in scene radiance units,
from an in-memory fit and its prepared window or from a row of a product (see
the [retrieval guide](retrieval.md#Fitted-continuum) for the product layout
and the formulas). The polynomial family, the fit space, the coordinate and
the fluorescence term are types, read once from the product's recorded names.

```@docs
ContinuumModel
continuum_model
fitted_continuum
fitted_continuum_sigma
ContinuumOnly
WithFluorescence
WithinWindow
Extrapolate
WavelengthCoordinate
DetectorCoordinate
```

## Columnar products

How a run writes its product (see the [products guide](products.md)), the
readers of columnar products and their catalog.

```@docs
ProductOutput
IMAPDOAS.default_product
ColumnarOutput
SpectraPolicy
NoSpectra
SampledSpectra
AllSpectra
PackedCovariance
FullCovariance
ProductSchemaViolation
read_averaging_kernel
read_covariance
read_fit
catalog_entry
write_catalog
```

## Nonlinear Jacobian and spectral interpolation

The solver linearizes the model in the nonlinear states with an analytic
Jacobian or with finite differences. Recipes select the method with
`solver.jacobian` and the interpolation scheme with the top-level key
`spectral_interpolation`. Both names are converted once, when the recipe is
parsed, to the types below, and stored as type parameters of the recipe.

```@docs
IMAPDOAS.NonlinearJacobian
AnalyticJacobian
FiniteDifferenceJacobian
IMAPDOAS.nonlinear_jacobian
SpectralInterpolant
LinearInterpolant
CatmullRomInterpolant
```

A scheme interpolates the tabulated optical depths, the solar spectrum, the
emission shape and the surface optical depth to the shifted or stretched sample
wavelengths. To add a scheme, define a subtype of `SpectralInterpolant` and
the four methods below; a scheme with coefficients that follow the states
also defines its workspace and in-place preparation. The kernels and their callers stay unchanged, and the
scheme runs on every backend whose kernels can compile it.

```@docs
IMAPDOAS.prepare_interpolant
IMAPDOAS.interpolant_workspace
IMAPDOAS.prepare_interpolant!
IMAPDOAS.interpolant_value
IMAPDOAS.interpolant_slope
IMAPDOAS.stencil_reach
```

- `prepare_interpolant(scheme, grid, lengths, values)` returns what the other
  two functions read: the node values themselves for the linear and
  Catmull–Rom schemes, or precomputed coefficients, such as spline curvatures.
  It runs once per design for the solar spectrum, emission shape and surface
  optical depth, and once per analytic Jacobian for the node derivatives of the
  optical depth (gas coefficients and reflecting-layer depths, one column per
  state or layer).
- The optical depth follows the states and is prepared at every evaluation by
  `prepare_interpolant!(workspace, scheme, grid, lengths, values)`, into the
  storage that `interpolant_workspace(scheme, values)` allocated once with the
  design. It must not allocate; on a GPU it runs as a kernel on the device
  arrays. Schemes that read the node values themselves keep the defaults
  (no workspace, `prepare_interpolant`). `values` has the nodes along its first dimension;
  further dimensions are columns and soundings. For stacked soundings `grid`
  is padded, and `lengths[b]` gives the nodes of sounding `b`; the padding must
  not enter the preparation. The prepared form is an array or a tuple of
  arrays with the layout of `values`; another form needs its own
  `IMAPDOAS.node_column` method, which selects one column of node derivatives.
- `interpolant_value(scheme, grid, prepared, k, f, b)` and
  `interpolant_slope(scheme, grid, prepared, k, f, x, b)` run inside the
  kernels for one sample in the bracket `[k, k+1]` at fraction `f`. `x` is the
  sample wavelength, `b` the sounding of stacked values, and `grid` the nodes
  of that sounding. They must not allocate and must stay in the working
  precision.
- `stencil_reach(scheme)` gives the number of nodes read to the left and right
  of `k`. The solar grids that IMAP-DOAS builds keep this many nodes beyond
  their spectral support.
- `IMAPDOAS.interpolation_name(scheme)` names the scheme in products and
  `inspect`; it defaults to the type name.

The analytic Jacobian uses `interpolant_slope` for every state that moves the
sample wavelengths: shift, wavelength calibration, solar stretch and residual
solar velocity. For a differentiable scheme, the slope must be the exact
derivative of the value. The linear scheme instead uses a smoothed slope (see
`interpolant_slope`), because its exact slope jumps at every node.

The analytic Jacobian also interpolates the node derivatives of the optical
depth with respect to gas and reflector-pressure states with the same scheme.
That is exact when the preparation and the interpolated value are linear in
the node values, as they are for the linear, Catmull–Rom and spline schemes.
A shape-preserving scheme, such as monotone (Fritsch–Carlson) or Akima
interpolation, is nonlinear in the node values. It would need its own
linearization of these derivatives, for example new `radiance_derivative`
methods for the gas and pressure terms.

At the grid ends the value is held: samples beyond the first or last node take
the end value, and the slope is zero there. In the end bracket the
Catmull–Rom tangent treats the missing neighbour as a held value. The solar
grid is padded by the stencil reach, so its samples do not reach the ends.
Absorption and emission grids come with the scene. The native OCO absorption
grid ends at the spectral support, so its end brackets use the held-value
tangent.

To register the scheme for recipes, add it to `IMAPDOAS.SPECTRAL_INTERPOLANTS`
under its `interpolation_name`. A package that does so must register it in its
`__init__` function, because changes to that dictionary made during
precompilation are not kept. A Julia model passes the instance directly:
`RetrievalModel(...; spectral_interpolant=scheme)`. The package tests define a
natural cubic spline in this way. Its preparation step solves for the
curvatures, and CPU retrievals run it with analytic and finite-difference
Jacobians without changes to the package.

## Backends and instrument inputs

```@docs
AbstractRadiativeTransfer
NonScattering
parse_radiative_transfer
prepare_transport
transport_evaluator
transport_name
CPU
NVIDIA
DetectorConvolution
SparseConvolution
FootprintConvolution
PreparedSolar
ToonSolar
TabulatedSolar
SolarBands
SolarSplineBands
PreparedDepth
PreparedCrossSection
AbscoTable
InterpolatedTable
HitranLines
PreparedResponse
MeasuredResponse
optical_depth
response_matrix
```

Prepared scenes also accept an AtmosphericAbsorption cross-section model in `spectroscopy`. That object carries its own grid and architecture. Native OCO ingestion takes file-backed spectroscopy. A product from a Julia-built model records its programmatic origin, resolved prior evidence and available file hashes. Keep the construction script to reproduce the model, especially for in-memory spectroscopy.

## Priors and physical estimates

```@docs
explain_prior
AbstractValueSource
Specified
SceneField
PhysicalEstimate
FixedInput
estimate
parse_provider
provider_provenance
PreparedPriorContext
AbstractStatePrior
Uninformative
GaussianPrior
ResolvedPrior
AbstractSequencePolicy
Independent
PreviousAccepted
GasReference
GasVMR
PressureTableVMR
SolarRelativeVelocity
SpacecraftLOSVelocity
OCOGeometry
OCOMeteorology
OCOGeometryContext
GasProfileContext
PreparedPhysicalContext
```
