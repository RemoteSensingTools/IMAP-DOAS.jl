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
Window
State
inspect
validate
```

## Prepare, fit and simulate

Use `prepare` and `retrieve` to inspect a fit in memory. Use `run_retrieval` to write a result file with provenance. `simulate` accepts coefficients in the order printed by `inspect`.

```@docs
prepare
SpectralScene
retrieve
retrieve_batch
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
ResidualSolarVelocity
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
NoEmission
ApparentSIF
SurfaceSIF
```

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
