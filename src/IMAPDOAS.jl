# The IMAPDOAS module: exports and the include order of the source files. Types and
# constants are included before the code that uses them in signatures or constants.

module IMAPDOAS

import HDF5
using HDF5: h5open, attributes, Dataset, File, Group
import KernelAbstractions as KA
import Adapt
using KernelAbstractions: @kernel, @index
using LinearAlgebra: Diagonal, mul!, diag, dot, tr, rank, SingularException, PosDefException, LAPACKException
using SparseArrays: sparse, SparseMatrixCSC
using SHA: sha256
import TOML
using TOML: parsefile
import OptimalEstimationRetrievals as OE
import AtmosphericAbsorption as AA
import RetrievalIO
import Dates
using FileWatching.Pidfile: trymkpidlock
# Loaded for their RetrievalIO extensions: Blosc codecs for Zarr products, and netCDF-4 products.
import Blosc
import NCDatasets

export RetrievalModel, Recipe, Window, State, Run, CPU, NVIDIA, DetectorConvolution, SparseConvolution, FootprintConvolution, read_recipe, read_run, inspect,
    AnalyticJacobian, FiniteDifferenceJacobian, FitAcceptance, ConvergedOnly, DecrementBounded, ReducedChi2Ceiling, AbstractFirstGuess, RecipeFirstGuess, PreviousFootprintMedian, SpectralInterpolant, LinearInterpolant, CatmullRomInterpolant,
    ContinuumModel, continuum_model, fitted_continuum, fitted_continuum_sigma, ContinuumOnly, WithFluorescence, WithinWindow, Extrapolate,
    WavelengthCoordinate, DetectorCoordinate,
    prepare, prepare_retrieval, PreparedRetrieval, simulate, compare_models, retrieve, retrieve_batch, run_retrieval, validate, profile_diagnostics, ColumnRatio, column_ratio, IDPCloudScreen, main,
    AbstractRadiativeTransfer, NonScattering, parse_radiative_transfer, prepare_transport, transport_evaluator, transport_name,
    optical_depth, response_matrix, GasScale, GasLogScale, Shift, WavelengthCalibration, SolarStretch, ResidualSolarVelocity, ResidualAtmosphericVelocity, ReflectorPressure, EffectiveOxygenPath, PotassiumWidth,
    GasProfile, PressureLayers, ArchivedOCOSubcolumns, ProfileModes, ProfilePrior, ColumnScale, eigenprofile,
    FullLayerOptics, ArchivedAbscoSubcolumnOptics, BatchedLayerOptics,
    WarnTableNodes, ErrorTableNodes, AllowTableNodes,
    DetectorOffset, FlatShape, TabulatedShape,
    Polynomial, Legendre, Chebyshev, Monomial, DetectorPolynomial,
    RadianceSpace, LogRadianceSpace, RelativeSIF, BeforeILS, AfterILS, NoEmission, ApparentSIF, SurfaceSIF, SpectralScene, DirectSun, ReflectedSun,
    PotassiumLine, SpikeEOFPolicy, PotassiumDetection,
    EmissionScreen, NoEmissionScreen, PotassiumResidualScreen, PotassiumScreenParameters, potassium_screen_parameters,
    PreparedSolar, ToonSolar, TabulatedSolar, SolarBands, SolarSplineBands, PreparedDepth, PreparedCrossSection,
    Gas, Isotopologue, gas_id, HitranLines, AbscoTable, InterpolatedTable, PreparedResponse, MeasuredResponse,
    AbstractValueSource, Specified, SceneField, PhysicalEstimate, FixedInput, AbstractStatePrior, Uninformative, GaussianPrior,
    AbstractSequencePolicy, Independent, PreviousAccepted, ResolvedPrior, PreparedPriorContext, estimate, parse_provider, provider_provenance,
    GasReference, GasVMR, PressureTableVMR, SolarRelativeVelocity, SpacecraftLOSVelocity, OCOGeometry, OCOMeteorology,
    OCOGeometryContext, GasProfileContext, PreparedPhysicalContext, explain_prior,
    ProductOutput, ColumnarOutput, SpectraPolicy, NoSpectra, SampledSpectra, AllSpectra,
    PackedCovariance, FullCovariance, ProductSchemaViolation, read_averaging_kernel, read_covariance, read_fit,
    catalog_entry, write_catalog

# Numerical utilities and model components
include("constants.jl")
include("io/toml_fields.jl")
include("model/providers.jl")
include("spectroscopy/solar.jl")
include("model/priors.jl")
include("model/physical_priors.jl")
include("numerics/polynomials.jl")
include("numerics/interpolation.jl")
include("numerics/bracket.jl")
include("model/spectral_shapes.jl")
include("forward_model/transport.jl")
include("diagnostics/column_ratios.jl")
include("retrieval/acceptance.jl")
include("retrieval/first_guess.jl")
include("jacobians/methods.jl")
include("numerics/backends.jl")
include("model/state_kinds.jl")
include("model/window_options.jl")
include("model/state.jl")
include("model/window.jl")
include("model/potassium_defaults.jl")
include("numerics/backend_arrays.jl")
include("numerics/chunk_staging.jl")
include("model/recipe.jl")
include("model/profiles.jl")

# Inputs and source preparation
include("io/software_provenance.jl")
include("io/writers/constants.jl")
include("io/writers/product_types.jl")
include("spectroscopy/optics_policies.jl")
include("io/recipe_labels.jl")
include("io/read_recipe.jl")
include("model/oco_geometry.jl")
include("model/hydrostatic_layers.jl")
include("model/oco_detector_quality.jl")
include("io/read_run.jl")
include("io/run_options.jl")
include("model/assembly.jl")
include("model/scene.jl")
include("model/scene_fields.jl")
include("model/scene_names.jl")
include("io/spectroscopy_sources.jl")
include("spectroscopy/table_support.jl")
include("spectroscopy/cross_sections.jl")
include("spectroscopy/layer_optical_depth.jl")
include("spectroscopy/window_optics.jl")
include("spectroscopy/batched_layer_optics.jl")
include("model/prepare_window.jl")
include("model/prepare_sounding.jl")
include("io/prepared_scenes.jl")

# Radiance, derivatives and inversion
include("forward_model/state_terms.jl")
include("forward_model/optical_depth.jl")
include("forward_model/state_rows.jl")
include("forward_model/potassium_line.jl")
include("forward_model/radiance.jl")
include("forward_model/instrument_response.jl")
include("forward_model/window_design.jl")
include("forward_model/group_design.jl")
include("jacobians/selection.jl")
include("jacobians/radiance_derivatives.jl")
include("jacobians/detector_jacobian.jl")
include("retrieval/fit_space.jl")
include("diagnostics/continuum.jl")
include("retrieval/sequence_priors.jl")
include("retrieval/solver_inputs.jl")
include("retrieval/gas_columns.jl")
include("retrieval/potassium_product.jl")
include("retrieval/fit_result.jl")
include("retrieval/solve.jl")
include("retrieval/retrieve.jl")
include("retrieval/potassium_detection.jl")
include("retrieval/quick_potassium_parameters.jl")
include("retrieval/quick_potassium_template.jl")
include("retrieval/quick_potassium.jl")
include("diagnostics/sounding_products.jl")
include("retrieval/screened_fit.jl")
include("retrieval/batched_fit.jl")
include("diagnostics/comparison.jl")

# File products and run orchestration
include("io/inspect.jl")
include("io/prior_audit.jl")
include("io/sequence_checkpoint.jl")
include("io/continuum.jl")
include("io/run_metadata.jl")
include("io/run.jl")
include("io/tai93.jl")
include("io/writers/description.jl")
include("io/writers/columns.jl")
include("io/writers/extraction.jl")
include("io/writers/l1b.jl")
include("io/writers/assembly.jl")
include("io/writers/output_files.jl")
include("io/writers/products.jl")
include("io/writers/readers.jl")
include("io/writers/catalog.jl")
include("io/cli.jl")

# Evaluate during precompilation or an uncached module load. A run then records
# the loaded code's source snapshot, even if the checkout is edited afterward.
const SOFTWARE_SOURCE_SHA256 = (
    imapdoas=software_source_sha256(dirname(@__DIR__);track=true),
    optimal_estimation=software_source_sha256(OE),
    atmospheric_absorption=software_source_sha256(AA),
)

end
