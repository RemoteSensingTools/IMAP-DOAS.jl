module IMAPDOAS

import HDF5
using HDF5: h5open, attributes, Dataset, File, Group, create_group
import KernelAbstractions as KA
import Adapt
using KernelAbstractions: @kernel, @index
using LinearAlgebra: Diagonal, diag, dot, tr, rank, SingularException, PosDefException, LAPACKException
using SparseArrays: sparse, SparseMatrixCSC
using SHA: sha256
import TOML
using TOML: parsefile
import OptimalEstimationRetrievals as OE
import AtmosphericAbsorption as AA
import RetrievalIO
import Dates
# Loaded for its RetrievalIO extension: Blosc codecs for Zarr products.
import Blosc

export RetrievalModel, Recipe, Window, State, Run, CPU, NVIDIA, read_recipe, read_run, inspect,
    AnalyticJacobian, FiniteDifferenceJacobian, FitAcceptance, ConvergedOnly, DecrementBounded, ReducedChi2Ceiling, AbstractFirstGuess, RecipeFirstGuess, PreviousFootprintMedian, SpectralInterpolant, LinearInterpolant, CatmullRomInterpolant,
    ContinuumModel, continuum_model, fitted_continuum, fitted_continuum_sigma, ContinuumOnly, WithFluorescence, WithinWindow, Extrapolate,
    WavelengthCoordinate, DetectorCoordinate,
    prepare, prepare_retrieval, PreparedRetrieval, simulate, compare_models, retrieve, retrieve_batch, run_retrieval, validate, profile_diagnostics, ColumnRatio, column_ratio, IDPCloudScreen, main,
    AbstractRadiativeTransfer, NonScattering, parse_radiative_transfer, prepare_transport, transport_evaluator, transport_name,
    optical_depth, response_matrix, GasScale, GasLogScale, Shift, WavelengthCalibration, SolarStretch, ResidualSolarVelocity, ReflectorPressure, EffectiveOxygenPath, PotassiumWidth,
    GasProfile, PressureLayers, ArchivedOCOSubcolumns, ProfileModes, ProfilePrior, ColumnScale, eigenprofile,
    FullLayerOptics, ArchivedAbscoSubcolumnOptics, BatchedLayerOptics,
    WarnTableNodes, ErrorTableNodes, AllowTableNodes,
    DetectorOffset, FlatShape, TabulatedShape,
    Polynomial, Legendre, Chebyshev, Monomial, DetectorPolynomial,
    RadianceSpace, LogRadianceSpace, RelativeSIF, BeforeILS, AfterILS, NoEmission, ApparentSIF, SurfaceSIF, SpectralScene, DirectSun, ReflectedSun,
    PotassiumLine, SpikeEOFPolicy, PotassiumDetection,
    PreparedSolar, ToonSolar, TabulatedSolar, SolarBands, SolarSplineBands, PreparedDepth, PreparedCrossSection,
    Gas, Isotopologue, gas_id, HitranLines, AbscoTable, InterpolatedTable, PreparedResponse, MeasuredResponse,
    AbstractValueSource, Specified, SceneField, PhysicalEstimate, FixedInput, AbstractStatePrior, Uninformative, GaussianPrior,
    AbstractSequencePolicy, Independent, PreviousAccepted, ResolvedPrior, PreparedPriorContext, estimate, parse_provider, provider_provenance,
    GasReference, GasVMR, PressureTableVMR, SolarRelativeVelocity, SpacecraftLOSVelocity, OCOGeometry, OCOMeteorology,
    OCOGeometryContext, GasProfileContext, PreparedPhysicalContext, explain_prior,
    ProductOutput, SoundingGroupsHDF5, ColumnarOutput, SpectraPolicy, NoSpectra, SampledSpectra, AllSpectra,
    PackedCovariance, FullCovariance, ProductSchemaViolation, read_averaging_kernel, read_covariance,
    catalog_entry, write_catalog

include("constants.jl")
include("providers.jl")
include("software_provenance.jl")
include("solar.jl")
include("priors.jl")
include("physical_priors.jl")
include("polynomials.jl")
include("interpolation.jl")
include("spectral_shapes.jl")
include("transport.jl")
include("column_ratios.jl")
include("sounding_products.jl")
include("acceptance.jl")
include("first_guess.jl")
include("writers/constants.jl")
include("writers/product_types.jl")
include("recipe.jl")
include("profiles.jl")
include("model.jl")
include("absorption.jl")
include("scene.jl")
include("state_terms.jl")
include("batched_layer_optics.jl")
include("forward.jl")
include("jacobian.jl")
include("fit_space.jl")
include("continuum.jl")
include("retrieval.jl")
include("potassium_detection.jl")
include("screened_retrieval.jl")
include("stacked_retrieval.jl")
include("prior_audit.jl")
include("sequence_checkpoint.jl")
include("run.jl")
include("writers/description.jl")
include("writers/columns.jl")
include("writers/extraction.jl")
include("writers/l1b.jl")
include("writers/assembly.jl")
include("writers/products.jl")
include("writers/readers.jl")
include("writers/catalog.jl")
include("comparison.jl")

# Evaluate during precompilation or an uncached module load. A run then records
# the loaded code's source snapshot, even if the checkout is edited afterward.
const SOFTWARE_SOURCE_SHA256 = (
    imapdoas=software_source_sha256(dirname(@__DIR__);track=true),
    optimal_estimation=software_source_sha256(OE),
    atmospheric_absorption=software_source_sha256(AA),
)

end
