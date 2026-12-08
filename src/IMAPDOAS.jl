module IMAPDOAS

using HDF5: h5open, attributes, Dataset, File, Group, create_group
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index
using LinearAlgebra: Diagonal, dot, tr, rank, SingularException, PosDefException, LAPACKException
using SparseArrays: sparse, SparseMatrixCSC
using SHA: sha256
import TOML
using TOML: parsefile
import OptimalEstimation as OE
import AtmosphericAbsorption as AA

export RetrievalModel, Recipe, Window, State, Run, CPU, NVIDIA, read_recipe, read_run, inspect,
    prepare, simulate, compare_models, retrieve, retrieve_batch, run_retrieval, validate, profile_diagnostics, ColumnRatio, column_ratio, IDPCloudScreen, main,
    AbstractRadiativeTransfer, NonScattering, parse_radiative_transfer, prepare_transport, transport_evaluator, transport_name,
    optical_depth, response_matrix, GasScale, GasLogScale, Shift, WavelengthCalibration, SolarStretch, ResidualSolarVelocity, ReflectorPressure, EffectiveOxygenPath, PotassiumWidth,
    GasProfile, PressureLayers, ArchivedOCOSubcolumns, ProfileModes, ProfilePrior, ColumnScale, eigenprofile,
    FullLayerOptics, ArchivedAbscoSubcolumnOptics,
    DetectorOffset, FlatShape, TabulatedShape,
    Polynomial, Legendre, Chebyshev, Monomial, DetectorPolynomial,
    RadianceSpace, LogRadianceSpace, RelativeSIF, BeforeILS, AfterILS, NoEmission, ApparentSIF, SurfaceSIF, SpectralScene, DirectSun, ReflectedSun,
    PotassiumLine, SpikeEOFPolicy, PotassiumDetection,
    PreparedSolar, ToonSolar, TabulatedSolar, SolarBands, SolarSplineBands, PreparedDepth, PreparedCrossSection,
    Gas, Isotopologue, gas_id, HitranLines, AbscoTable, InterpolatedTable, PreparedResponse, MeasuredResponse,
    AbstractValueSource, Specified, SceneField, PhysicalEstimate, FixedInput, AbstractStatePrior, Uninformative, GaussianPrior,
    AbstractSequencePolicy, Independent, PreviousAccepted, ResolvedPrior, PreparedPriorContext, estimate, parse_provider, provider_provenance,
    GasReference, GasVMR, PressureTableVMR, SolarRelativeVelocity, SpacecraftLOSVelocity, OCOGeometry, OCOMeteorology,
    OCOGeometryContext, GasProfileContext, PreparedPhysicalContext, explain_prior

include("providers.jl")
include("software_provenance.jl")
include("solar.jl")
include("priors.jl")
include("physical_priors.jl")
include("polynomials.jl")
include("spectral_shapes.jl")
include("transport.jl")
include("column_ratios.jl")
include("recipe.jl")
include("profiles.jl")
include("model.jl")
include("absorption.jl")
include("scene.jl")
include("forward.jl")
include("fit_space.jl")
include("retrieval.jl")
include("potassium_detection.jl")
include("screened_retrieval.jl")
include("prior_audit.jl")
include("sequence_checkpoint.jl")
include("run.jl")
include("comparison.jl")

# Evaluate during precompilation or an uncached module load. A run then records
# the loaded code's source snapshot, even if the checkout is edited afterward.
const SOFTWARE_SOURCE_SHA256 = (
    imapdoas=software_source_sha256(dirname(@__DIR__);track=true),
    optimal_estimation=software_source_sha256(OE),
    atmospheric_absorption=software_source_sha256(AA),
)

end
