using IMAPDOAS, LinearAlgebra, Test, HDF5
using Statistics: std
using IMAPDOAS: Legendre, Chebyshev, Monomial, DetectorPolynomial, Polynomial

# A degree-2 continuum window with uneven detector samples and a detector-id
# gap, for each polynomial family, fit space and working precision.
const CONTINUUM_TEST_RANGE_NM = (759.5,760.5)
const CONTINUUM_TEST_SCALE = 2.0
const CONTINUUM_TEST_OFFSETS_NM = [-0.48,-0.31,-0.12,0.0,0.07,0.26,0.44]
const CONTINUUM_TEST_IDS = [30,31,33,36,37,40,41]
const CONTINUUM_TEST_COEFFICIENTS = [0.1,0.02,-0.03]
const CONTINUUM_TEST_SIF = 0.004
const CONTINUUM_TEST_COVARIANCE = [4.0 1.0 0.5 -1.5; 1.0 3.0 0.1 0.2; 0.5 0.1 2.0 -0.4; -1.5 0.2 -0.4 1.0] .* 1e-6
# A SIF shape tabulated about the window centre, normalized at its reference.
const CONTINUUM_TEST_SHAPE_OFFSETS_NM = collect(-0.6:0.1:0.6)
const CONTINUUM_TEST_SHAPE = [1.0 - 0.3*x for x in CONTINUUM_TEST_SHAPE_OFFSETS_NM]
# Monte Carlo check of the delta-method σ: samples and relative tolerance.
const CONTINUUM_MONTE_CARLO_SAMPLES = 200_000
const CONTINUUM_MONTE_CARLO_RTOL = 0.02
# Rounding allowance, in units of the combined relative precision.
const CONTINUUM_TEST_ULPS = 8

continuum_center() = sum(CONTINUUM_TEST_RANGE_NM)/2

# A prepared-window stand-in with the fields `continuum_model` reads.
function continuum_test_window(basis,space,emission,::Type{T}) where T
    states = (space isa LogRadianceSpace && !(emission isa NoEmission)) ? ((;id="f",kind=RelativeSIF()),) : ()
    # A scene-supplied (`nothing`) SIF shape that is not flat.
    window = (; id="w",degree=2,polynomial=Polynomial(basis,2),fit_space=space,emission,range_nm=CONTINUUM_TEST_RANGE_NM,
              sif_shape=nothing)
    return (; window,states,center_nm=continuum_center(),detector_offset_nm=T.(CONTINUUM_TEST_OFFSETS_NM),detector_ids=CONTINUUM_TEST_IDS,
              radiance_scale=CONTINUUM_TEST_SCALE,emission_wavelength_nm=T.(CONTINUUM_TEST_SHAPE_OFFSETS_NM),
              emission_shape=T.(CONTINUUM_TEST_SHAPE),interpolant=CatmullRomInterpolant())
end
fluorescence_name(::RadianceSpace) = "w.sif"
fluorescence_name(::LogRadianceSpace) = "f"
function continuum_test_fit(space,emission)
    names = ["w.P0","w.P1","w.P2",fluorescence_name(space)]
    return (; names,product_state=[CONTINUUM_TEST_COEFFICIENTS; CONTINUUM_TEST_SIF],covariance=CONTINUUM_TEST_COVARIANCE)
end

# The forward model's own continuum term at the detector samples: the post-ILS
# basis matrix the design uses, and for wavelength families the fine-grid
# kernel recurrence at the same coordinates.
forward_continuum(w) = IMAPDOAS.continuum_basis(w.window.polynomial,w.detector_offset_nm,w.detector_ids,eltype(w.detector_offset_nm)(diff(collect(w.window.range_nm))[1]/2)) *
                       eltype(w.detector_offset_nm).(CONTINUUM_TEST_COEFFICIENTS)
function kernel_continuum(basis,w)
    half = eltype(w.detector_offset_nm)(diff(collect(w.window.range_nm))[1]/2)
    map(w.detector_offset_nm) do d
        x = d/half
        previous, current, value = one(x), x, eltype(w.detector_offset_nm)(CONTINUUM_TEST_COEFFICIENTS[1])
        for n in 1:2
            value += eltype(w.detector_offset_nm)(CONTINUUM_TEST_COEFFICIENTS[n+1])*current
            previous, current = current, IMAPDOAS.next_term(basis,n,x,previous,current)
        end
        value
    end
end
level(::RadianceSpace,P) = P
level(::LogRadianceSpace,P) = exp.(P)

"""
The reconstructed continuum of every family, fit space and precision against
the forward model's continuum term across the window, its σ against Monte
Carlo, the fluorescence-inclusive level, the window check and NaN fills.
"""
function check_continuum_model()
    for T in (Float32,Float64), space in (RadianceSpace(),LogRadianceSpace()),
            basis in (Legendre(),Chebyshev(),Monomial(),DetectorPolynomial())
        emission = ApparentSIF()
        w = continuum_test_window(basis,space,emission,T)
        fit = continuum_test_fit(space,emission)
        model = continuum_model(fit,w)
        λ = w.center_nm .+ Float64.(w.detector_offset_nm)
        # Working precision plus the Float64 cancellation of an absolute
        # wavelength (≈760 nm) against the window centre (half-width 0.5 nm).
        tol = CONTINUUM_TEST_ULPS*(eps(T) + eps(Float64)*w.center_nm/(diff(collect(CONTINUUM_TEST_RANGE_NM))[1]/2))
        @test fitted_continuum(model,λ) ≈ CONTINUUM_TEST_SCALE .* Float64.(level(space,forward_continuum(w))) rtol=tol
        if !(basis isa DetectorPolynomial)
            @test fitted_continuum(model,λ) ≈ CONTINUUM_TEST_SCALE .* Float64.(level(space,kernel_continuum(basis,w))) rtol=tol
        end
        # The stored reference level is the model at its reference wavelength.
        reference = IMAPDOAS.reference_level(model,ContinuumOnly())
        @test fitted_continuum(model,reference.wavelength_nm) == reference.radiance
        @test reference.wavelength_nm ≈ (basis isa DetectorPolynomial ? w.center_nm + w.detector_offset_nm[IMAPDOAS.middle_index(w.detector_offset_nm)] : w.center_nm)
        # σ: the delta method against the spread of sampled coefficients. The
        # covariance is Float64 in either working precision, so one suffices.
        if T === Float64
            check_continuum_sigma(model,λ[2],ContinuumOnly())
            check_continuum_sigma(model,λ[end-1],WithFluorescence())
        end
        # Fluorescence-inclusive level.
        φ = [IMAPDOAS.basis_value(basis,k,IMAPDOAS.polynomial_coordinate(model.coordinate,λ[3])) for k in 0:2]
        P = dot(φ,CONTINUUM_TEST_COEFFICIENTS)
        @test fitted_continuum(model,λ[3],WithFluorescence()) ≈ CONTINUUM_TEST_SCALE*with_fluorescence(space,P,w,λ[3]) rtol=tol
        # Outside the window only on request.
        outside = CONTINUUM_TEST_RANGE_NM[2] + 0.1
        @test_throws ArgumentError fitted_continuum(model,outside)
        @test isfinite(fitted_continuum(model,outside,ContinuumOnly(),Extrapolate()))
    end
    # Without emission the fluorescence-inclusive level is the continuum alone.
    w = continuum_test_window(Legendre(),RadianceSpace(),NoEmission(),Float64)
    model = continuum_model((;names=["w.P0","w.P1","w.P2"],product_state=CONTINUUM_TEST_COEFFICIENTS,
                              covariance=CONTINUUM_TEST_COVARIANCE[1:3,1:3]),w)
    @test fitted_continuum(model,w.center_nm,WithFluorescence()) == fitted_continuum(model,w.center_nm)
    # Hand values at the reference: P₂(0) is −½ for Legendre and −1 for Chebyshev.
    for (basis,value,variance) in ((Legendre(),0.1+0.5*0.03,(4.0-0.5+0.5)*1e-6),(Chebyshev(),0.1+0.03,(4.0-1.0+2.0)*1e-6),
                                   (Monomial(),0.1,4.0e-6),(DetectorPolynomial(),0.1,4.0e-6))
        m = continuum_model(continuum_test_fit(RadianceSpace(),ApparentSIF()),continuum_test_window(basis,RadianceSpace(),ApparentSIF(),Float64))
        r = IMAPDOAS.reference_level(m,ContinuumOnly())
        @test r.normalized ≈ value && r.normalized_sigma ≈ sqrt(variance)
        @test r.radiance ≈ CONTINUUM_TEST_SCALE*value
    end
    # A failed fit's NaN state gives a NaN continuum.
    failed = continuum_model((;names=["w.P0","w.P1","w.P2","w.sif"],product_state=fill(NaN,4),covariance=fill(NaN,4,4)),
                             continuum_test_window(Legendre(),RadianceSpace(),ApparentSIF(),Float64))
    @test all(isnan,(fitted_continuum(failed,continuum_center()),fitted_continuum_sigma(failed,continuum_center())))
    return nothing
end
with_fluorescence(::RadianceSpace,P,w,λ) =
    P + CONTINUUM_TEST_SIF*IMAPDOAS.shape_value(IMAPDOAS.TabulatedFluorescenceShape(Float64.(w.emission_wavelength_nm),Float64.(w.emission_shape),
                                                                                    w.interpolant,w.center_nm),λ)
with_fluorescence(::LogRadianceSpace,P,w,λ) = exp(P)*(1 + CONTINUUM_TEST_SIF)

function check_continuum_sigma(model,λ,terms)
    C = cholesky(Symmetric(model.covariance)).L
    n = length(model.coefficients)
    # Box–Muller normals from deterministic Kronecker sequences keep the check reproducible.
    values = map(1:CONTINUUM_MONTE_CARLO_SAMPLES) do i
        z = [box_muller(i,j) for j in 1:n]
        sampled = ContinuumModel(model.basis,model.space,model.coordinate,model.fluorescence,model.coefficients .+ C*z,
                                 model.covariance,model.radiance_scale,model.range_nm)
        fitted_continuum(sampled,λ,terms)
    end
    @test std(values) ≈ fitted_continuum_sigma(model,λ,terms) rtol=CONTINUUM_MONTE_CARLO_RTOL
end
# Square roots of primes give independent Kronecker sequences on (0,1).
const KRONECKER_STEPS = sqrt.([2,3,5,7,11,13,17,19])
function box_muller(i,j)
    u1 = mod(0.5 + i*KRONECKER_STEPS[2j-1],1)
    u2 = mod(0.5 + i*KRONECKER_STEPS[2j],1)
    return sqrt(-2log(u1))*cospi(2u2)
end

# The package's concrete state-kind types, with parametric kinds expanded over
# the package's concrete types within their parameter's bound.
struct ExternalTestKind <: IMAPDOAS.StateKind end
function concrete_kind_types(::Type{K}) where K
    package = [getfield(IMAPDOAS,n) for n in names(IMAPDOAS;all=true) if isdefined(IMAPDOAS,n)]
    types = filter(t -> (t isa DataType || t isa UnionAll) && t <: K && t !== K && !isabstracttype(t),package)
    concrete = Type[]
    for T in types
        if T isa UnionAll
            bound = T.var.ub
            append!(concrete,[T{P} for P in package if P isa DataType && P <: bound && !isabstracttype(P)])
        else
            push!(concrete,T)
        end
    end
    return concrete
end

"""Every state kind has one snake-case product label; recipe kinds keep their recipe name."""
function check_state_kind_labels()
    for (label,kind) in IMAPDOAS.STATE_KINDS
        @test IMAPDOAS.kind_label(kind) == label
    end
    @test IMAPDOAS.state_kind_label(ReflectorPressure(EffectiveOxygenPath())) == "effective_oxygen_path_pressure"
    @test IMAPDOAS.state_kind_label(WavelengthCalibration(1)) == "wavelength_calibration"
    # A kind without a label method is an error, not a guessed label.
    @test_throws MethodError IMAPDOAS.state_kind_label(ExternalTestKind())
    labelled = concrete_kind_types(IMAPDOAS.StateKind)
    @test ReflectorPressure{EffectiveOxygenPath} in labelled
    labels = [IMAPDOAS.kind_label(T) for T in labelled]
    @test allunique(labels)
    @test all(label -> occursin(r"^[a-z0-9]+(_[a-z0-9]+)*$",label),labels)
    return nothing
end

"""
Every package state kind says how it moves the detector, the solar and the
telluric absorption wavelengths; there is no fallback, so a kind defined elsewhere must answer too.
"""
function check_state_kind_roles()
    for T in concrete_kind_types(IMAPDOAS.StateKind)
        @test hasmethod(IMAPDOAS.detector_wavelength_role,Tuple{T}) && hasmethod(IMAPDOAS.moves_solar_wavelength,Tuple{T}) &&
              hasmethod(IMAPDOAS.moves_absorption_wavelength,Tuple{T})
    end
    @test_throws MethodError IMAPDOAS.moves_solar_wavelength(ExternalTestKind())
    @test_throws MethodError IMAPDOAS.moves_absorption_wavelength(ExternalTestKind())
    @test IMAPDOAS.moves_solar_support(SolarStretch()) && IMAPDOAS.moves_solar_support(WavelengthCalibration(1))
    @test !IMAPDOAS.moves_solar_support(Shift()) && !IMAPDOAS.moves_solar_support(GasScale())
end

@testset "Continuum model and state kind labels" begin
    check_continuum_model()
    check_state_kind_labels()
    check_state_kind_roles()
end
