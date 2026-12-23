using Test, IMAPDOAS, HDF5, LinearAlgebra
import TOML

# Two homogeneous absorbing slabs with distinct internal sources. The upper
# slab attenuates the lower slab's emission along the outgoing leg.
struct AnalyticSlab <: AbstractRadiativeTransfer end

function IMAPDOAS.parse_radiative_transfer(::Val{:analytic_slab}, table, directory)
    IMAPDOAS.fields(table,("model",),"radiative_transfer")
    return AnalyticSlab()
end
IMAPDOAS.transport_name(::AnalyticSlab) = "analytic_slab"
IMAPDOAS.scene_datasets(::AnalyticSlab) = ("slab_source",)

function IMAPDOAS.prepare_transport(::AnalyticSlab, raw, window, context)
    window.path isa ReflectedSun && isnothing(window.potassium) ||
        throw(ArgumentError("the analytic slab requires reflected sunlight and no potassium"))
    depth = context.optical_depth["CO2"]
    size(depth,2) == 2 && context.pressure_hpa == [300.,800.] ||
        throw(ArgumentError("the analytic slab requires two layers ordered top to bottom"))
    source = Matrix{context.precision}(IMAPDOAS.sample(raw,"slab_source"))
    size(source) == size(depth) || throw(DimensionMismatch("one source per wavelength and layer"))
    return (;depth,source)
end

function IMAPDOAS.transport_evaluator(::AnalyticSlab, prepared, backend, c)
    put(x) = IMAPDOAS.to_backend(backend,x)
    gas = only(c.states)
    gas.id == "upper" && gas.kind isa GasScale && gas.pressure_hpa == (0.,500.) ||
        throw(ArgumentError("the analytic slab supports only an upper layer scale"))
    all(isone,c.telluric_doppler_factor) && all(isone,c.solar_to_instrument_doppler_factor) &&
        c.wavelength_nm == c.absorption_wavelength_nm == c.solar_wavelength_nm ||
        throw(ArgumentError("the analytic slab requires coincident rest-frame wavelength grids"))
    i = only(findall(==(gas.id),c.state_ids))
    upper,lower = put(prepared.depth[:,1]),put(prepared.depth[:,2])
    Bupper,Blower = put(prepared.source[:,1]),put(prepared.source[:,2])
    sun = put(reshape(c.incident_airmass[c.columns],1,:))
    view_airmass = put(reshape(c.viewing_airmass[c.columns],1,:))
    solar,shape = put(c.solar),put(c.emission_shape)
    x = c.wavelength_nm ./ c.half_width_nm
    P = put([IMAPDOAS.basis_value(c.window.polynomial.basis,k,z) for z in x, k in 1:c.polynomial_order])
    upper_transmission = similar(upper,length(upper),length(c.columns))
    lower_transmission = exp.(-lower .* view_airmass)
    function evaluate!(fine,state)
        @views begin
            scale = state[i:i,:]
            reflected = fine[:,1,:]
            @. upper_transmission = exp(-upper * scale * view_airmass)
            @. reflected = solar * exp(-(sun + view_airmass) * (upper * scale + lower))
            for k in 1:c.polynomial_order
                fine[:,k+1,:] .= reflected .* P[:,k]
            end
            if c.window.emission isa SurfaceSIF
                fine[:,c.polynomial_order+2,:] .= shape .* upper_transmission .* lower_transmission
            elseif c.window.emission isa ApparentSIF
                fine[:,c.polynomial_order+2,:] .= shape
            end
            @. fine[:,end,:] = Bupper * (1 - upper_transmission) +
                upper_transmission * Blower * (1 - lower_transmission)
        end
        return nothing
    end
end

function check_transport(backend)
    λ = collect(range(759.7,760.3;length=61))
    detector = 2:2:60
    d = λ[detector]
    x = (λ .- 760) ./ 0.3
    P = hcat(ones(length(x)),x,2x.^2 .- 1)
    response = zeros(length(d),length(λ))
    for (i,j) in pairs(detector)
        response[i,j-1:j+1] .= (0.31,0.14,0.55)
    end
    τ = hcat(@.(0.2 * exp(-((x+0.13)/0.19)^2)),@.(0.12 * exp(-((x-0.12)/0.42)^2)))
    B = hcat(0.36 .+ 0.12x,0.22 .- 0.07x)
    solar = @. 1 - 0.11 * exp(-((x-0.25)/0.08)^2)
    sif_shape = 1 .+ 0.08x
    incident = [1.37,1.64]
    viewing = [1.67,1.29]
    truth = [1.07,0.84]
    coefficients = [0.81,0.045,0.025,0.032]
    noise = 5e-5
    gas = State(:upper,GasScale();species="CO2",pressure_hpa=(0.,500.),
                prior=GaussianPrior(0.92,0.35),step=1e-4)

    for placement in (BeforeILS(),AfterILS())
        window = Window(:slab;range_nm=extrema(λ),states=(gas.id,),
                        polynomial=Polynomial(Chebyshev(),2),continuum=placement,emission=SurfaceSIF())
        function reference(scale,c,j)
            upper = exp.(-viewing[j]*scale .* τ[:,1])
            lower = exp.(-viewing[j] .* τ[:,2])
            reflected = solar .* exp.(-(incident[j]+viewing[j]) .* (scale*τ[:,1] + τ[:,2]))
            continuum = placement isa BeforeILS ? response*(reflected .* (P*c[1:3])) :
                                                  (response*reflected) .* (P[detector,:]*c[1:3])
            brightness = B[:,1] .* (1 .- upper) .+ (upper .- upper.*lower) .* B[:,2]
            return continuum + response*(brightness + c[4] .* sif_shape .* upper .* lower)
        end
        measured = hcat((reference(s,coefficients,j) for (j,s) in pairs(truth))...)
        data = Dict("wavelength_nm"=>λ,"detector_nm"=>d,"response"=>response,
                    "solar"=>solar,"sif_shape"=>sif_shape,"sif_reference_nm"=>760., "slab_source"=>B,
                    "incident_airmass"=>incident,"viewing_airmass"=>viewing,"pressure_hpa"=>[300.,800.],
                    "optical_depth/CO2"=>τ,"radiance"=>measured,"noise_sigma"=>fill(noise,length(d),2))
        model = RetrievalModel((window,gas);radiative_transfer=AnalyticSlab())
        mktempdir() do dir
            function write_scene(path,data)
                h5open(path,"w") do file
                    group = create_group(file,"windows/slab")
                    for (name,values) in data
                        group[name] = values
                    end
                end
                return path
            end
            input = write_scene(joinpath(dir,"slab.h5"),data)
            scene = only(prepare(model,input;backend))
            for (j,s) in pairs(truth)
                @test simulate(scene,coefficients,[s];sounding=j) ≈ measured[:,j] atol=2e-13
                @test simulate(scene,zeros(4),[s+0.1];sounding=j) ≈ reference(s+0.1,zeros(4),j) atol=2e-13
            end
            # The placement changes only the forward model checked above; the
            # retrieval and the run output are checked with one placement.
            if placement isa BeforeILS
                fits = only(retrieve(model,scene;backend)).fits
                for (j,fit) in pairs(fits)
                    @test fit.status === :converged
                    @test fit.names == ["slab.P0","slab.P1","slab.P2","slab.sif","upper"]
                    @test fit.state ≈ [coefficients;truth[j]] atol=2e-5
                    @test maximum(abs,fit.residual) < 0.01noise
                    s,c = fit.state[end],fit.state[1:4]
                    baseline = reference(s,zeros(4),j)
                    linear = hcat((reference(s,delta,j) - baseline for delta in eachcol(Matrix(1.0I,4,4)))...)
                    derivative = (reference(s+1e-5,c,j) - reference(s-1e-5,c,j)) / 2e-5
                    J = hcat(linear,derivative) ./ noise
                    cov = inv(Symmetric(J' * J + Diagonal([0.,0.,0.,0.,inv(0.35^2)])))
                    @test fit.covariance ≈ cov rtol=3e-6
                end
                if backend isa CPU
                    # A product holds one spectrum per scene: the run fits the first observation.
                    single = merge(data,Dict("radiance"=>measured[:,1:1],"noise_sigma"=>fill(noise,length(d),1),
                                            "incident_airmass"=>incident[1:1],"viewing_airmass"=>viewing[1:1]))
                    run = Run(model;scene=write_scene(joinpath(dir,"single.h5"),single),output=joinpath(dir,"fit.nc"))
                    a = IMAPDOAS.RetrievalIO.read_attributes(IMAPDOAS.RetrievalIO.CDF5(),run_retrieval(run))
                    @test a["radiative_transfer"] == "analytic_slab"
                    # Prepared transport has no analytic window Jacobian.
                    @test a["nonlinear_jacobian_requested"] == "analytic"
                    @test a["nonlinear_jacobian"] == "finite_difference"
                    @test a["nonlinear_jacobian_finite_difference_reason"] ==
                          "no analytic derivative for radiative_transfer analytic_slab"
                end
            end
        end
    end
end

function check_transport_config()
    spec = TOML.parse("""
        recipe_version = 1
        [windows.band]
        range_nm = [755.0, 756.0]
        """)
    default = Recipe(spec)
    @test default.radiative_transfer === NonScattering()
    spec["radiative_transfer"] = Dict("model"=>"non_scattering")
    @test Recipe(spec).radiative_transfer === default.radiative_transfer
    spec["radiative_transfer"]["typo"] = "invalid"
    @test_throws "unknown field radiative_transfer.typo" Recipe(spec)
    spec["radiative_transfer"] = Dict("model"=>"unregistered")
    @test_throws "unknown radiative_transfer.model" Recipe(spec)
    spec["radiative_transfer"] = Dict("model"=>1)
    @test_throws "radiative_transfer.model must be a nonempty string" Recipe(spec)
    spec["radiative_transfer"] = Dict("model"=>"analytic_slab")
    @test Recipe(spec).radiative_transfer === AnalyticSlab()
    @test occursin("Radiative transfer: analytic_slab",sprint(inspect,Recipe(spec)))
    spec["windows"]["band"]["fit_space"] = "log_radiance"
    @test_throws "requires radiance fit space" Recipe(spec)
end

@testset "A radiative transfer model defined outside IMAPDOAS" begin
    check_transport(CPU())
    check_transport_config()
end
