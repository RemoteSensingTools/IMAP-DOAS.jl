using Test, IMAPDOAS, HDF5, LinearAlgebra
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

@testset "Prepared file fields keep precision and ownership" begin
    IM = IMAPDOAS
    for T in (Float32,Float64)
        p=T[300,900]
        @test (@inferred IM.scene_vector(T,p)) == p
        @test IM.scene_vector(T,p) !== p
        @test (@inferred IM.bycolumn(p,2,T)) == reshape(p,2,1)
        @test (@inferred IM.bycolumn(hcat(p,p),2,T)) == hcat(p,p)
        @test (@inferred IM.per_sounding(T(1.1),2,T)) == fill(T(1.1),2)
        @test (@inferred IM.per_sounding(reshape(p,1,:),2,T)) == p
        @test_throws DimensionMismatch IM.bycolumn(zeros(T,2,1,1),2,T)
        @test_throws ArgumentError IM.bycolumn(zeros(T,2,0),2,T)
        raw=Dict{String,Any}("dry_air_column"=>T(3e24),"prior_vmr/CO2"=>T[419e-6])
        col = IM.gas_column(raw,"CO2")
        @test eltype(col) === T && col == T(3e24) .* T[419e-6]
        sigma=reshape(T[.1,.2],2,1); raw["cross_section_cm2/CO2"]=sigma
        @test isequal(IM.depth_from(IM.PreparedCrossSection(),raw,"CO2",[1.,2.],[100.]),sigma.*reshape(col,1,:))
        raw["prior_vmr/CO2"]=T(419e-6);raw["dry_air_column"]=T[3e24]
        @test IM.gas_column(raw,"CO2")==col
        wl=collect(range(758.,759.;length=8))
        w=Window(:check;range_nm=(wl[2],wl[end-1]),states=())
        # Excluded detectors may carry file fill values outside the flag's integer domain.
        flags=[NaN;collect(1.:6.);NaN]
        source=Dict{String,Any}("wavelength_nm"=>wl,"detector_nm"=>wl,"response"=>Matrix{T}(I,8,8),"radiance"=>ones(T,8),"noise_sigma"=>ones(T,8),"solar"=>ones(T,8),"detector_flag"=>flags)
        scene=prepare(RetrievalModel((w,)),Dict("check"=>source);precision=T)
        out=only(only(scene.groups))
        @test out.flag==1:6 && out.solar==ones(T,8)
        source["solar"][1]=0;source["radiance"][2]=0
        @test out.solar[1]==one(T) && out.y[1,1]==one(T)
    end
end

"""An absorbing window on the fine grid `λ` whose last detector reads its node 92, and a model that fits its shift."""
function shifted_band()
    λ = collect(range(758.,759.;length=101))
    centers = 11:10:91
    response = zeros(length(centers),length(λ))
    for (i,k) in enumerate(centers)
        response[i,k-1:k+1] .= (0.25,0.5,0.25)
    end
    line(center) = @. 0.4*exp(-((λ-center)/0.05)^2)
    data = Dict{String,Any}("wavelength_nm"=>λ,"detector_nm"=>λ[centers],"response"=>response,"solar"=>1 .- line(758.3),
        "pressure_hpa"=>[800.],"optical_depth/O2"=>reshape(line(758.6),:,1),"incident_airmass"=>1.2,"viewing_airmass"=>1.1,
        "radiance"=>ones(length(centers)),"noise_sigma"=>fill(0.01,length(centers)))
    return λ, data, band_model(:shift,Specified(0.))
end
band_model(state,center) = RetrievalModel((Window(:band;range_nm=(758,759),fixed_gases=(:O2,),states=(state,)),
                                           State(state,Shift();prior=GaussianPrior(center,1.),lower=-5,upper=5)))

# A scene input that is misspelled, missing or too short is an error, never a default or a held end value.
@testset "A scene window with a wrong name, no air mass or a short table is refused" begin
    λ, data, model = shifted_band()
    build(changes...) = prepare(model,Dict("band"=>merge(data,Dict(changes...))))
    without(key,changes...) = prepare(model,Dict("band"=>merge(filter(p -> first(p) != key,data),Dict(changes...))))
    @test build() isa SpectralScene

    @test_throws "unknown dataset incident_air_mass; the closest valid names are incident_airmass" without("incident_airmass","incident_air_mass"=>1.2)
    @test_throws "unknown dataset optical_depth/02; the closest valid names are optical_depth/O2" build("optical_depth/02"=>data["optical_depth/O2"])
    # The golden scenes keep the velocity a Doppler factor was computed from; alone it would be ignored.
    @test build("solar_relative_velocity_mps"=>120.,"solar_doppler_factor"=>1+4e-7) isa SpectralScene
    @test_throws "unknown dataset solar_relative_velocity_mps; the closest valid names are solar_relative_velocity_m_s" build("solar_relative_velocity_mps"=>120.)
    @test_throws "scene window band has no viewing_airmass" without("viewing_airmass")
    @test_throws "no dataset noise_sigma" without("noise_sigma")

    # The last detector reads node 92. A table may end one step before, at node 91, as under a small Doppler shift.
    solar(n) = ("solar_wavelength_nm"=>λ[1:n],"solar"=>data["solar"][1:n])
    absorption(n) = ("absorption_wavelength_nm"=>λ[1:n],"optical_depth/O2"=>data["optical_depth/O2"][1:n,:])
    @test build(solar(91)...,absorption(91)...) isa SpectralScene
    @test_throws "the solar table of window band spans only" build(solar(90)...)
    @test_throws "the gas table of window band spans only" build(absorption(90)...)

    # The scene guide and the reader know the same names.
    guide = read(joinpath(@__DIR__,"..","docs","scene.md"),String)
    groups = (IMAPDOAS.SCENE_GAS_GROUPS...,IMAPDOAS.SCENE_STATE_GROUPS...)
    @test all(name -> occursin("`$name`",guide),IMAPDOAS.SCENE_WINDOW_DATASETS) && all(group -> occursin("`$group/<",guide),groups)
    rows = [split(line,'|')[2] for line in split(guide,'\n') if startswith(line,"| `")]
    listed = [m[1] for row in rows for m in eachmatch(r"`([a-z0-9_]+)",row)]
    @test !isempty(listed) && issubset(listed,(IMAPDOAS.SCENE_WINDOW_DATASETS...,groups...))
end

# Sensitivity studies fit one scene with recipes that differ in their states, prior sources or gases.
@testset "One scene serves several recipes" begin
    _, data, model = shifted_band()
    renamed, guessed = band_model(:offset,Specified(0.)), band_model(:shift,SceneField("shift_guess"))
    scene = Dict("band"=>merge(data,Dict("shift_guess"=>0.5,"prior_sigma/shift"=>2.0)))
    @test length(compare_models((;model,renamed,guessed),scene).summary) == 3
    @test_throws "unknown dataset shift_guess" prepare(model,scene)

    # Alone, a prior of a state the recipe lacks may be misspelled: one warning for each name, not for each sounding.
    run = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    w758, w770 = run.recipe.windows
    fixed_pressure = RetrievalModel((w758,IMAPDOAS.with_fields(w770;states=["shift770"]),
                                     filter(s -> s.id != "pressure770",run.recipe.states)...))
    @test_logs (:warn,r"w770 has prior_mean/pressure770, which is not read") (:warn,r"prior_upper/pressure770") prepare(fixed_pressure,run.scene)

    # Native input: gases are checked against all models, and each model gets its own.
    carbon = RetrievalModel((Window(:band;range_nm=(758,759),fixed_gases=(:CO2,)),))
    input = IMAPDOAS.OCOInput(;l1b="l1b.h5",met="met.nc4",gas_vmr=Dict("CO2"=>4e-4))
    @test IMAPDOAS.check_input_names((carbon,model),input) === input
    @test isempty(IMAPDOAS.own_input(model,input).gas_vmr) && IMAPDOAS.own_input(carbon,input).gas_vmr == input.gas_vmr
end

@testset "Sum selected signed layer depths in place" begin
    for T in comparison_precisions()
        depth = T[0.1 -0.2 0.3; 0.4 0.5 -0.6]
        out = fill(T(NaN),2)
        for selected in (trues(3),BitVector([true,false,true]),falses(3))
            expected = vec(sum(depth[:,selected];dims=2))
            @test (@inferred IMAPDOAS.sum_layer_depth!(out,depth,selected)) === out
            @test isequal(out,expected)
        end
    end
end

@testset "Prepared HDF window reads close owned objects" begin
    IM = IMAPDOAS
    api = HDF5.API
    job = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    sources = IM.prepare_sources(job.recipe,job.recipe.spectroscopy,CPU())
    mktempdir() do dir
        path = joinpath(dir,"prepared.h5")
        h5open(job.scene,"r") do source
            h5open(path,"w") do target
                HDF5.copy_object(source,"soundings/005305",target,"scene")
            end
        end
        h5open(path,"r+") do file
            node = file["scene"]
            try
                prior = node["windows/w770/prior_mean/pressure770"]
                try
                    attributes(prior)["units"] = "hPa"
                finally
                    close(prior)
                end
                count_objects() = api.h5f_get_obj_count(file.id,api.H5F_OBJ_ALL | api.H5F_OBJ_LOCAL)
                before = count_objects()
                restore_gc = GC.enable(false)
                try
                    @test IM.quantity(node,"frame",0) == 5305
                    scene = IM.read_sounding(node,job.recipe,Float32,5305,4,sources)
                    @test length(scene.groups) == 2
                    @test count_objects() == before

                    HDF5.delete_object(node,"windows/w770")
                    node["windows/w770"] = [0.0]
                    @test_throws "must be a group" IM.read_sounding(node,job.recipe,Float32,5305,4,sources)
                    @test count_objects() == before
                finally
                    GC.enable(restore_gc)
                end
            finally
                close(node)
            end
        end
    end
end

# Group keys "1", "2", "10" sort as text; the soundings follow their frame metadata.
@testset "Prepared scene files order soundings by frame metadata" begin
    run = read_run(joinpath(@__DIR__,"..","examples","oco2","run.toml"))
    mktempdir() do dir
        renamed = joinpath(dir,"sequence.h5")
        h5open(renamed,"w") do output
            dst = create_group(output,"soundings")
            h5open(run.scene) do input
                for (key,frame) in zip(("1","2","10"),5305:5307)
                    HDF5.copy_object(input,"soundings/00$frame",dst,key)
                end
            end
        end
        scenes = prepare(run.recipe,renamed)
        @test [s.frame for s in scenes] == [5305,5306,5307]
        @test scenes[1].sounding_id == 2025071511271934
    end
end
