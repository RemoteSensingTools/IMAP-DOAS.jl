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
