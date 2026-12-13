# A native walking retrieval split into segments continues from each
# segment's columnar product exactly as one continuous run.
using HDF5: h5open, attributes
import IMAPDOAS as I
const RetrievalIO = I.RetrievalIO
using IMAPDOAS: read_run, prepare, run_retrieval
import InstrumentOperator
using Test
import TOML
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

@testset "Continue a native walking retrieval across segments" begin
    mktempdir() do dir
        l1, met = joinpath(dir,"l1b.h5"), joinpath(dir,"met.h5")
        ids = offline_l1(l1;frames=8)
        offline_met(met,ids;reduced=true)
        recipe_files(dir)
        file = walking_water_recipe!(dir)

        fire = ids[1,5]
        function job(name,frames,fps; prior=nothing,fires=[fire],l1b=l1,metfile=met,precision="Float32",step=0.002)
            native = Dict{String,Any}("l1b"=>l1b,"met"=>metfile,"frames"=>frames,"footprints"=>fps,"workers"=>2,
                                       "grid_step_nm"=>step,"pixel_ranges"=>Dict("a"=>[780,833]))
            isnothing(prior) || (native["continue_from"] = prior)
            # Every spectrum and the prior trace, for the comparison and explain_prior.
            product = Dict("format"=>"netcdf","spectra"=>"all","omit"=>String[])
            config = Dict("run_version"=>1,"recipe"=>"science.toml","output"=>name*".nc","product"=>product,
                          "precision"=>precision,"oco"=>native,"fire"=>Dict("sounding_ids"=>fires))
            path = joinpath(dir,name*".toml")
            open(io -> TOML.print(io,config;sorted=true),path,"w")
            return read_run(path)
        end

        frames = [1,2,3,4,5,6,8]
        whole = job("whole",frames,[1,8])
        initial = prepare(whole)
        h5open(l1,"r+") do f
            d = f["SoundingMeasurements/radiance_o2"]
            measured = read(d)
            for scene in initial
                scene.status == :ready || continue
                w = only(only(scene.groups))
                terms,states = I.layout((w,))
                c = Float32[endswith(id,".P0") ? 0.98 : endswith(id,".P1") ? 0.02 : 0.004 for id in terms]
                x = Float32[s.id=="shift" ? 0.4 + scene.frame/30 : 0.2 for s in states]
                photons = I.simulate(scene,c,x)
                if (scene.footprint,scene.frame) == (1,3)
                    photons .+= [isodd(i) ? 0.05f0 : -0.05f0 for i in eachindex(photons)]
                end
                measured[w.pixel,scene.footprint,scene.frame] .= photons .* w.radiance_scale
            end
            write(d,measured)
        end

        continuous = run_retrieval(whole)
        first_part = run_retrieval(job("part1",[1],[1,8];fires=Int64[]))
        second_part = run_retrieval(job("part2",[2,3],[1];prior=first_part))
        invalid_part = run_retrieval(job("invalid_part",[2],[8];prior=second_part))
        third_part = run_retrieval(job("part3",[3],[8];prior=invalid_part))
        fresh = job("part4",[4,5,6,8],[1,8];prior=third_part)
        @test I.validate(fresh) === fresh
        last_part = run_retrieval(fresh)

        science_fields = ("state","covariance","averaging_kernel","modeled","residual","mask","noise_sigma",
                          "nonlinear_initial","nonlinear_prior_mean","nonlinear_prior_sigma")
        read_column(file,name) = RetrievalIO.read_variable(RetrievalIO.CDF5(),file,name)
        row(x,r) = selectdim(x,ndims(x),r)
        function fits(file)
            status = read_column(file,"status")
            fields = [read_column(file,"a__"*key) for key in science_fields]
            Dict(id => (status[r],[row(x,r) for x in fields]) for (r,id) in enumerate(read_column(file,"sounding_id")))
        end
        segmented = merge(fits.((first_part,second_part,invalid_part,third_part,last_part))...)
        @test isequal(segmented,fits(continuous))

        # In memory, a run continues its checkpoint as run_retrieval does (P2-a);
        # the recipe-only batch starts every footprint from its recipe prior.
        resumed = job("part2_memory",[2,3],[1];prior=first_part)
        resumed_scenes = prepare(resumed)
        stored = fits(second_part)
        state_of(results) = only(only(results).fits).state
        continued = I.retrieve_batch(resumed,resumed_scenes)
        fresh = I.retrieve_batch(resumed.recipe,resumed_scenes)
        ready = findall(s -> s.status == :ready,resumed_scenes)
        @test !isempty(ready)
        @test all(k -> state_of(continued[k]) == first(last(stored[resumed_scenes[k].sounding_id])),ready)
        @test state_of(continued[first(ready)]) != state_of(fresh[first(ready)])
        @test_throws "must start after processed frame" I.retrieve_batch(job("overlap_memory",[1,2],[1];prior=first_part))
        @test_throws "acquisition order" I.retrieve_batch(resumed,reverse(resumed_scenes))
        attributes_of(file) = RetrievalIO.read_attributes(RetrievalIO.CDF5(),file)
        last_attributes = attributes_of(last_part)
        @test last_attributes["sequence_continued_from"] == basename(third_part)
        @test last_attributes["sequence_checkpoint_toml"] == attributes_of(continuous)["sequence_checkpoint_toml"]
        bindings = TOML.parse(last_attributes["sequence_checkpoint_toml"])["bindings"]
        for package in ("imapdoas","optimal_estimation","atmospheric_absorption","instrument_operator")
            key = package*"_source_sha256"
            @test bindings[key] == last_attributes[key]
        end
        trace(out,fp,frame,state="shift") = I.explain_prior(RetrievalIO.CDF5(),out,ids[fp,frame],state)
        @test trace(second_part,1,2).sequence_status == "previous_accepted"
        @test trace(second_part,1,2,"water").warm_started
        # The product stores the posterior sigma in Float32.
        @test trace(second_part,1,2).sigma ≈ hypot(trace(first_part,1,1).posterior_sigma,0.25) rtol=eps(Float32)
        @test trace(third_part,8,3).sequence_status == "frame_gap"  # first resumed fit follows an invalid segment
        @test trace(last_part,1,4).sequence_status == "previous_rejected"
        @test trace(last_part,1,5).sequence_status == "fire_change"  # into the fire sounding
        @test trace(last_part,1,6).sequence_status == "fire_change"  # and out of it
        @test trace(last_part,1,8).sequence_status == "frame_gap"
        water_anchor(fp,frame) = only(only(only(s.groups for s in initial if s.sounding_id == ids[fp,frame]))).h2o_anchor_kg_m2
        first_anchor, second_anchor = water_anchor(1,1), water_anchor(1,2)
        first_water = trace(first_part,1,1,"water").fitted
        @test trace(second_part,1,2,"water").initial == Float32(Float32(first_water+log(first_anchor))-log(second_anchor))

        wrong_l1 = joinpath(dir,"changed_l1b.h5")
        cp(l1,wrong_l1)
        h5open(wrong_l1,"r+") do h
            attributes(h)["revision"]="changed calibration input"
        end
        wrong_met = joinpath(dir,"changed_met.h5")
        cp(met,wrong_met)
        h5open(wrong_met,"r+") do h
            attributes(h)["revision"]="changed atmosphere input"
        end
        # A product without a checkpoint, and one whose checkpoint names other software.
        function product_with(path,attributes)
            schema = RetrievalIO.ProductSchema("sounding",RetrievalIO.Dimension[],[RetrievalIO.Variable("x",Float64)];attributes)
            RetrievalIO.finalize!(RetrievalIO.create(RetrievalIO.CDF5(),path,schema,1))
            return path
        end
        legacy = product_with(joinpath(dir,"legacy.nc"),Dict{String,Any}("title"=>"a product of a run without walking states"))
        for (attempt,message) in (
            (job("overlap",[1,2],[1];prior=first_part),"must start after processed frame"),
            (job("fire_changed",[2],[1];prior=first_part,fires=[ids[1,1]]),"changes the fire flag"),
            (job("precision_changed",[2],[1];prior=first_part,precision="Float64"),"differs in precision"),
            (job("grid_changed",[2],[1];prior=first_part,step=0.001),"differs in oco_settings"),
            (job("l1_changed",[2],[1];prior=first_part,l1b=wrong_l1),"differs in l1b_sha256"),
            (job("met_changed",[2],[1];prior=first_part,metfile=wrong_met),"differs in met_sha256"),
            (job("legacy_replay",[2],[1];prior=legacy),"no native sequence checkpoint"),
        )
            @test_throws message run_retrieval(attempt)
            @test !ispath(attempt.output)
        end

        old_recipe = read(file,String)
        write(file,replace(old_recipe,"process_sigma = 0.25"=>"process_sigma = 0.4"))
        changed = job("recipe_changed",[2],[1];prior=first_part)
        @test_throws "differs in recipe_sha256" run_retrieval(changed)
        @test !ispath(changed.output)
        write(file,old_recipe)

        saved = TOML.parse(attributes_of(first_part)["sequence_checkpoint_toml"])
        saved["bindings"]["optimal_estimation_source_sha256"] = repeat("0",64)
        payload = sprint(io -> TOML.print(io,saved;sorted=true))
        changed_software = product_with(joinpath(dir,"different_software.nc"),
            Dict{String,Any}("sequence_checkpoint_toml"=>payload,"sequence_checkpoint_sha256"=>bytes2hex(I.sha256(payload))))
        changed = job("software_changed",[2],[1];prior=changed_software)
        @test_throws "differs in optimal_estimation_source_sha256" run_retrieval(changed)
        @test !ispath(changed.output)

        interrupted = job("interrupted",[2,3],[1];prior=first_part)
        processed = Ref(0)
        function fail_during_write(f,stage)
            if stage == :write_sounding
                processed[] += 1
                processed[] == 2 && error("injected write failure")
            end
            return f()
        end
        @test_throws "injected write failure" run_retrieval(interrupted;measure=fail_during_write)
        @test !ispath(interrupted.output)
        @test isfile(first_part)
    end
end
