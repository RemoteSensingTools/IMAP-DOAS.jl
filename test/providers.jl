# Run with AtmosphericAbsorption.jl and InstrumentOperator.jl on LOAD_PATH.
using Test
using Printf: @sprintf
using HDF5: h5open
using SparseArrays: issparse
import AtmosphericAbsorption as AA
import InstrumentOperator as Instruments
import IMAPDOAS as I

# Two synthetic fixed-width HITRAN records with deliberately distinct line centers.
hitran_line(molecule, ν) = rpad(@sprintf("%2d1%12.6f%10.3e%10.3e%5.3f%5.3f%10.3f%4.2f%8.5f",
    molecule,ν,2e-21,1.0,0.07,0.12,100.0,0.7,0.0),160)

struct CountedSource{M}
    model::M
    loads::Base.RefValue{Int}
end
function I.load_spectroscopy(source::CountedSource, species, architecture)
    source.loads[] += 1
    source.model
end

@testset "Spectroscopy and measured instrument providers" begin
    mktempdir() do tmp
        ν = collect(6198.0:0.025:6202.0)
        λ = reverse(1e7 ./ ν)
        d = λ[21:10:end-20]
        p, t, dry, vmr = [300.,800.], [230.,280.], [3e24,6e24], [410e-6,432e-6]
        column = dry .* vmr
        deltas = repeat(collect(-0.09:0.03:0.09), 1, length(d))
        shape = exp.(-0.5 .* (deltas ./ 0.025).^2)
        data = Dict{String,Any}("wavelength_nm"=>λ, "detector_nm"=>d, "solar"=>ones(length(λ)),
            "pressure_hpa"=>p, "temperature_k"=>t, "dry_air_column"=>dry, "prior_vmr/CO2"=>vmr,
            "ils_delta_nm"=>deltas, "ils_response"=>shape, "radiance"=>ones(length(d)),
            "noise_sigma"=>fill(0.001,length(d)), "incident_airmass"=>1.0, "viewing_airmass"=>1.0)
        op = Instruments.prepare_compact_ils(λ,d,shape,deltas)
        mixed = joinpath(tmp,"mixed.par")
        write(mixed,hitran_line(2,6199.5)*"\n"*hitran_line(1,6200.5)*"\n")
        co2_port = AA.HitranPort(mixed; edition="HITRAN2024")
        co2 = AA.LineByLineModel(AA.load_lines(co2_port; mol=:CO2))
        species = I.HitranLines(mixed,"HITRAN2024")
        @test I.load_spectroscopy(species,"CO2",AA.CPU()).lines.mol == [2]
        @test I.load_spectroscopy(species,"H2O",AA.CPU()).lines.mol == [1]
        @test_throws "no HITRAN lines" I.load_spectroscopy(species,"CH4",AA.CPU())
        # Lines of the right gas far from the window would give zero absorption without a word.
        far = I.RetrievalModel((I.Window(:oxygen_band;range_nm=(758,759),fixed_gases=(:CO2,)),);spectroscopy=(CO2=species,))
        @test_throws "has no CO2 line that absorbs in window oxygen_band" I.prepare_sources(far,far.spectroscopy,I.CPU())
        # For the scalar reference, query the ascending wavenumber grid, then reverse to nm.
        νq = reverse(1e7 ./ λ)
        reference_depth = hcat([reverse(AA.compute_cross_section(co2,νq,p[j],t[j])) .* column[j]
                                for j in eachindex(p)]...)
        # Line-by-line models take no ABSCO scheme (`nothing`); interpolation tables
        # are linear in ν whatever the scheme; the ABSCO references below use
        # AtmosphericAbsorption's linear lookup.
        linear = AA.LinearSpectralInterpolation()
        layer_depth = I.depth_from(I.load_spectroscopy(species,"CO2",AA.CPU()),data,"CO2",λ,p;absco_interpolation=nothing)
        @test layer_depth ≈ reference_depth
        @test I.depth_matrix(Float64,co2,layer_depth) === layer_depth
        @test I.depth_matrix(Float32,co2,layer_depth) == Float32.(layer_depth)
        # A custom transport may modify its private copy of an input depth matrix.
        owned_copy = I.depth_matrix(Float64,I.PreparedDepth(),layer_depth)
        @test owned_copy == layer_depth && !Base.mightalias(owned_copy,layer_depth)
        single = I.optical_depth(co2,λ,p[1:1],t[1:1],column[1:1];absco_interpolation=nothing)
        @test size(single) == (length(λ),1)
        @test single[:,1] ≈ reference_depth[:,1]
        @test I.optical_depth(co2,λ,p,t,column; broadener_vmr=[0.01,0.02],absco_interpolation=nothing)[:,2] ≈
              reverse(AA.compute_cross_section(co2,νq,p[2],t[2]; vmr=0.02)) .* column[2]

        interpolation = AA.build_interpolation_model(co2,collect(6197.5:0.025:6202.5),p,t)
        AA.save_interpolation_model(joinpath(tmp,"co2.interp"),interpolation)
        @test I.depth_from(I.load_spectroscopy(I.InterpolatedTable(joinpath(tmp,"co2.interp")),"CO2",AA.CPU()),data,"CO2",λ,p;
                           absco_interpolation=linear) ≈ reference_depth

        νabs = collect(6197.0:1.0:6203.0)
        temperatures = [220.0 240.0; 260.0 290.0]
        broad = [0.,0.04]
        cube = [1e-23 * (1 + (n-6197)/6 + b*10 + (temperatures[it,ip]-200)/200 + ip)
                for n in νabs,b in broad,it in 1:2,ip in 1:2]
        lut = AA.AbscoLUT(2,-1,νabs,p,temperatures,broad,cube)
        absco = I.AbscoTable(joinpath(tmp,"co2.absco"))
        AA.save_absco_lut(absco.path,lut)
        sliced = I.spectroscopy_config(Dict("CO2"=>Dict("source"=>"absco","file"=>"co2.absco",
            "wavenumber_ranges_cm1"=>[[6197.,6199.],[6201.,6203.]])),tmp)["CO2"]
        loaded = I.load_spectroscopy(sliced,"CO2",AA.CPU())
        wl(low,high) = [1e7/high,1e7/low]
        cr = AA.CatmullRomSpectralInterpolation()
        @test I.spectroscopy_for_window(loaded,wl(6197.3,6198.5),"CO2",linear,"co2") === loaded.lut
        @test_throws "saved ABSCO slice" I.spectroscopy_for_window(loaded,wl(6199.4,6200.8),"CO2",linear,"co2")
        @test_throws "saved ABSCO slice" I.spectroscopy_for_window(loaded,wl(6198.0,6202.0),"CO2",linear,"co2")
        # Catmull–Rom reads one node beyond each bracket: each slice shrinks by
        # one node at each end, which leaves these three-node slices no interval.
        @test_throws "window co2" I.spectroscopy_for_window(loaded,wl(6197.3,6198.5),"CO2",cr,"co2")
        # A plain table must hold the grid and the stencil's extra nodes.
        nodes = AA.SpectralNodes(lut)
        @test isnothing(I.check_table_coverage(lut,nodes,wl(6197.3,6202.5),"CO2",linear,"co2"))
        @test_throws "does not cover window co2" I.check_table_coverage(lut,nodes,wl(6197.3,6202.5),"CO2",cr,"co2")
        @test isnothing(I.check_table_coverage(lut,nodes,wl(6198.0,6202.0),"CO2",cr,"co2"))
        # Concatenated segments: a window across their gap is rejected for
        # every lookup, a window inside one segment passes.
        segmented = AA.AbscoLUT(2,-1,[νabs[1:3];νabs[4:end] .+ 11],p,temperatures,broad,cube)
        segments = AA.SpectralNodes(segmented)
        @test findall(segments.gap) == [3]
        for scheme in (linear,cr)
            @test_throws "gap between table segments inside window co2" I.check_table_coverage(segmented,segments,wl(6198.5,6211.5),"CO2",scheme,"co2")
        end
        @test isnothing(I.check_table_coverage(segmented,segments,wl(6212.2,6212.8),"CO2",cr,"co2"))
        @test isnothing(I.check_table_coverage(segmented,segments,wl(6197.2,6198.8),"CO2",linear,"co2"))
        @test_throws ArgumentError I.AbscoTable(absco.path;wavenumber_ranges_cm1=[(1,3),(2,4)])
        @test_throws "does not match" I.load_spectroscopy(absco,"H2O",AA.CPU())
        @test_throws "broadener_vmr" I.depth_from(I.load_spectroscopy(absco,"CO2",AA.CPU()),data,"CO2",λ,p;absco_interpolation=linear)
        humid = merge(data,Dict("broadener_vmr/CO2"=>[0.01,0.03]))
        for j in eachindex(p)
            reference = reverse(AA.compute_cross_section(lut,νq,p[j],t[j]; vmr=humid["broadener_vmr/CO2"][j]))
            @test I.depth_from(I.load_spectroscopy(absco,"CO2",AA.CPU()),humid,"CO2",λ,p;absco_interpolation=linear)[:,j] ≈ reference .* column[j]
        end

        spectrum = vec(exp.(-2 .* sum(reference_depth; dims=2)))
        detector_reference = Instruments.conv_spectra(op,λ,spectrum)
        @test issparse(I.response_matrix(op))
        @test I.response_matrix(op) * spectrum ≈ detector_reference
        recipe_path = joinpath(tmp,"recipe.toml")
        write(recipe_path,"""
        recipe_version=1
        [windows.band]
        range_nm=[$(first(d)), $(last(d))]
        instrument="measured"
        continuum_degree=0
        emission="none"
        fixed_gases=["CO2"]
        [spectroscopy.CO2]
        source="hitran"
        file="mixed.par"
        edition="HITRAN2024"
        """)
        recipe = I.read_recipe(recipe_path)
        scene = I.prepare(recipe,Dict("band"=>data))
        @test I.simulate(scene,[1.0],Float64[]) ≈ detector_reference
        # Reuse an existing AA model and its selected architecture through the public API.
        supplied = Dict("CO2"=>co2)
        @test I.prepare_spectroscopy(supplied,I.CPU())["CO2"] === co2
        @test I.simulate(I.prepare(recipe,Dict("band"=>data); spectroscopy=supplied),[1.0],Float64[]) ≈ detector_reference
        # The same end-to-end recipe can select a persisted p/T LUT.
        lut_recipe_path = joinpath(tmp,"lut.toml")
        write(lut_recipe_path,replace(read(recipe_path,String),"source=\"hitran\""=>"source=\"interpolation_lut\"",
                                      "mixed.par"=>"co2.interp","edition=\"HITRAN2024\""=>""))
        lut_scene = I.prepare(I.read_recipe(lut_recipe_path),Dict("band"=>data))
        @test I.simulate(lut_scene,[1.0],Float64[]) ≈ detector_reference
        scene_file = joinpath(tmp,"scene.h5")
        h5open(scene_file,"w") do file
            for (name,value) in data
                file["windows/band/$name"] = value
            end
        end
        scene = only(I.prepare(recipe,scene_file))
        @test I.simulate(scene,[1.0],Float64[]) ≈ detector_reference
        orbit_file = joinpath(tmp,"orbit.h5")
        h5open(orbit_file,"w") do file
            for sounding in 1:2, (name,value) in data
                file["soundings/$sounding/windows/band/$name"] = value
            end
        end
        counted = CountedSource(co2,Ref(0))
        orbit = I.prepare(recipe,orbit_file; spectroscopy=Dict("CO2"=>counted))
        @test length(orbit) == 2
        @test counted.loads[] == 1
        @test all(s -> I.simulate(s,[1.0],Float64[]) ≈ detector_reference, orbit)
    end
end

if haskey(ENV,"IMAPDOAS_O2_ABSCO")
    @testset "Native O₂ ABSCO on an A-band interval" begin
        # InstrumentOperator loads NCDatasets, which enables AA's original AER file reader.
        model = AA.read_absco(ENV["IMAPDOAS_O2_ABSCO"]; architecture=AA.CPU(),
                              wavenumber_range=(12979.5,12980.5), FT=Float64)
        λ = reverse(1e7 ./ model.ν[2:end-1])
        p, t, column = [510.0,910.0], [255.0,285.0], [2e24,3e24]
        q = [0.007,0.016]
        τ = I.optical_depth(model,λ,p,t,column; broadener_vmr=q,absco_interpolation=AA.LinearSpectralInterpolation())
        @test all(isfinite,τ) && maximum(τ)>0
        for j in eachindex(p)
            σ = AA.compute_cross_section(model,reverse(1e7 ./ λ),p[j],t[j]; vmr=q[j])
            @test τ[:,j] ≈ reverse(σ) .* column[j]
        end
    end
else
    # The ABSCO table is not distributed: the check is reported as skipped, not silently left out.
    @testset "Native O₂ ABSCO on an A-band interval" begin
        @test_skip haskey(ENV,"IMAPDOAS_O2_ABSCO")
    end
end
