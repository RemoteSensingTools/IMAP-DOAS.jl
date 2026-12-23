using Test
using HDF5: h5open, create_group
using Printf: @sprintf
using SHA: sha256
using LinearAlgebra: Diagonal
import AtmosphericAbsorption as AA
import IMAPDOAS
using IMAPDOAS: SpectralScene, prepare, read_recipe, read_run, run_retrieval, simulate
import IMAPDOAS.RetrievalIO as RIO

product_attributes(path) = RIO.read_attributes(RIO.CDF5(), path)

"""A scene file of the observations `data` of window `red`."""
function write_scene(path, data)
    h5open(path, "w") do file
        group = create_group(file, "windows/red")
        for (name, value) in data
            group[name] = value
        end
    end
    return path
end
"""The first observation of `data`: a product holds one spectrum per scene."""
first_observation(data) = merge(data, Dict(k => data[k][:, 1:1] for k in ("radiance", "noise_sigma")),
                                Dict(k => data[k][1:1] for k in ("telluric_doppler_factor", "solar_doppler_factor")))

@testset "TOON solar source from a recipe" begin
    mktempdir() do directory
        line_path = joinpath(directory, "solar.out")
        line = @sprintf("%3d%13.6f%9.5f%9.5f%9.5f%9.5f%9.5f%9.5f",
                        56, 12950.0, 0.7, 0.6, 0.08, 0.09, 0.14, 0.13)
        write(line_path, line * "\n")
        recipe_path = joinpath(directory, "recipe.toml")
        config = """
        recipe_version = 1
        [solar]
        source = "toon"
        file = "solar.out"
        disk_fraction = 0.35
        line_margin_cm1 = 90.0
        [states.shift]
        kind = "shift"
        mean = 0.0
        sigma = 20.0
        lower = -24.0
        upper = 24.0
        [windows.red]
        range_nm = [771.90, 772.50]
        states = ["shift"]
        """
        write(recipe_path, config)
        recipe = read_recipe(recipe_path)
        @test recipe.solar.path == line_path
        @test recipe.solar.disk_fraction == 0.35

        fine = collect(range(771.90, 772.50; length=3001))
        indices = 11:20:2991
        response = zeros(length(indices), length(fine))
        for (channel, index) in enumerate(indices)
            response[channel, index .+ (-1:1)] .= (0.2, 0.6, 0.2)
        end
        telluric_factor = [0.9999, 1.0001]
        solar_factor = [0.99997, 1.00003]
        doppler = telluric_factor .* solar_factor
        data = Dict(
            "wavelength_nm" => fine, "detector_nm" => fine[indices],
            "response" => response, "radiance" => ones(length(indices), 2),
            "noise_sigma" => fill(0.01, length(indices), 2),
            "telluric_doppler_factor" => telluric_factor, "solar_doppler_factor" => solar_factor,
            "prior_upper/shift" => 30.0,
        )
        scene = prepare(recipe, Dict("red" => data))
        prepared = only(only(scene.groups))
        rest_grid = prepared.solar_wavelength_nm .+ prepared.center_nm
        # The support is padded by the reach of the interpolation stencil; the
        # last node lies less than one node spacing beyond the padded support.
        spacing = minimum(diff(fine)) / maximum(doppler)
        padding = IMAPDOAS.solar_padding_nodes(recipe.spectral_interpolant) * spacing
        @test first(rest_grid) ≈ (first(fine) - 0.024) / maximum(doppler) - padding
        @test 0 <= last(rest_grid) - ((last(fine) + 0.030) / minimum(doppler) + padding) < spacing

        lines = AA.ToonLineList(line_path)
        modeled = map(1:2, (30.0, -24.0)) do sounding, shift_pm
            shifted = (fine .+ 0.001 * shift_pm) ./ doppler[sounding]
            ν = reverse(1e7 ./ shifted)
            expected = 0.8 .* (response * reverse(AA.solar_transmittance(lines, ν; disk_fraction=0.35)))
            @test maximum(expected) - minimum(expected) > 0.05
            y = simulate(scene, [0.8], [shift_pm]; sounding)
            # Adding the telluric and solar velocities instead of multiplying their factors changes it by 6e-5.
            @test maximum(abs, y - expected) < 5e-6
            return y
        end

        scene_path = joinpath(directory, "scene.h5")
        data["radiance"] = hcat(modeled...)
        from_file = only(prepare(recipe, write_scene(scene_path, data)))
        @test simulate(from_file, [0.8], [-24.0]; sounding=2) == modeled[2]
        write_scene(scene_path, first_observation(data))
        run_path = joinpath(directory, "run.toml")
        write(run_path, """
        run_version = 1
        recipe = "recipe.toml"
        scene = "scene.h5"
        output = "result.nc"
        """)
        attrs = product_attributes(run_retrieval(read_run(run_path)))
        @test attrs["solar_source"] == "toon"
        @test attrs["solar_disk_fraction"] == 0.35
        @test attrs["solar_line_margin_cm1"] == 90.0
        @test length(attrs["solar_file_sha256"]) == 64

        # Reopen published spline nodes without invoking line synthesis during the fit.
        atlas = AA.generate_solar_transmission("fixture", 771.5, 772.9, 0.35;
                    linelist=line_path, spacing=0.0001, line_margin=90)
        blue = AA.generate_solar_transmission("fixture", 4800.033, 4801.033, 0.35;
                    linelist=line_path, coordinate=:wavenumber_cm1, spacing=0.01, line_margin=90)
        red_file = AA.save_solar_transmission(joinpath(directory,"red.tsv"),atlas)
        blue_file = AA.save_solar_transmission(joinpath(directory,"blue.tsv"),blue)
        spline_config = replace(config, r"(?s)source = \"toon\".*?90.0" =>
                                "source = \"solar_spline\"\nfiles = [\"red.tsv\", \"blue.tsv\"]")
        write(recipe_path,spline_config)
        write(run_path,replace(read(run_path,String),"result.nc"=>"spline-result.nc"))
        spline_run = read_run(run_path)
        bands = spline_run.recipe.solar
        @test [b.path for b in bands.bands] == [red_file, blue_file]
        @test IMAPDOAS.solar_samples(bands, [1e7/4800.4], Float32) ≈ [blue(4800.4)]
        endpoints_nm = reverse(1e7 ./ [first(blue.grid),last(blue.grid)])
        @test IMAPDOAS.solar_samples(bands,endpoints_nm,Float64) == reverse(blue.transmission[[1,end]])
        @test_throws "complete buffered interval" IMAPDOAS.solar_samples(bands,[710.,772.],Float64)
        @test_throws "disjoint" IMAPDOAS.SolarSplineBands([red_file,red_file])
        write(blue_file,replace(read(blue_file,String),"disk_fraction = 0.35"=>"disk_fraction = 0.25"))
        @test_throws "share source provenance" read_recipe(recipe_path)
        spline_scene = prepare(spline_run.recipe,Dict("red"=>data))
        for (i,shift) in enumerate((30.0,-24.0))
            @test maximum(abs, simulate(spline_scene,[0.8],[shift];sounding=i) - modeled[i]) < 1e-6     # the spline between its nodes
        end
        attrs = product_attributes(run_retrieval(spline_run))
        @test attrs["solar_source"] == "solar_spline"
        @test attrs["solar_disk_fraction"] == 0.35
        @test attrs["solar_linelist_sha256"] == bytes2hex(open(sha256,line_path))
        @test IMAPDOAS.text_list(attrs["solar_band_sha256"]) == [b.sha256 for b in bands.bands]
        write(recipe_path, config)

        data["solar_wavelength_nm"] = fine
        @test_throws "solar_wavelength_nm must cover" prepare(recipe, Dict("red" => data))
        data["solar_wavelength_nm"] = collect(range(first(rest_grid) - 0.005,
                                                    last(rest_grid) + 0.005; length=3501))
        @test prepare(recipe, Dict("red" => data)) isa SpectralScene
        write(recipe_path, replace(config, "disk_fraction = 0.35" => ""))
        @test read_recipe(recipe_path).solar.disk_fraction == 1.0
        write(recipe_path, replace(config, "disk_fraction = 0.35" => "disk_fraction = 1.01"))
        @test_throws "solar.disk_fraction must be in [0, 1]" read_recipe(recipe_path)
    end
end

@testset "Fixed solar spectrum from a recipe" begin
    mktempdir() do directory
        recipe_path = joinpath(directory, "recipe.toml")
        table_path = joinpath(directory, "solar.dat")
        config = """
        recipe_version = 1
        [solar]
        source = "tabulated"
        file = "solar.dat"
        [states.shift]
        kind = "shift"
        mean = 0.0
        sigma = 10.0
        lower = -100.0
        upper = 100.0
        [windows.red]
        range_nm = [756.0, 758.0]
        states = ["shift"]
        """
        write(recipe_path, config)
        λ = collect(756.0:0.5:758.0)
        telluric, solar = [0.9999, 1.0001], [0.99998, 1.00002]
        doppler = telluric .* solar
        lo = (first(λ) - 0.100) / maximum(doppler)
        hi = (last(λ) + 0.150) / minimum(doppler)
        grid = [lo-0.2, lo-0.1, lo-0.01, lo, 756.6, 757.3, hi, hi+0.01, hi+0.1, hi+0.2]
        transmission = [0.97, 0.9, 0.95, 0.8, 0.0, 0.65, 1.0, 0.99, 0.98, 0.96]
        function write_table(wavelengths, samples)
            lines = join(("$x\t$y" for (x,y) in zip(wavelengths,samples)), '\n')
            write(table_path, "# Vacuum wavelength and transmission\n\n$lines # end\n")
        end
        write_table(grid, transmission)
        recipe = read_recipe(recipe_path)
        data = Dict{String,Any}(
            "wavelength_nm" => λ, "detector_nm" => λ,
            "response" => Matrix(Diagonal(ones(length(λ)))), "radiance" => ones(length(λ), 2),
            "noise_sigma" => fill(0.01, length(λ), 2), "telluric_doppler_factor" => telluric,
            "solar_doppler_factor" => solar, "prior_upper/shift" => 150.0,
        )
        scene = prepare(recipe, Dict("red" => data))
        window = only(only(scene.groups))
        # Nodes `lo` to `hi` and the reach of the interpolation stencil beyond them.
        padding = IMAPDOAS.solar_padding_nodes(recipe.spectral_interpolant)
        kept = (findfirst(==(lo),grid)-padding):(findfirst(==(hi),grid)+padding)
        @test 1 < first(kept) && last(kept) < length(grid)
        @test window.solar_wavelength_nm .+ window.center_nm ≈ grid[kept]
        @test window.solar == transmission[kept]
        # A table that covers the interval but not the stencil reach beyond it is rejected.
        @test IMAPDOAS.read_solar_band(recipe.solar,grid[1+padding],grid[end-padding],Float64;padding) == (grid,transmission)
        @test_throws "samples beyond the buffered interval" IMAPDOAS.read_solar_band(recipe.solar,grid[padding],grid[end-padding],Float64;padding)
        @test_throws "samples beyond the buffered interval" IMAPDOAS.read_solar_band(recipe.solar,grid[1+padding],grid[end-padding+1],Float64;padding)
        blue = joinpath(directory,"blue.dat")
        write(blue,"500 0.98\n510 1.0\n")
        multi = replace(config, "file = \"solar.dat\"" => "files = [\"solar.dat\", \"blue.dat\"]")
        band_path = joinpath(directory,"bands.toml")
        write(band_path,multi)
        bands = read_recipe(band_path)
        @test [s.path for s in bands.solar.tables] == [blue,table_path]
        spectrum = only(only(prepare(bands, Dict("red"=>data)).groups))
        @test spectrum.solar == window.solar
        @test_throws "complete buffered interval" IMAPDOAS.read_solar_band(bands.solar,505.,757.,Float64)
        @test_throws "disjoint" IMAPDOAS.SolarBands([recipe.solar,recipe.solar])

        prepared_path = joinpath(directory, "prepared.toml")
        write(prepared_path, replace(config, "source = \"tabulated\"\nfile = \"solar.dat\"" => "source = \"prepared\""))
        prepared_data = merge(data, Dict("solar_wavelength_nm"=>grid, "solar"=>transmission))
        prepared_scene = prepare(read_recipe(prepared_path), Dict("red" => prepared_data))
        for (i,shift) in ((1,150.0), (2,-100.0))
            @test simulate(scene, [2.0], [shift]; sounding=i) ≈ simulate(prepared_scene, [2.0], [shift]; sounding=i)
        end

        write_scene(joinpath(directory, "scene.h5"), first_observation(data))
        run_path = joinpath(directory, "run.toml")
        write(run_path, """
        run_version = 1
        recipe = "recipe.toml"
        scene = "scene.h5"
        output = "result.nc"
        """)
        run = read_run(run_path)
        digest = bytes2hex(open(sha256, table_path))
        # The source and its provenance refer to the same loaded bytes.
        write(table_path, "changed after reading the run")
        attrs = product_attributes(run_retrieval(run))
        @test attrs["solar_source"] == "tabulated"
        @test attrs["solar_file_sha256"] == digest
        @test !haskey(attrs, "solar_disk_fraction")

        # The shortest accepted table: `lo` to `hi` and the stencil reach beyond them.
        write_table(grid[kept], transmission[kept])
        @test prepare(read_recipe(recipe_path), Dict("red" => data)) isa SpectralScene
        write_table(grid[4:end-3], transmission[4:end-3])
        @test_throws "samples beyond the buffered interval" prepare(read_recipe(recipe_path), Dict("red" => data))
        for shortened in ([nextfloat(lo), 756.6, 757.3, hi],
                          [lo, 756.6, 757.3, prevfloat(hi)])
            write_table(shortened, transmission[4:end-3])
            @test_throws "must cover the ILS grid" prepare(read_recipe(recipe_path), Dict("red" => data))
        end
        below, above = grid[first(kept):3], grid[8:last(kept)]
        write_table([below; lo; nextfloat(lo); 756.6; 757.3; hi; above],
                    [transmission[first(kept):3]; 0.8; 0.8; 0.0; 0.65; 1.0; transmission[8:last(kept)]])
        @test_throws "strictly increasing in Float32 precision" prepare(read_recipe(recipe_path), Dict("red" => data); precision=Float32)
        write_table(grid, fill(floatmax(Float64),length(grid)))
        @test_throws "finite in Float32 precision" prepare(read_recipe(recipe_path), Dict("red" => data); precision=Float32)
        for (contents,message) in (
            ("756 0.2\n756 0.1", "strictly increasing wavelengths"),
            ("Inf 0.2\n757 0.1", "positive, strictly increasing wavelengths"),
            ("756 NaN\n757 0.1", "finite, nonnegative solar transmission"),
            ("756 0.2\n757 -0.1", "finite, nonnegative solar transmission"),
            ("756 0.2 0\n757 0.1", "requires wavelength_nm and transmission"),
            ("756 0.2\n", "requires at least two solar samples"),
        )
            write(table_path, contents)
            @test_throws message read_recipe(recipe_path)
        end
        write(recipe_path, replace(config, "file = \"solar.dat\"" => "file = \"solar.dat\"\ndisk_fraction = 0.8"))
        @test_throws "unknown field solar.disk_fraction" read_recipe(recipe_path)
    end
end
