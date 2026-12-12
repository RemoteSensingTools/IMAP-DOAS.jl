using Test, IMAPDOAS

@testset "Archived ABSCO subcolumn optics selection" begin
    job = read_run(joinpath(pkgdir(IMAPDOAS),"examples","spectroscopy","run.toml"))
    @test job.layer_optics isa FullLayerOptics
    @test Run(job.recipe,job.recipe_path,job.scene,job.output,job.backend,job.precision).layer_optics isa FullLayerOptics
    @test Run(job.recipe,job.recipe_path,job.scene,job.output,job.backend,job.precision,Set{Int64}()).layer_optics isa FullLayerOptics
    @test IMAPDOAS.native_layer_optics((;recipe=job.recipe)) isa FullLayerOptics
    requested = ArchivedAbscoSubcolumnOptics()
    composed = Run(job.recipe;scene=job.scene,output=job.output,layer_optics=requested)
    @test composed.layer_optics === requested
    @test IMAPDOAS.native_layer_optics(composed) === requested
    walking = (;states=( (;sequence=PreviousAccepted(0.2)), ))
    @test IMAPDOAS.native_layer_optics(requested,walking) isa FullLayerOptics

    mktempdir() do dir
        path = joinpath(dir,"run.toml")
        header = """
        run_version = 1
        recipe = "$(job.recipe_path)"
        scene = "$(job.scene)"
        output = "test.h5"
        """
        write(path,header * "layer_optics = \"archived_absco_subcolumns\"\n")
        @test read_run(path).layer_optics isa ArchivedAbscoSubcolumnOptics
        write(path,header * "layer_optics = \"unknown\"\n")
        @test_throws ArgumentError read_run(path)
    end

    window = (;fixed_gases=String[])
    native = Dict("native_band"=>2,"oco_atmosphere"=>"oco_v42_4")
    shift = (;kind=Shift(),species="")
    @test IMAPDOAS.supports_absco_subcolumns(requested,NVIDIA(),Float32,NonScattering(),window,native,(shift,))
    @test !IMAPDOAS.supports_absco_subcolumns(requested,CPU(),Float32,NonScattering(),window,native,(shift,))
    @test !IMAPDOAS.supports_absco_subcolumns(requested,NVIDIA(),Float64,NonScattering(),window,native,(shift,))
    @test !IMAPDOAS.supports_absco_subcolumns(requested,NVIDIA(),Float32,NonScattering(),window,Dict(),(shift,))
    @test !IMAPDOAS.supports_absco_subcolumns(requested,NVIDIA(),Float32,NonScattering(),window,native,job.recipe.states)
    @test !IMAPDOAS.supports_absco_subcolumns(requested,NVIDIA(),Float32,NonScattering(),
        (;fixed_gases=["CO2"]),native,(shift,))
end
