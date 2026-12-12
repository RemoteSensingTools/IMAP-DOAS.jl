using Test, IMAPDOAS

@testset "Software source fingerprints" begin
    fingerprint = IMAPDOAS.software_source_sha256
    mktempdir() do root
        first_tree, second_tree = joinpath.(root, ("first", "second"))
        sources = [
            "Project.toml" => "version = \"0.3.0\"\n",
            joinpath("src", "Package.jl") => "x = 1\n",
            joinpath("ext", "nested", "Extension.jl") => "y = 2\n",
        ]
        for (tree, files) in ((first_tree, sources), (second_tree, reverse(sources)))
            for (relative, contents) in files
                path = joinpath(tree, relative)
                mkpath(dirname(path))
                write(path, contents)
            end
        end
        original = fingerprint(first_tree)
        @test occursin(r"^[0-9a-f]{64}$", original)
        @test original == fingerprint(second_tree)

        write(joinpath(second_tree, "README.md"), "A documentation edit")
        write(joinpath(second_tree, "Manifest.toml"), "A different environment")
        @test original == fingerprint(second_tree)

        source = joinpath(second_tree, "src", "Package.jl")
        write(source, "x = 2\n")
        @test original != fingerprint(second_tree)
        write(source, "x = 1\n")
        @test original == fingerprint(second_tree)

        extension = joinpath(second_tree, "ext", "nested", "Extension.jl")
        renamed = joinpath(dirname(extension), "Renamed.jl")
        mv(extension, renamed)
        @test original != fingerprint(second_tree)
        mv(renamed, extension)
        write(renamed, "z = 3\n")
        @test original != fingerprint(second_tree)
        rm(renamed)
        @test original == fingerprint(second_tree)

        write(joinpath(second_tree, "Project.toml"), "version = \"0.4.0\"\n")
        @test original != fingerprint(second_tree)
    end
end
