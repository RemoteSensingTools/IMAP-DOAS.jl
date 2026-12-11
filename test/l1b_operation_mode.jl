using HDF5, IMAPDOAS, Test

@testset "Native columnar operation modes on a character axis" begin
    mktempdir() do dir
        path = joinpath(dir,"l1b.h5")
        dataset = "SoundingGeometry/sounding_operation_mode"
        modes = ["ND" "ND" "NNN"; "TG" "DDD" ""]
        characters = [k <= length(mode) ? string(mode[k]) : ""
                      for k in 1:4, mode in modes]
        characters[3:4,2,1] .= " " # space-padded target within a nadir granule
        h5open(path,"w") do file
            file["SoundingGeometry/sounding_id"] = fill(Int64(1),size(modes))
            file[dataset] = characters
        end
        @test_throws "undecodable" IMAPDOAS.read_oco_l1b(path)
        h5open(path,"r+") do file
            file["Metadata/OperationMode"] = reshape(["N","D"," "],3,1)
        end
        substituted = IMAPDOAS.read_oco_l1b(path)
        @test substituted.operation_mode == ["ND" "ND" "ND"; "TG" "ND" "ND"]
        # Three entries ("NNN", "DDD", "") took the granule mode, and the product says so.
        @test substituted.operation_mode_substitutions == 3
        @test IMAPDOAS.l1b_attributes(substituted)["l1b_operation_mode_substituted_soundings"] == 3
        h5open(path,"r+") do file
            delete_object(file,dataset)
            file[dataset] = modes
        end
        direct = IMAPDOAS.read_oco_l1b(path)
        @test direct.operation_mode == modes
        @test IMAPDOAS.l1b_attributes(direct)["l1b_operation_mode_substituted_soundings"] == 0
        # Without the dataset there are no modes and nothing to count.
        h5open(file -> delete_object(file,dataset),path,"r+")
        missing_modes = IMAPDOAS.read_oco_l1b(path)
        @test isnothing(missing_modes.operation_mode) && dataset in missing_modes.absent
        @test !haskey(IMAPDOAS.l1b_attributes(missing_modes),"l1b_operation_mode_substituted_soundings")
    end
end
