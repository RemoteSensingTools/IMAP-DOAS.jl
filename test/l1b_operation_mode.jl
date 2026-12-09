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
        @test IMAPDOAS.read_oco_l1b(path).operation_mode == ["ND" "ND" "ND"; "TG" "ND" "ND"]
        h5open(path,"r+") do file
            delete_object(file,dataset)
            file[dataset] = modes
        end
        @test IMAPDOAS.read_oco_l1b(path).operation_mode == modes
    end
end
