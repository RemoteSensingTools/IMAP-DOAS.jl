using HDF5, Test

include(joinpath(@__DIR__, "..", "examples", "oco2", "match_fire_footprints.jl"))

@testset "Hotspot centers across midnight and the date line" begin
    mktempdir() do dir
        l1b, csv = joinpath(dir, "l1b.h5"), joinpath(dir, "firms.csv")
        h5open(l1b, "w") do f
            sounding = create_group(f, "SoundingGeometry")
            footprint = create_group(f, "FootprintGeometry")
            sounding["sounding_id"] = reshape([2020090723595991, 2020090800000031, 2020090800000061], 1, 3)
            lons = Float32[179.8, -179.8, -179.8, 179.8]
            lats = Float32[-2, -2, -1, -1]
            footprint["footprint_vertex_longitude"] = repeat(reshape(lons, 4,1,1,1), 1,1,1,3)
            footprint["footprint_vertex_latitude"] = repeat(reshape(lats, 4,1,1,1), 1,1,1,3)
            footprint["footprint_o2_qual_flag"] = reshape(UInt16[0, 0x100, 1], 1, 3)
        end
        write(csv, """acq_date,acq_time,latitude,longitude,confidence,type
        2020-09-08,0000,-1.5,-179.9,h,0
        2020-09-08,0000,-1.5,0,h,0
        2020-09-08,0000,-1.5,179.9,l,0
        2020-09-08,0000,-1.5,179.9,h,2
        2020-09-07,0000,-1.5,179.9,h,0
        """)
        rows = OCOFireFootprints.match_fire(l1b, csv; minutes=1, confidence="n")
        @test [r.frame for r in rows] == [1, 3]
        @test all(r -> r.count == 1, rows)
        clean = OCOFireFootprints.match_fire(l1b, csv; confidence="h", clean_o2=true)
        @test only(clean).sounding_id == 2020090723595991
        @test isempty(OCOFireFootprints.match_fire(l1b, csv; minutes=0, confidence="h"))
    end
end
