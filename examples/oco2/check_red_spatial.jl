using DelimitedFiles: readdlm
using HDF5: h5open
using Printf: @printf
using Statistics: median, quantile

"""
    slice_contrasts(l1b; fpa_color=920)

Measure across-footprint brightness contrast using unsummed A-band color-slice rows.
On orbit 58704a FPA color 920 lies in the continuum near 759.37 nm, outside both
SIF fits. Adjust the frame's footprint bounds for the flight software's clocking steps.
A positive signed contrast means the higher-numbered rows are brighter.
"""
function slice_contrasts(l1b; fpa_color=920)
    h5open(l1b) do h
        positions = read(h["FrameConfiguration/color_slice_position_o2"])
        start = h["FrameConfiguration/footprint_spatial_start_position"][1, :, :]
        stop = h["FrameConfiguration/footprint_spatial_end_position"][1, :, :]
        clock_start = h["FrameHeader/clocking_offset_start"][1,:]
        clock_interval = h["FrameHeader/clocking_offset_interval"][1,:]
        flags = h["InstrumentHeader/bad_sample_list"][:, :, 1]
        # The A-band is reversed between raw FPA colors and calibrated science
        # wavelengths. On orbit 58704a FPA 920 is science sample 101.
        science = size(flags,1) + h["Metadata/SciToFPAColorOffset"][1] + 1 - fpa_color
        1 <= science <= size(flags,1) || error("color is outside the active science detector")
        continuum = read(h["SoundingMeasurements/rad_continuum_o2"])
        ids = read(h["SoundingGeometry/sounding_id"])
        cube = h["SliceMeasurements/radiance_slice_o2"]
        # Read each selected slice in one hyperslab. Its position can change between frames.
        slices = [findfirst(==(fpa_color), col) for col in eachcol(positions)]
        rows = NamedTuple{(:sounding_id,:frame,:footprint,:signed_contrast,:brightness),
                          Tuple{Int64,Int,Int,Float64,Float64}}[]
        for slice in unique(filter(!isnothing, slices))
            radiance = cube[:, slice, :]
            for frame in findall(==(slice), slices), fp in axes(ids, 1)
                iszero(flags[science,fp]) || continue
                # OCO-2 Data User's Guide §6.1.4 gives the inclusive zero-based
                # last FPA column of each clocking step as 4*(|2*start| + i*interval).
                first_jump = 8abs(Int(clock_start[frame]))
                spacing = 4Int(clock_interval[frame])
                spacing > 0 || continue
                steps = max(0,cld(fpa_color - 1 - first_jump, spacing))
                offset = sign(clock_start[frame]) * steps
                firstrow, lastrow = Int(start[fp, frame]) + offset, Int(stop[fp, frame]) + offset
                1 <= firstrow <= lastrow <= size(radiance, 1) || continue
                width = (lastrow-firstrow+1) ÷ 3
                width >= 3 || continue
                a = filter(x -> isfinite(x) && x > 0, radiance[firstrow:firstrow+width-1, frame])
                b = filter(x -> isfinite(x) && x > 0, radiance[lastrow-width+1:lastrow, frame])
                min(length(a),length(b)) >= max(3,cld(width,2)) || continue
                left, right = Float64(median(a)), Float64(median(b))
                brightness = Float64(continuum[fp,frame])
                isfinite(brightness) && brightness > 0 || continue
                push!(rows, (sounding_id=ids[fp,frame],frame=frame,footprint=fp,
                             signed_contrast=2*(right-left)/(right+left),brightness=brightness))
            end
        end
        return rows
    end
end

function summarize_spatial(label, rows)
    isempty(rows) && return
    Δsif = getproperty.(rows, :Δsif)
    Δflag = getproperty.(rows, :Δflag)
    @printf("%s,%d,%.5f,%.5f,%.7f,%.7f,%.7f,%.6f,%.7f,%.7f,%.7f\n", label, length(rows),
            median(getproperty.(rows,:contrast)), median(getproperty.(rows,:brightness))/1e20,
            median(Δsif), median(abs.(Δsif)), quantile(abs.(Δsif),0.9), median(getproperty.(rows,:Δo2)),
            median(Δflag), median(abs.(Δflag)), quantile(abs.(Δflag),0.9))
end

"""Join same-sounding base/extended fits and summarize their changes by independent color-slice contrast."""
function check_red_spatial(l1b, csv; fpa_color=920)
    slices = slice_contrasts(l1b; fpa_color)
    # A steady spatial response or line tilt can give a sizable signed gradient
    # even in a homogeneous scene. Center each footprint using the whole orbit.
    baseline = Dict(fp => median(r.signed_contrast for r in slices if r.footprint == fp)
                    for fp in unique(getproperty.(slices, :footprint)))
    contrasts = Dict(r.sounding_id => r for r in slices)
    data, header = readdlm(csv, ',', String; header=true)
    index = Dict(name=>i for (i,name) in enumerate(vec(header)))
    pairs = NamedTuple{(:footprint,:contrast,:brightness,:Δsif,:Δo2,:Δflag),
                       Tuple{Int,Float64,Float64,Float64,Float64,Float64}}[]
    seen = Set{Int64}()
    for row in eachrow(data)
        id = parse(Int64, row[index["sounding_id"]])
        id in seen && error("duplicate paired fit for sounding $id")
        push!(seen,id)
        spatial = get(contrasts, id, nothing)
        isnothing(spatial) && continue
        (spatial.frame,spatial.footprint) == (parse(Int,row[index["frame"]]), parse(Int,row[index["footprint"]])) ||
            error("frame or footprint mismatch for sounding $id")
        value(field) = parse(Float64, row[index[field]])
        Δsif = value("sif_extended") - value("sif_base")
        Δo2 = value("o2_scale_extended") - value("o2_scale_base")
        Δflag = value("sif_extended") - value("sif_extended_flag0")
        isfinite(Δsif) && isfinite(Δo2) && isfinite(Δflag) || continue
        push!(pairs, (; spatial.footprint, contrast=abs(spatial.signed_contrast-baseline[spatial.footprint]), spatial.brightness, Δsif, Δo2, Δflag))
    end
    isempty(pairs) && error("no finite same-sounding fit / color-slice pairs")
    contrast = getproperty.(pairs,:contrast)
    q25,q75 = quantile(contrast,[0.25,0.75])
    @printf("# %d/%d paired fits with footprint-centered spatial contrast; FPA color %d, lower/upper quartiles %.5f / %.5f\n",
            length(pairs),size(data,1),fpa_color,q25,q75)
    println("group,n,median_contrast,median_brightness_1e20,median_delta_relative_sif,median_abs_delta_relative_sif,p90_abs_delta_relative_sif,median_delta_o2_scale,median_delta_flag2,median_abs_delta_flag2,p90_abs_delta_flag2")
    summarize_spatial("low", pairs[contrast .<= q25])
    summarize_spatial("high", pairs[contrast .>= q75])

    # Repeat within each footprint and brightness quartile to reduce sampling confounding.
    low, high = empty(pairs), empty(pairs)
    for fp in unique(getproperty.(pairs,:footprint))
        by_fp = filter(x -> x.footprint == fp, pairs)
        edges = quantile(getproperty.(by_fp,:brightness), [0.25,0.50,0.75])
        for bin in 1:4
            group = filter(x -> searchsortedfirst(edges,x.brightness) == bin, by_fp)
            length(group) >= 8 || continue
            q1,q3 = quantile(getproperty.(group,:contrast), [0.25,0.75])
            append!(low, filter(x -> x.contrast <= q1, group))
            append!(high, filter(x -> x.contrast >= q3, group))
        end
    end
    summarize_spatial("low_within_footprint_brightness", low)
    summarize_spatial("high_within_footprint_brightness", high)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: check_red_spatial.jl OCO2_L1B PAIRED_FITS.csv")
    check_red_spatial(ARGS...)
end
