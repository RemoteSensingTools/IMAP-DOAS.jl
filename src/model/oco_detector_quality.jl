# Native OCO detector-quality policy: which flagged L1B detector pixels keep their noise
# (run key `oco.detector_quality`), with its run-file labels, and the detector pixels a
# run excludes whatever their flag (`oco.excluded_detector_pixels`).

"""Which flagged native OCO detector pixels keep their noise (run key `oco.detector_quality`)."""
abstract type DetectorQuality end
"""Only pixels with quality flag 0 (the default, `"strict"`)."""
struct StrictDetectorQuality <: DetectorQuality end
"""
Also the spatial-only flag of the first O₂ A-band pixels, as the archived
early-A-band SIF window did (`"early_o2_spatial"`).
"""
struct EarlyO2SpatialQuality <: DetectorQuality end
"""
The archived OCO v42_4 preprocessor (`"oco_v42_4"`): the early O₂ A-band
spatial flag as `EarlyO2SpatialQuality`, and signed calibrated radiance in the
two gas bands.
"""
struct ArchivedOCODetectorQuality <: DetectorQuality end
detector_quality_name(::StrictDetectorQuality) = "strict"
detector_quality_name(::EarlyO2SpatialQuality) = "early_o2_spatial"
detector_quality_name(::ArchivedOCODetectorQuality) = "oco_v42_4"
"""Detector-quality policies accepted by the run key `oco.detector_quality`."""
const DETECTOR_QUALITIES = label_table(detector_quality_name,
                                       (StrictDetectorQuality(), EarlyO2SpatialQuality(), ArchivedOCODetectorQuality()))
"""Whether the spatial-only flag of the first O₂ A-band pixels keeps nominal noise."""
keeps_early_o2_spatial_flag(::DetectorQuality) = false
keeps_early_o2_spatial_flag(::Union{EarlyO2SpatialQuality,ArchivedOCODetectorQuality}) = true
"""Whether calibrated radiance in the gas bands may be negative (dark channels after background subtraction)."""
keeps_signed_gas_radiance(::DetectorQuality) = false
keeps_signed_gas_radiance(::ArchivedOCODetectorQuality) = true

"""
    ExcludedDetectorPixels(pixels)

Detector pixels that no fit of a run uses, whatever their L1B quality flag
(run key `oco.excluded_detector_pixels`): one-based pixels by
`(band, footprint)`. The default excludes nothing.
"""
struct ExcludedDetectorPixels
    pixels::Dict{Tuple{Int,Int},Vector{Int}}
    function ExcludedDetectorPixels(pixels=Dict{Tuple{Int,Int},Vector{Int}}())
        for ((band,footprint),ids) in pixels
            band in eachindex(OCO_BAND_NAMES) && 1 <= footprint <= OCO_FOOTPRINTS ||
                throw(ArgumentError("excluded detector pixels need an OCO band 1 through $(length(OCO_BAND_NAMES)) " *
                                    "and a footprint 1 through $OCO_FOOTPRINTS, got band $band, footprint $footprint"))
            !isempty(ids) && allunique(ids) && all(in(1:OCO_DETECTOR_PIXELS),ids) ||
                throw(ArgumentError("excluded detector pixels of band $(OCO_BAND_NAMES[band]), footprint $footprint must be " *
                                    "distinct one-based pixels from 1 to $OCO_DETECTOR_PIXELS, got $ids"))
        end
        return new(pixels)
    end
end
"""Which of the detector pixels `pixels` of a band and footprint a run excludes."""
function excluded(x::ExcludedDetectorPixels,band,footprint,pixels)
    ids = get(x.pixels,(band,footprint),Int[])
    return BitVector(pixel in ids for pixel in pixels)
end
"""The excluded pixels as the run key gives them: band name, then footprint."""
function excluded_pixel_table(x::ExcludedDetectorPixels)
    table = Dict{String,Dict{String,Vector{Int}}}()
    for ((band,footprint),ids) in x.pixels
        get!(() -> Dict{String,Vector{Int}}(),table,OCO_BAND_NAMES[band])[string(footprint)] = ids
    end
    return table
end
