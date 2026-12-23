# Detector templates of the quick K I screen: the convolved line profile per window and
# the cached profile bank.

#### Detector template of one window

# The ready native ILS operator can be backend-specific. Its original response
# matrix is on the host and uses the same detector and fine-grid samples.
quick_potassium_response(R::AbstractMatrix) = R
quick_potassium_response(R::CachedNativeResponse) = R.matrix

"""
    QuickPotassiumTemplate(rows, wavelength, response, profiles)

The part of a window's instrument response the screen needs: detector `rows`
around the line, the fine `wavelength` samples (nm, relative to the window's
reference) those rows respond to, and the `response` block between them
(detector × fine, Float64 on the host). `profiles` is `nothing`, or a bank of
detector-convolved line profiles keyed by (center index, Lorentz half width)
that a footprint's soundings share.
"""
struct QuickPotassiumTemplate{R<:AbstractMatrix{Float64},P}
    rows::UnitRange{Int}
    wavelength::Vector{Float64}
    response::R
    profiles::P
end
const QuickPotassiumProfileBank = Dict{Tuple{Int,Float64},Vector{Float64}}
const BankedPotassiumTemplate = QuickPotassiumTemplate{<:AbstractMatrix{Float64},QuickPotassiumProfileBank}

"""One banked template per cached native response (footprint and window) of a run."""
const QuickPotassiumCache = IdDict{Any,BankedPotassiumTemplate}

"""The per-run cache of a screen: none without a screen."""
screen_cache(::NoEmissionScreen) = nothing
screen_cache(::PotassiumResidualScreen) = QuickPotassiumCache()

function quick_potassium_row_support(response::SparseMatrixCSC)
    columns = axes(response,2)
    has_weight(j) = response.colptr[j] < response.colptr[j+1]
    return findfirst(has_weight,columns), findlast(has_weight,columns)
end

function quick_potassium_row_support(response::AbstractMatrix)
    columns = axes(response,2)
    has_weight(j) = any(!iszero,view(response,:,j))
    return findfirst(has_weight,columns), findlast(has_weight,columns)
end

# Fine-grid columns from the first to the last column with any weight; none without weights.
support_columns(::Nothing,::Nothing) = 1:0
support_columns(first_column::Int,last_column::Int) = first_column:last_column

quick_potassium_host_matrix(response::SparseMatrixCSC) = SparseMatrixCSC{Float64,Int}(response)
quick_potassium_host_matrix(response::AbstractMatrix) = Matrix{Float64}(response)

# Detector rows whose offsets (nm, increasing) lie within `radius` of `center`.
rows_within(offset_nm::AbstractVector,center,radius) =
    searchsortedfirst(offset_nm,center-radius):searchsortedlast(offset_nm,center+radius)

function build_quick_potassium_template(w,center,radius,profiles)
    rows = rows_within(w.detector_offset_nm,center,radius)
    response = quick_potassium_response(w.response)[rows,:]
    cols = support_columns(quick_potassium_row_support(response)...)
    return QuickPotassiumTemplate(rows,Float64.(w.λ[cols]),quick_potassium_host_matrix(response[:,cols]),profiles)
end

"""
    quick_potassium_template(cache, w, R, center, parameters)

Template of window `w` for a line at detector wavelength `center` (nm relative
to `w.center_nm`). With a run cache and a cached native response `R`, soundings of
one footprint share a wider template built around the nominal line position,
with a profile bank, as long as their center stays within
`QUICK_POTASSIUM_CACHE_MARGIN_NM` of it. Every other case builds the exact
template for this sounding.
"""
quick_potassium_template(cache,w,R,center,parameters) =
    build_quick_potassium_template(w,center,parameters.half_window_nm,nothing)
function quick_potassium_template(cache::QuickPotassiumCache,w,R::CachedNativeResponse,center,parameters)
    nominal = parameters.center_nm-w.center_nm
    radius = parameters.half_window_nm
    margin = QUICK_POTASSIUM_CACHE_MARGIN_NM
    abs(center-nominal) <= margin || return build_quick_potassium_template(w,center,radius,nothing)
    return get!(() -> build_quick_potassium_template(w,nominal,radius+margin,QuickPotassiumProfileBank()),cache,R)
end

#### Which windows and pixels are screened

# The line is terrestrial emission in front of reflected sunlight; a direct-sun
# path does not view the surface.
screens_path(::ReflectedSun) = true
screens_path(path) = false
# The template needs the response matrix of a prepared or measured instrument.
screens_instrument(::Union{PreparedResponse,MeasuredResponse}) = true
screens_instrument(instrument) = false

function quick_potassium_covers(w,parameters=DEFAULT_POTASSIUM_SCREEN_PARAMETERS)
    nominal = parameters.center_nm-w.center_nm
    return screens_path(w.window.path) && screens_instrument(w.window.instrument) &&
           length(w.detector_offset_nm) >= parameters.min_detector_pixels &&
           first(w.detector_offset_nm) <= nominal <= last(w.detector_offset_nm)
end
