# The declared content of the columnar product: one `column(...)` per
# variable. Fit-group columns read a `FitView` (the fit, its prepared windows
# and the alignment of its states with the declaration); sounding columns
# read a `SoundingView`. A getter returns `nothing` when the value is absent
# in this row (the row keeps the fill). Paths name the HDF5 sounding-product
# dataset or attribute holding the same value (`{window}`, `{column}`: the
# element along the window or column-product axis).

"""One fit of a sounding as the extractor sees it."""
struct FitView{F,W}
    fit::F
    windows::W                    # records of the group's windows (`window_record`), in group order
    j::Int                        # spectrum of the scene (columnar products hold one)
    state::Vector{Int}            # declared position of each fit state (0: undeclared)
    nonlinear::Vector{Int}        # declared position of each nonlinear state
    column_ids::Vector{String}    # the fit's column products ...
    column_index::Vector{Int}     # ... and their declared positions
    pixel_count::Vector{Int}      # detectors of each window
    codes::Vector{UInt32}         # prior-audit codes of the batch (`register_codes!`) ...
    code_offset::Int              # ... before this fit's first prior-trace row
end

"""One sounding: its record, its fit groups and its derived products (`SoundingProducts`)."""
struct SoundingView{S,R,P}
    scene::S
    results::R
    products::P
end

#### Lazy per-row values
#
# Getters return the fit's own arrays, views of them, or `LazyMap`s: nothing
# is materialised per row.

"""`f` applied to each element of `a` (a vector or a tuple) when it is read."""
struct LazyMap{F,A}
    f::F
    a::A
end
lazymap(f, a) = LazyMap(f, a)
Base.length(m::LazyMap) = length(m.a)
Base.eachindex(m::LazyMap) = Base.OneTo(length(m.a))
Base.@propagate_inbounds Base.getindex(m::LazyMap, k::Integer) = m.f(m.a[k])

"""A per-pixel value given window by window: part `k` holds window `k`'s detectors."""
struct PerWindow{P<:LazyMap}
    parts::P
end

"""Field `K` of a named tuple, with the name in the type so that getters infer their element type."""
@inline field(x, ::Val{K}) where {K} = getproperty(x, K)
"""Field `K`, or `nothing` where the fit has no such field (resolved at compile time for named tuples)."""
@inline field_or_nothing(x, ::Val{K}) where {K} = hasproperty(x, K) ? getproperty(x, K) : nothing

# Values over the windows of the group.
per_window(f, v::FitView) = lazymap(f, v.windows)
# Native detector content exists when every window has detector IDs.
native(f, v::FitView) = all(w -> !isempty(w.pixel), v.windows) ? f() : nothing
pixels(f, v::FitView) = native(() -> PerWindow(per_window(f, v)), v)
detector_flags(v::FitView) = all(w -> !isempty(w.pixel) && length(w.flag) == length(w.pixel), v.windows) ?
    PerWindow(per_window(w -> w.flag, v)) : nothing

# SpikeEOF arrays of a window without SpikeEOF data: NaN scores, zero flags.
spike_part(::Nothing, w, key, j, ::Type{T}) where {T<:AbstractFloat} = lazymap(_ -> T(NaN), w.pixel)
spike_part(::Nothing, w, key, j, ::Type{UInt8}) = lazymap(_ -> zero(UInt8), w.pixel)
spike_part(spike, w, key, j, ::Type{T}) where {T} = lazymap(T, view(field(spike, key), :, j))
has_spike(v::FitView) = any(w -> !isnothing(w.spike), v.windows)
spike_pixels(v::FitView, key, ::Type{T}) where {T} =
    native(() -> has_spike(v) ? PerWindow(per_window(w -> spike_part(w.spike, w, key, v.j, T), v)) : nothing, v)
spike_protected(::Nothing, w) = lazymap(_ -> zero(UInt8), w.pixel)
spike_protected(spike, w) = lazymap(UInt8, spike.protected)
spike_count(f, v::FitView) = native(() -> has_spike(v) ? sum(map(w -> spike_window_count(f, w.spike), v.windows)) : nothing, v)
spike_window_count(f, ::Nothing) = 0
spike_window_count(f, spike) = f(spike)

# Effective-oxygen reflector pressures (`write_effective_oxygen_pressure`).
effective_index(w) = findfirst(s -> effective_oxygen_path(s.kind), w.states)
"""The effective-oxygen reflector state of a prepared window and its upper bound, or `nothing`."""
function effective_reflector(w)
    i = effective_index(w)
    isnothing(i) && return nothing
    id = w.states[i].id
    return (; id, upper=Float64(w.priors[id].upper))
end
has_effective_oxygen(v::FitView) = any(w -> !isnothing(w.effective), v.windows)
effective_pressure(v::FitView, w) = reflector_pressure(v, w.effective)
reflector_pressure(v::FitView, ::Nothing) = NaN
reflector_pressure(v::FitView, e) = v.fit.state[findfirst(==(e.id), v.fit.names)]
effective_upper(w) = isnothing(w.effective) ? NaN : w.effective.upper
oxygen(f, v::FitView) = has_effective_oxygen(v) ? f() : nothing
physical_emission(v::FitView) = any(w -> w.surface_emission, v.windows) ? per_window(w -> UInt8(w.surface_emission), v) : nothing

# Optional per-window products: absent windows keep the fill.
window_value(::Nothing, key) = nothing
window_value(p, key) = field(p, key)
per_window_product(v::FitView, products, key) = per_window(w -> window_value(get(products, w.id, nothing), key), v)
per_window_screen(v::FitView, key) = per_window_screen(v, field_or_nothing(v.fit, Val(:potassium_screen)), key)
per_window_screen(v::FitView, ::Nothing, key) = nothing
per_window_screen(v::FitView, screen, key) = per_window_product(v, screen, key)

"""Prior-audit label fields, in the order `write_prior_trace` codes them."""
const PRIOR_SOURCE_FIELDS = (:mean_source, :sigma_source, :sequence_status, :initial_source)
"""Codes of one prior-audit label field (`PRIOR_SOURCE_FIELDS[slot]`) over the fit's trace rows."""
source_codes(v::FitView, slot) =
    lazymap(k -> v.codes[v.code_offset + length(PRIOR_SOURCE_FIELDS) * (k - 1) + slot], eachindex(v.fit.prior_trace))

"""Whether a window's SIF product carries relative SIF (log-radiance fits, `sif_product`)."""
reports_relative_sif(::LogRadianceSpace) = true
reports_relative_sif(::FitSpace) = false

"""Units of a state-ordered variable whose states have different units."""
state_units(g) = "mixed: see $(group_column(g, "state_units"))"

function fit_columns(g::GroupDescription, recipe, ws, storage::CovarianceStorage)
    n(x) = group_column(g, x)
    status = fit_status_enumeration()
    cols = AbstractColumn[
        column(n("state_fitted"), UInt8, StateMask(), v -> lazymap(_ -> one(UInt8), v.state); units="1", path="",
               long_name="1 where the state was fitted in this row, 0 where not (fire or candidate models); fill without a fit",
               flag_values=UInt8[0, 1], flag_meanings="not_fitted fitted"),
        column(n("state"), Float64, OnStates(), v -> v.fit.product_state; units=state_units(g), path="state",
               long_name="retrieved state in recipe coordinates"),
        column(n("prior_mean"), Float64, OnStates(), v -> v.fit.prior_mean; units=state_units(g),
               long_name="prior mean (0 for generated linear coefficients)", path="prior_mean"),
        column(n("prior_sigma"), Float64, OnStates(), v -> v.fit.prior_sigma; units=state_units(g),
               long_name="prior standard deviation; Inf marks a flat (uninformative) prior", path="prior_sigma",
               log_radiance_linear_regularization_sigma=ARCHIVE_LOG_CONTINUUM_LINEAR_SIGMA),
        column(n("posterior_sigma"), Float32, OnStates(), v -> v.fit.posterior_sigma; units=state_units(g),
               long_name="posterior standard deviation, sqrt(diag(covariance))", path="posterior_sigma"),
        covariance_column(storage, g),
        column(n("averaging_kernel"), Float32, StateMatrix(), v -> v.fit.averaging_kernel; units="ratio of the states' units",
               long_name="averaging kernel", path="averaging_kernel", content=AveragingKernelContent(),
               comment="A[i,j] = d x_hat_i / d x_j: C/NumPy order (sounding, $(dimension(g, STATE_SUFFIX)) = retrieved i, " *
                       "$(dimension(g, STATE_TRUE_SUFFIX)) = true j)"),
        column(n("chi2"), Float32, Scalar(), v -> v.fit.chi2; units="1", path="chi2",
               long_name="reduced chi-square: sum over valid channels of (residual/noise)^2 divided by (valid channels - dof)"),
        column(n("dof"), Float32, Scalar(), v -> v.fit.dof; units="1", path="dof",
               long_name="degrees of freedom for signal, trace of the averaging kernel"),
        column(n("newton_decrement"), Float32, Scalar(), v -> v.fit.newton_decrement; units="1", path="newton_decrement",
               long_name="remaining Gauss-Newton step in posterior standard deviations (sqrt of the Newton decrement)"),
        column(n("iterations"), Int16, Scalar(), v -> v.fit.iterations; units="1", path="iterations",
               long_name="solver iterations"),
        flag_column(n("accepted"), v -> v.fit.accepted; long_name="the recipe's fit-acceptance decision", path="accepted"),
        column(n("status"), UInt8, Scalar(), v -> v.fit.status; units="1", path="status", encoding=status,
               long_name="solver status of the fit"),
        column(n("stop_criterion"), UInt8, Scalar(), v -> v.fit.stop_criterion; units="1", path="stop_criterion",
               encoding=stop_criterion_enumeration(), long_name="criterion that ended the fit"),
        flag_column(n("previous_frame_prior"), v -> v.fit.used_previous; path="previous_frame_prior",
                    long_name="1 where a walking prior used the previous accepted frame"),
        column(n("nonlinear_prior_mean"), Float64, OnNonlinear(), v -> v.fit.nonlinear_prior_mean; units=state_units(g),
               long_name="prior mean of each nonlinear state in this row", path="nonlinear_prior_mean"),
        column(n("nonlinear_prior_sigma"), Float64, OnNonlinear(), v -> v.fit.nonlinear_prior_sigma; units=state_units(g),
               long_name="prior standard deviation of each nonlinear state in this row", path="nonlinear_prior_sigma"),
        column(n("nonlinear_initial"), Float64, OnNonlinear(), v -> v.fit.nonlinear_initial; units=state_units(g),
               long_name="first guess of each nonlinear state", path="nonlinear_initial"),
        column(n("nonlinear_at_bound"), UInt8, OnNonlinear(), v -> v.fit.nonlinear_at_bound; units="1", path="nonlinear_at_bound",
               long_name="where each nonlinear state ended in its interval; posterior sigma, covariance and averaging kernel " *
                         "are local linearisations that do not hold at an active bound",
               comment="the retrieval's StateBound; at a bound within nonlinear_at_bound_margin_fraction of a finite " *
                       "interval (global attribute), on a half-infinite interval only at its finite end",
               flag_values=STATE_BOUND_CODES, flag_meanings=STATE_BOUND_FLAG_MEANINGS),
        column(n("window_channel_count"), Int16, OnWindows(), v -> v.fit.window_channel_count; units="1",
               long_name="detector channels of each window in this fit", path="window_channel_count",
               content=IdentifierContent()),
        # SIF products, one entry per window.
        flag_column(n("sif_requested"), v -> lazymap(p -> p.requested, v.fit.sif_products); placement=OnWindows(),
                    long_name="the recipe requests SIF from the window", path="sif_products/{window}/requested"),
        flag_column(n("sif_usable"), v -> lazymap(p -> p.usable, v.fit.sif_products); placement=OnWindows(),
                    long_name="SIF of the window is usable", path="sif_products/{window}/usable"),
        column(n("sif_reason"), UInt8, OnWindows(), v -> lazymap(p -> p.reason, v.fit.sif_products); units="1",
               encoding=sif_reason_enumeration(), long_name="why the SIF product is (not) usable",
               path="sif_products/{window}/reason"),
        column(n("sif_amplitude"), Float32, OnWindows(), v -> lazymap(p -> p.amplitude, v.fit.sif_products);
               units=FIT_RADIANCE_UNITS,
               long_name="SIF in fit radiance units, at sif_reference_nm (radiance windows) or at the reported " *
                         "detector pixel (log_radiance windows); physical SIF = this x radiance_scale_photons " *
                         "(native OCO, photons s-1 m-2 sr-1 um-1)", path="sif_products/{window}/amplitude",
               comment=sif_amplitude_comment(g)),
        column(n("sif_sigma"), Float32, OnWindows(), v -> lazymap(p -> p.sigma, v.fit.sif_products);
               units="as sif_amplitude", long_name="SIF uncertainty", path="sif_products/{window}/sigma")]
    append!(cols, continuum_columns(g, ws))
    if any(w -> reports_relative_sif(w.fit_space), ws)
        rel(key, T, units, long_name) = column(n("sif_" * String(key)), T, OnWindows(),
            (K = Val(key); v -> lazymap(p -> field_or_nothing(p, K), v.fit.sif_products)); units, long_name,
            path="sif_products/{window}/$key")
        append!(cols, [rel(:relative_amplitude, Float32, "1", "SIF relative to the continuum (log-radiance windows)"),
            rel(:relative_sigma, Float32, "1", "uncertainty of the relative SIF"),
            rel(:sigma_legacy, Float32, "as sif_amplitude", "continuum times relative SIF uncertainty (heritage definition)"),
            rel(:continuum, Float64, "as sif_amplitude", "continuum at the SIF reference detector"),
            rel(:reference_pixel, Int16, "1", "1-based detector of the SIF reference"),
            column(n("chi2_nminus1"), Float32, Scalar(), v -> field_or_nothing(v.fit, Val(:chi2_nminus1)); units="1", path="chi2_nminus1",
                   long_name="chi-square in fit space divided by (valid channels - 1)"),
            column(n("fit_residual"), Float32, OnPixels(), v -> field_or_nothing(v.fit, Val(:fit_residual)); units="fit-space units",
                   long_name="residual in fit space", path="fit_residual", content=SpectraContent()),
            column(n("fit_noise_sigma"), Float32, OnPixels(), v -> field_or_nothing(v.fit, Val(:fit_noise_sigma)); units="fit-space units",
                   long_name="noise in fit space", path="fit_noise_sigma", content=SpectraContent())])
    end
    append!(cols, spectra_columns(g))
    append!(cols, detector_columns(g))
    if any(w -> !isnothing(w.potassium), ws)
        append!(cols, potassium_product_columns(g))
    end
    if any(w -> haskey(recipe.detection, w.id), ws)
        append!(cols, potassium_screen_columns(g))
    end
    append!(cols, column_product_columns(g))
    append!(cols, prior_trace_columns(g))
    isempty(g.reflector_policy) || append!(cols, effective_oxygen_columns(g))
    return cols
end

"""
The `sif_amplitude` comment: the conversion to mW m-2 sr-1 nm-1 where the run
input declares photon radiance for a window of the group (`radiance_units`).
"""
sif_amplitude_comment(g) = converts_sif_to_energy(g) ?
    "SIF in mW m-2 sr-1 nm-1 = sif_amplitude x radiance_scale_photons x " *
    "sif_to_mw_m2_sr_nm_per_photon_radiance (h c / sif_reference_nm, both per window of this group), " *
    "where radiance_scale_photons converts to photons s-1 m-2 sr-1 um-1 (native OCO); " *
    "IMAPDOAS.sif_mw_m2_sr_nm. " * POLARIZATION_NOTE :
    "the run input does not declare photon radiance for these windows, so the product gives no conversion to " *
    "mW m-2 sr-1 nm-1"

covariance_column(::PackedCovariance, g::GroupDescription) = column(group_column(g, "covariance"), Float32, PackedStates(),
    v -> v.fit.covariance; units="product of the two states' units", long_name="posterior covariance, packed lower triangle",
    path="covariance", packing="lower triangle, row-major (NumPy tril_indices order): element k (0-based) = S[i, j], " *
                               "k = i(i+1)/2 + j for 0 <= j <= i < n along $(dimension(g, STATE_SUFFIX))")
covariance_column(::FullCovariance, g::GroupDescription) = column(group_column(g, "covariance"), Float32, StateMatrix(),
    v -> v.fit.covariance; units="product of the two states' units", long_name="posterior covariance", path="covariance",
    comment="S[i,j]: C/NumPy order (sounding, $(dimension(g, STATE_SUFFIX)), $(dimension(g, STATE_TRUE_SUFFIX)))")

"""
The fitted continuum at each window's reference without and with SIF
(`reference_level`), and what reconstructs it at other wavelengths
(`continuum_model`): the fit-to-scene radiance factor and, for detector
polynomials, the reference detector (main table) and the detector samples
(per pixel, kept with the spectra).
"""
function continuum_columns(g, ws)
    n(x) = group_column(g, x)
    level(terms, key) = (T = Val(terms); K = Val(key); v -> lazymap(c -> field(field(c, T), K), v.fit.continuum))
    radiance_units = "scene radiance units: continuum_*_normalized x continuum_radiance_scale (OCO L1B: photons s-1 m-2 sr-1 um-1)"
    normalized_units = "fit radiance units per unit solar continuum (native OCO: fraction of the L1B band continuum)"
    cols = AbstractColumn[]
    for (label, terms, with) in CONTINUUM_TERMS
        append!(cols, AbstractColumn[
            column(n("continuum_$(label)_radiance"), Float64, OnWindows(), level(terms, :radiance); units=radiance_units,
                   content=ContinuumContent(), path="continuum_$(label)_radiance",
                   long_name="fitted continuum at the window reference$with"),
            column(n("continuum_$(label)_radiance_sigma"), Float32, OnWindows(), level(terms, :radiance_sigma); units=radiance_units,
                   content=ContinuumContent(), path="continuum_$(label)_radiance_sigma",
                   long_name="uncertainty of continuum_$(label)_radiance"),
            column(n("continuum_$(label)_normalized"), Float64, OnWindows(), level(terms, :normalized); units=normalized_units,
                   content=ContinuumContent(), path="continuum_$(label)_normalized",
                   long_name="fitted continuum polynomial at the window reference, per unit solar continuum$with"),
            column(n("continuum_$(label)_normalized_sigma"), Float32, OnWindows(), level(terms, :normalized_sigma);
                   units=normalized_units, content=ContinuumContent(), path="continuum_$(label)_normalized_sigma",
                   long_name="uncertainty of continuum_$(label)_normalized")])
    end
    append!(cols, AbstractColumn[
        column(n("continuum_wavelength_nm"), Float64, OnWindows(), v -> lazymap(c -> c.no_sif.wavelength_nm, v.fit.continuum);
               units="nm", content=ContinuumContent(), path="continuum_wavelength_nm",
               long_name="wavelength of the continuum polynomial reference"),
        column(n("continuum_radiance_scale"), Float64, OnWindows(), v -> per_window(w -> scene_radiance_scale(w.radiance_scale), v);
               units="scene radiance units per fit radiance unit", content=ContinuumContent(), path="continuum_radiance_scale",
               long_name="factor from fit radiance units to scene radiance (1 without a scene scale)"),
        column(n("continuum_scene_sif_shape"), UInt8, OnWindows(), v -> per_window(w -> w.scene_sif_shape, v); units="1",
               content=ContinuumContent(), path="", flag_values=UInt8.(0:length(SCENE_SIF_SHAPE_MEANINGS)-1),
               flag_meanings=join(SCENE_SIF_SHAPE_MEANINGS, " "),
               long_name="whether the fit used a tabulated SIF shape from the scene input",
               comment="such a shape is stored only in the HDF5 product (continuum_sif_shape/<window>); without it the " *
                       "fluorescence term of the continuum model cannot be rebuilt from this product")])
    any(w -> has_detector_coordinate(w.polynomial.basis), ws) && append!(cols, detector_coordinate_columns(g))
    return cols
end
has_detector_coordinate(::DetectorPolynomial) = true
has_detector_coordinate(::PolynomialBasis) = false

"""The coordinate of detector polynomials (`DetectorCoordinate`); fill for the group's other windows."""
function detector_coordinate_columns(g)
    n(x) = group_column(g, x)
    return AbstractColumn[
        column(n("continuum_detector_reference_id"), Float64, OnWindows(), v -> per_window(detector_reference_id, v);
               units="1", content=ContinuumContent(), path="continuum_detector/{window}/reference_id",
               long_name="reference detector of a detector-polynomial continuum (x = detector index - this)"),
        column(n("continuum_detector_nm"), Float64, OnPixels(),
               v -> PerWindow(per_window(w -> detector_samples(w, w.ref_nm), v)); units="nm",
               content=SpectraContent(), path="continuum_detector/{window}/detector_nm",
               long_name="detector wavelength of each sample of the detector-polynomial coordinate"),
        column(n("continuum_detector_id"), Float64, OnPixels(),
               v -> PerWindow(per_window(w -> detector_samples(w, w.detector_ids), v)); units="1",
               content=SpectraContent(), path="continuum_detector/{window}/detector_id",
               long_name="detector index of each sample of the detector-polynomial coordinate")]
end
# Window records hold the factor, not the basis type, and every window gives
# values of one type, so a group mixing families stays type-stable; windows of
# other families give NaN, the fill of these Float64 columns.
detector_reference_id(w) = isempty(w.detector_ids) ? NaN : Float64(middle_detector_id(w.detector_ids)) * w.detector_factor
detector_samples(w, values) = (s = w.detector_factor; lazymap(x -> Float64(x) * s, values))
detector_sample_factor(::DetectorPolynomial) = 1.0
detector_sample_factor(::PolynomialBasis) = NaN

"""Radiance units of fitted spectra: native OCO divides the L1B radiance by `radiance_scale_photons`."""
const FIT_RADIANCE_UNITS = "fit radiance units: scene radiance / radiance_scale_photons (dimensionless for native OCO)"

"""Stored codes and CF flag meanings of the retrieval's `StateBound` (`BoundInterior` -> "interior", …)."""
const STATE_BOUND_CODES = UInt8[Integer(b) for b in instances(StateBound)]
const STATE_BOUND_FLAG_MEANINGS = join((lowercase(chopprefix(string(b), "Bound")) for b in instances(StateBound)), " ")

"""Per-pixel arrays (the spectra), governed by the spectra policy."""
function spectra_columns(g)
    n(x) = group_column(g, x)
    s(name, T, get; units, long_name, path=name) =
        column(n(name), T, OnPixels(), get; units, long_name, path, content=SpectraContent())
    return AbstractColumn[
        s("modeled", Float32, v -> v.fit.modeled; units=FIT_RADIANCE_UNITS, long_name="modeled radiance"),
        s("residual", Float32, v -> v.fit.residual; units=FIT_RADIANCE_UNITS,
          long_name="measured minus modeled radiance (NaN on masked channels)"),
        s("mask", UInt8, v -> v.fit.mask; units="1", long_name="1 where the channel entered the fit"),
        s("detector_nm", Float64, v -> v.fit.detector_nm; units="nm", long_name="detector wavelength"),
        s("radiance", Float32, v -> pixels(w -> view(w.y, :, v.j), v); units=FIT_RADIANCE_UNITS, long_name="measured radiance"),
        s("noise_sigma", Float32, v -> pixels(w -> view(w.noise, :, v.j), v); units=FIT_RADIANCE_UNITS,
          long_name="noise standard deviation used in the fit"),
        s("detector_pixel", Int16, v -> pixels(w -> w.pixel, v); units="1", long_name="1-based detector index in the L1B band"),
        s("detector_flag", UInt8, detector_flags; units="1", long_name="L1B detector quality flag"),
        s("spike_eof_score", Float32, v -> spike_pixels(v, Val(:score), Float32); units="1", long_name="SpikeEOF score"),
        s("noise_sigma_nominal", Float32, v -> spike_pixels(v, Val(:nominal), Float32); units=FIT_RADIANCE_UNITS,
          long_name="nominal noise before SpikeEOF reweighting"),
        s("detector_usable", UInt8, v -> spike_pixels(v, Val(:usable), UInt8); units="1", long_name="detector usable for SpikeEOF"),
        s("spike_eof_triggered", UInt8, v -> spike_pixels(v, Val(:triggered), UInt8); units="1", long_name="SpikeEOF triggered"),
        s("spike_eof_inflated", UInt8, v -> spike_pixels(v, Val(:inflated), UInt8); units="1", long_name="noise inflated by SpikeEOF"),
        s("spike_eof_protected_nominal", UInt8, v -> spike_pixels(v, Val(:retained), UInt8); units="1",
          long_name="protected pixel kept at nominal noise"),
        s("spike_eof_protected", UInt8, v -> native(() -> has_spike(v) ? PerWindow(per_window(w -> spike_protected(w.spike, w), v)) : nothing, v); units="1",
          long_name="pixel protected from SpikeEOF reweighting")]
end

"""Per-window detector context of native soundings."""
function detector_columns(g)
    n(x) = group_column(g, x)
    d(name, T, get; units, long_name, content=DetectorContent()) = column(n(name), T, OnWindows(), get; units, long_name, path=name, content)
    return AbstractColumn[
        d("native_band", Int8, v -> native(() -> per_window(w -> w.native_band, v), v); units="1", long_name="1-based OCO band"),
        d("radiance_scale_photons", Float64, v -> native(() -> per_window(w -> w.radiance_scale, v), v);
          units="photons s-1 m-2 sr-1 um-1", content=CoreContent(),
          long_name="radiance scale of the window's fit units: physical radiance = fit radiance x this (native OCO); " *
                    "a scene file gives it only for photon radiance (scene contract), NaN where it gives none"),
        d("surface_pressure_hpa", Float32, v -> native(() -> per_window(w -> w.surface_pressure_hpa, v), v);
          units="hPa", long_name="surface pressure of the window's atmosphere"),
        d("h2o_anchor_kg_m2", Float32, v -> native(() -> per_window(w -> w.h2o_anchor_kg_m2, v), v);
          units="kg m-2", long_name="slant water column (meteorological column times the incident plus viewing airmass) " *
                                    "anchoring the water scale"),
        d("spike_eof_score_available", UInt8, v -> native(() -> per_window(w -> !isnothing(w.spike) && w.spike.available, v), v);
          units="1", long_name="1 where the window has SpikeEOF scores", content=SpikeEOFContent()),
        column(n("spike_eof_triggered_count"), Int16, Scalar(), v -> spike_count(s -> count(view(s.triggered, :, v.j)), v);
               units="1", long_name="pixels with a triggered SpikeEOF score", path="spike_eof_triggered_count", content=SpikeEOFContent()),
        column(n("spike_eof_protected_triggered_count"), Int16, Scalar(),
               v -> spike_count(s -> count(k -> s.triggered[k, v.j] & s.protected[k], axes(s.triggered, 1)), v); units="1",
               long_name="protected pixels with a triggered score", path="spike_eof_protected_triggered_count", content=SpikeEOFContent()),
        column(n("spike_eof_protected_nominal_count"), Int16, Scalar(), v -> spike_count(s -> count(view(s.retained, :, v.j)), v);
               units="1", long_name="protected pixels kept at nominal noise", path="spike_eof_protected_nominal_count",
               content=SpikeEOFContent())]
end

function potassium_product_columns(g)
    n(x) = group_column(g, x)
    k(key, T, units, long_name) = column(n("potassium_" * String(key)), T, OnWindows(),
        (K = Val(key); v -> per_window_product(v, v.fit.potassium_products, K)); units, long_name,
        path="potassium_products/{window}/$key")
    return AbstractColumn[
        k(:area, Float32, "fit radiance units x nm", "potassium emission line area in fit units"),
        k(:sigma, Float32, "fit radiance units x nm", "uncertainty of the line area"),
        k(:area_mw_m2_sr, Float32, "mW m-2 sr-1", "potassium emission line radiance (photon line area x h c / " *
            "line center), in the polarization the scene radiance represents (OCO L1B: one linear polarization; " *
            "the total intensity of unpolarized K I emission is twice this)"),
        k(:sigma_mw_m2_sr, Float32, "mW m-2 sr-1", "uncertainty of the line radiance"),
        k(:intrinsic_fwhm_nm, Float32, "nm", "intrinsic line full width at half maximum"),
        k(:intrinsic_fwhm_sigma_nm, Float32, "nm", "uncertainty of the intrinsic width"),
        k(:area_fwhm_covariance, Float32, "fit radiance units x nm2", "covariance of line area and width"),
        k(:area_fwhm_covariance_mw_m2_sr_nm, Float32, "mW m-2 sr-1 nm", "covariance of line radiance and width"),
        k(:lorentz_hwhm_nm, Float32, "nm", "Lorentz half width at half maximum"),
        k(:width_fitted, UInt8, "1", "1 where the width was fitted"),
        k(:width_at_bound, UInt8, "1", "1 where the fitted width is at a bound"),
        k(:width_interval_in_bounds, UInt8, "1", "1 where the width's 1-sigma interval is within the bounds"),
        k(:width_usable, UInt8, "1", "1 where the width is usable"),
        k(:width_measurement_response, Float32, "1", "averaging-kernel diagonal of the width state")]
end

function potassium_screen_columns(g)
    n(x) = group_column(g, x)
    k(key, T, units, long_name; encoding=Plain()) = column(n("potassium_screen_" * String(key)), T, OnWindows(),
        (K = Val(key); v -> per_window_screen(v, K)); units, long_name, encoding, path="potassium_screen/{window}/$key", content=PotassiumScreenContent())
    return AbstractColumn[
        flag_column(n("potassium_candidate"), v -> field_or_nothing(v.fit, Val(:potassium_candidate)); path="potassium_candidate",
                    long_name="1 where the potassium screen found a candidate line"),
        flag_column(n("potassium_ambiguous"), v -> field_or_nothing(v.fit, Val(:potassium_ambiguous)); path="potassium_ambiguous",
                    long_name="1 where the potassium screen was ambiguous because of spikes"),
        k(:status, UInt8, "1", "potassium screen outcome"; encoding=Enumeration(SCREEN_STATUS_MEANINGS)),
        k(:detected, UInt8, "1", "1 where the line was detected"),
        k(:score, Float32, "1", "detection score"),
        k(:seed_lorentz_hwhm_pm, Float32, "pm", "intrinsic Lorentz half width of the selected template, seeding the fit"),
        k(:clean_core_pixels, Int16, "1", "clean pixels in the line core"),
        k(:triggered_core_pixels, Int16, "1", "SpikeEOF-triggered pixels in the line core"),
        k(:spike_available, UInt8, "1", "1 where SpikeEOF scores were available"),
        k(:template_count, Int16, "1", "line templates tried")]
end

function column_product_columns(g)
    n(x) = group_column(g, x)
    c(key, T, units, long_name) = column(n("column_" * String(key)), T, OnColumns(),
        (K = Val(key); v -> lazymap(id -> field(v.fit.columns[id], K), v.column_ids)); units, long_name, path="columns/{column}/$key")
    return AbstractColumn[
        c(:dry_mole_fraction, Float64, "1", "apparent column-averaged dry-air mole fraction: reference profile x fitted " *
          "scale over dry_air_column (from the meteorological surface pressure); includes light-path effects, so for " *
          "O2 it is an effective photon-path scale times the O2 fraction, not a geophysical XO2"),
        c(:vertical_column, Float64, "molecules cm-2", "retrieved vertical column"),
        c(:sigma, Float32, "1", "uncertainty of the dry-air mole fraction"),
        c(:reference_vertical_column, Float64, "molecules cm-2", "vertical column of the prior profile"),
        c(:dry_air_column, Float64, "molecules cm-2", "dry-air vertical column"),
        c(:vertical_column_sigma, Float32, "molecules cm-2", "uncertainty of the vertical column"),
        column(n("column_averaging_kernel"), Float32, ColumnKernels(),
               v -> lazymap(id -> v.fit.columns[id].averaging_kernel, v.column_ids); units="mole fraction per unit of state j",
               long_name="column averaging kernel", path="columns/{column}/averaging_kernel", content=ColumnAveragingKernelContent(),
               comment="a[c, j] = d dry_mole_fraction_c / d x_j over the retrieved state (not pressure levels): " *
                       "C/NumPy order (sounding, $(dimension(g, COLUMN_PRODUCT_SUFFIX)), $(dimension(g, STATE_TRUE_SUFFIX)))")]
end

function prior_trace_columns(g)
    n(x) = group_column(g, x)
    t(key, T, units, long_name, get=(K = Val(key); v -> lazymap(x -> field(x, K), v.fit.prior_trace)); content=PriorTraceContent()) =
        column(n("prior_" * String(key)), T, OnNonlinear(), get; units, long_name, path="prior_trace/$key", content)
    code(key) = (slot = findfirst(==(key), PRIOR_SOURCE_FIELDS); v -> source_codes(v, slot))
    codes = "codes into the run attribute prior_audit_sources (1-based)"
    return AbstractColumn[
        t(:base_mean, Float64, state_units(g), "prior mean before sequence and scene adjustments"),
        t(:base_sigma, Float64, state_units(g), "prior standard deviation before adjustments"),
        # Bounds stay with the core content: the upper bound of reflector-pressure states depends on the scene.
        t(:lower, Float64, state_units(g), "lower bound in the reported coordinate"; content=CoreContent()),
        t(:upper, Float64, state_units(g), "upper bound in the reported coordinate"; content=CoreContent()),
        t(:previous_frame, Int32, "1", "1-based L1B frame of the previous accepted fit (0: none)"),
        t(:previous_sounding_id, Int64, "1", "sounding ID of the previous accepted fit (0: none)"),
        t(:mean_source, UInt16, "1", "source of the prior mean: $codes", code(:mean_source)),
        t(:sigma_source, UInt16, "1", "source of the prior sigma: $codes", code(:sigma_source)),
        t(:sequence_status, UInt16, "1", "sequence prior status: $codes", code(:sequence_status)),
        t(:initial_source, UInt16, "1", "source of the first guess: $codes", code(:initial_source)),
        t(:warm_started, UInt8, "1", "1 where the first guess came from the previous posterior")]
end

function effective_oxygen_columns(g)
    n(x) = group_column(g, x)
    e(name, get, units, long_name) = column(n(name), Float32, OnWindows(), v -> oxygen(() -> get(v), v); units, long_name, path=name)
    return AbstractColumn[
        e("effective_oxygen_pressure_upper_hpa", v -> per_window(effective_upper, v), "hPa",
          "upper bound of the effective oxygen reflector pressure"),
        e("effective_oxygen_pressure_hpa", v -> per_window(w -> effective_pressure(v, w), v), "hPa",
          "effective oxygen reflector pressure"),
        e("effective_oxygen_excess_pressure_hpa",
          v -> per_window(w -> max(0, effective_pressure(v, w) - w.surface_pressure_hpa), v), "hPa",
          "max(0, effective oxygen pressure - meteorological surface pressure): the effective oxygen pressure in " *
          "excess of the surface pressure"),
        column(n("effective_oxygen_surface_emission_path"), UInt8, OnWindows(), v -> oxygen(() -> physical_emission(v), v);
               units="1", long_name="1 where the window used the physical (meteorological) surface emission path",
               path="effective_oxygen_surface_emission_path", flag_values=UInt8[0, 1], flag_meanings="none physical_met")]
end

#### Sounding-level columns

"""A derived product of the sounding's first measurement column (columnar products hold one)."""
first_measurement(x::AbstractVector, key) = isempty(x) ? nothing : field(first(x), key)
first_measurement(::Nothing, key) = nothing
first_measurement(x::AbstractVector) = isempty(x) ? nothing : first(x)
first_measurement(::Nothing) = nothing

"""Identifier columns (always present for a written row: no fill attribute)."""
sounding_columns_identifiers() = AbstractColumn[
    column("sounding_id", Int64, Scalar(), v -> v.scene.sounding_id; units="1", long_name="L1B sounding ID",
           content=IdentifierContent(), marking=RetrievalIO.UnmarkedFill()),
    column("frame", Int32, Scalar(), v -> v.scene.frame; units="1", long_name="1-based L1B frame index (0: not native)",
           content=IdentifierContent(), marking=RetrievalIO.UnmarkedFill()),
    column("footprint", Int8, Scalar(), v -> v.scene.footprint; units="1", long_name="1-based L1B footprint (0: not native)",
           content=IdentifierContent(), marking=RetrievalIO.UnmarkedFill())]

"""Per group, whether the sounding has a fit of it: set for every written row (0 for rejected scenes)."""
fit_present_columns(groups) = AbstractColumn[
    flag_column(group_column(g, "fit_present"), (windows = g.windows; v -> has_fit(v, windows)); path="",
                long_name="1 where this row has a fit of group $(g.name), 0 where not") for g in groups]
"""Whether any group result satisfies `f` (unrolled over a tuple of differently typed group results)."""
any_result(f, results::Tuple) = any(map(f, results))
any_result(f, results) = any(f, results)
has_fit(v, windows) = any_result(r -> r.windows == windows && !isempty(r.fits), v.results)
screened(v) = any_result(r -> any(f -> hasproperty(f, :potassium_screen), r.fits), v.results)
any_screened_fit(v, key) = any_result(r -> any(f -> screened_flag(field_or_nothing(f, key)), r.fits), v.results)
screened_flag(::Nothing) = false
screened_flag(x) = Bool(x)

"""Columns of a run's residual screen: none without a screen."""
screen_columns(::NoEmissionScreen) = AbstractColumn[]
screen_columns(::PotassiumResidualScreen) = quick_potassium_columns()

function quick_potassium_columns()
    get_value(key) = let field = Val(key)
        v -> window_value(v.products.potassium,field)
    end
    value(key, T, units, name) =
        column("potassium_quick_$key", T, Scalar(), get_value(key); units, long_name=name, path="potassium_quick/$key")
    return AbstractColumn[
        flag_column("detect_potassium_emission", v -> quick_potassium_flag(v.products.potassium);
                    path="potassium_quick/detected", long_name="1 where the quick K I D1 screen found a weak or strong emission candidate"),
        column("potassium_quick_status", UInt8, Scalar(), get_value(:status); units="1",
               long_name="quick K I D1 emission screen outcome", path="potassium_quick/status",
               encoding=Enumeration(map(status_label, POTASSIUM_SCREEN_STATUSES))),
        value(:snr, Float32, "1", "signed potassium matched-filter score (area divided by local formal uncertainty)"),
        value(:area, Float32, "fit radiance units nm", "signed apparent area of the K I D1 emission template"),
        value(:area_sigma, Float32, "fit radiance units nm", "formal uncertainty of the K I D1 emission area"),
        value(:lorentz_hwhm_pm, Float32, "pm", "intrinsic Lorentz half-width of the selected K I D1 template"),
        value(:core_pixels, Int16, "1", "usable detector channels in the K I D1 line core")]
end

function sounding_columns(recipe, fields=NoL1BFields(); emission_screen=NoEmissionScreen())
    cols = sounding_columns_identifiers()
    append!(cols, AbstractColumn[
        column("quality_flag", UInt64, Scalar(), v -> v.scene.quality_flag; units="1",
               long_name="L1B sounding quality flag bit mask (SoundingGeometry/sounding_qual_flag)",
               quality_flag_attributes(fields)...),
        column("status", UInt8, Scalar(), v -> v.scene.status; units="1", encoding=Enumeration(SCENE_STATUS_MEANINGS),
               long_name="scene status: ready, or why the sounding was not fitted"),
        flag_column("is_fire", v -> v.scene.is_fire; long_name="1 where the sounding is labelled as a fire")])
    append!(cols, screen_columns(emission_screen))
    if !isempty(recipe.detection)
        append!(cols, AbstractColumn[
            flag_column("potassium_candidate", v -> screened(v) ? any_screened_fit(v, Val(:potassium_candidate)) : nothing;
                        long_name="1 where any fit of the sounding has a potassium candidate"),
            flag_column("potassium_ambiguous", v -> screened(v) ? any_screened_fit(v, Val(:potassium_ambiguous)) : nothing;
                        long_name="1 where any fit's potassium screen was ambiguous")])
    end
    status, operand = Enumeration(RATIO_STATUS_MEANINGS), operand_enumeration()
    for (i, r) in enumerate(recipe.column_ratios)
        check_id(r.id, "column ratio ID")
        n = x -> join((COLUMN_RATIO_PREFIX, r.id, x), COLUMNAR_NAME_SEPARATOR)
        p = x -> "$COLUMN_RATIO_PREFIX/$(r.id)/$x"
        get_r = key -> (K = Val(key); v -> first_measurement(v.products.ratios[i], K))
        append!(cols, AbstractColumn[
            column(n("value"), Float64, Scalar(), get_r(:value); units="1", long_name="column ratio $(r.id)", path=p("value")),
            column(n("sigma"), Float32, Scalar(), get_r(:sigma); units="1", path=p("sigma"),
                   long_name="formal posterior 1-sigma of the ratio (joint covariance within one fit; separate fits as independent)"),
            column(n("status"), UInt8, Scalar(), get_r(:status); units="1", encoding=status, long_name="ratio outcome", path=p("status")),
            column(n("numerator_column"), Float64, Scalar(), get_r(:numerator_column); units="molecules cm-2",
                   long_name="numerator vertical column", path=p("numerator_column")),
            column(n("denominator_column"), Float64, Scalar(), get_r(:denominator_column); units="molecules cm-2",
                   long_name="denominator vertical column", path=p("denominator_column")),
            column(n("numerator_status"), UInt8, Scalar(), get_r(:numerator_status); units="1", encoding=operand,
                   long_name="numerator fit status", path=p("numerator_status")),
            column(n("denominator_status"), UInt8, Scalar(), get_r(:denominator_status); units="1", encoding=operand,
                   long_name="denominator fit status", path=p("denominator_status")),
            flag_column(n("numerator_accepted"), get_r(:numerator_accepted); long_name="numerator fit accepted",
                        path=p("numerator_accepted")),
            flag_column(n("denominator_accepted"), get_r(:denominator_accepted); long_name="denominator fit accepted",
                        path=p("denominator_accepted"))])
    end
    if !isnothing(recipe.cloud_screen)
        c = x -> join((CLOUD_SCREEN_PREFIX, x), COLUMNAR_NAME_SEPARATOR)
        append!(cols, AbstractColumn[
            column(c("category"), UInt8, Scalar(), v -> first_measurement(v.products.cloud); units="1",
                   path="$CLOUD_SCREEN_PREFIX/category", encoding=CloudClasses(),
                   long_name="IDP cloud class, one meaning per code (flag_meanings)",
                   comment="idp_category_values gives the HDF5 cloud_screen/category of each code, where -2 is both " *
                           "on_category_threshold and solar_zenith_limit; idp_category_3 is the clearest"),
            column(c("status"), UInt8, Scalar(), v -> first_measurement(v.products.cloud, Val(:status)); units="1", encoding=Enumeration(CLOUD_STATUS_MEANINGS),
                   long_name="IDP cloud-screen outcome", path="$CLOUD_SCREEN_PREFIX/status")])
    end
    return cols
end
