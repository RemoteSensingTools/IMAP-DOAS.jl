# Idealized detector-space screen. See docs/red-window-study.md for assumptions and inputs.
using DelimitedFiles: readdlm
using HDF5: h5open
using LinearAlgebra: norm
using Printf: @printf
using SparseArrays: sparse
using Statistics: median

"Linearly interpolate inside a tabulated spectrum with strictly increasing wavelengths."
function interp(x, y, q)
    first(x) <= q <= last(x) || throw(DomainError(q, "wavelength outside table"))
    i = clamp(searchsortedlast(x, q), 1, length(x) - 1)
    return y[i] + (q - x[i]) / (x[i + 1] - x[i]) * (y[i + 1] - y[i])
end

"Build a normalized flat-surface spectrum and derivatives on a common grid (nm)."
function templates(solar_file, oxygen_file, water_file)
    solar_wave, solar = h5open(solar_file) do h
        Float64.(read(h["wavelength_nm"])), Float64.(read(h["transmission"]))
    end
    oxygen = readdlm(oxygen_file, ',', Float64; skipstart=1)
    water = readdlm(water_file, ',', Float64; skipstart=1)
    start = maximum((first(solar_wave), oxygen[1, 1], water[1, 1]))
    stop = minimum((last(solar_wave), oxygen[end, 1], water[end, 1]))
    λ = start:0.0005:stop
    sunlight = interp.(Ref(solar_wave), Ref(solar), λ)
    # Slant molecules/cm². Gas derivatives are with respect to fractional column changes.
    τo = 1.0e25 .* interp.(Ref(oxygen[:, 1]), Ref(oxygen[:, end]), λ)
    τw = 1.0e23 .* interp.(Ref(water[:, 1]), Ref(water[:, end]), λ)
    reflected = sunlight .* exp.(-τo .- τw)
    shift = similar(reflected)
    shift[2:end-1] .= (reflected[3:end] .- reflected[1:end-2]) ./ (2step(λ))
    shift[1], shift[end] = shift[2], shift[end-1]
    return λ, hcat(reflected, -reflected .* τo, -reflected .* τw, shift, sunlight,
                   sunlight .* exp.(-τw), sunlight .* exp.(-τo))
end

function oxygen_channels(header, fp)
    coef = Float64.(header["dispersion_coef_samp"][:, fp, 1])
    flags = header["bad_sample_list"][:, fp, 1]
    centers = [1000 * evalpoly(pixel, Tuple(coef)) for pixel in eachindex(flags)]
    return centers, flags
end

"Normalized ILS quadrature on a uniform wavelength grid, with native pixel indices."
function red_response(h, fp, λ; mask_values=(0,))
    header = h["InstrumentHeader"]
    centers, flags = oxygen_channels(header, fp)
    rows = findall(i -> flags[i] in mask_values && centers[i] >= 770.9, eachindex(centers))
    delta = header["ils_delta_lambda"][:, :, fp, 1]
    ils = header["ils_relative_response"][:, :, fp, 1]
    pixels, row, col, weight = Int[], Int[], Int[], Float64[]
    for pixel in rows
        knots = centers[pixel] .+ 1000 .* Float64.(delta[:, pixel])
        first(λ) <= first(knots) < last(knots) <= last(λ) || continue
        response = Float64.(ils[:, pixel])
        r = searchsortedfirst(λ, first(knots)):searchsortedlast(λ, last(knots))
        weights = interp.(Ref(knots), Ref(response), view(λ, r))
        push!(pixels, pixel)
        append!(row, fill(length(pixels), length(r)))
        append!(col, r)
        append!(weight, weights ./ sum(weights))
    end
    isempty(pixels) && error("no selected red-edge channels with full spectral support")
    return (; pixels, wave=centers[pixels], flags=flags[pixels],
            response=sparse(row, col, weight, length(pixels), length(λ)))
end

function convolved_channels(h, fp, λ, spectra; mask_values=(0,))
    d = red_response(h, fp, λ; mask_values)
    return (; d.wave, d.flags, values=d.response * spectra)
end

function detector(h, fp, λ, spectra)
    projected = convolved_channels(h, fp, λ, spectra)
    wave, channels = projected.wave, projected.values
    solar = channels[:, 5]
    # A resolved solar minimum has two shoulders at least 1% higher within ±0.06 nm.
    lines = filter(2:length(wave)-1) do i
        left = searchsortedfirst(wave, wave[i] - 0.06):i-1
        right = i+1:searchsortedlast(wave, wave[i] + 0.06)
        !isempty(left) && !isempty(right) && solar[i-1] > solar[i] < solar[i+1] &&
            solar[i] <= 0.99 * min(maximum(solar[left]), maximum(solar[right]))
    end
    return (; wave, values=channels, lines)
end

"Expected SIF standard deviation per unit detector noise, with and without free gases."
function score(d, lo, hi)
    keep = findall(x -> lo <= x <= hi, d.wave)
    length(keep) >= 12 || return nothing
    x = (d.wave[keep] .- (hi + lo) / 2) ./ ((hi - lo) / 2)
    reflected, oxygen, water, shift = eachcol(d.values[keep, 1:4])
    fixed = hcat(reflected, reflected .* x, reflected .* x.^2, shift)
    free = hcat(fixed, oxygen, water)
    sif = ones(length(x))
    σ(A) = inv(norm(sif - A * (A \ sif)))
    centers = filter(i -> lo <= d.wave[i] <= hi, d.lines)
    # At each solar minimum, measure attenuation relative to the spectrum omitting one gas.
    nblends(col) = count(i -> d.values[i, 1] <= 0.998 * d.values[i, col], centers)
    return (; sigma=σ(free), inflation=σ(free) / σ(fixed), solar=length(centers),
            oxygen=nblends(6), water=nblends(7))
end

function main(args)
    length(args) >= 4 || error("expected one or more native L1Bs, then solar HDF5, O₂ CSV and H₂O CSV")
    λ, spectra = templates(args[end-2:end]...)
    footprints = mapreduce(vcat, args[1:end-3]) do path
        h5open(path) do h
            [detector(h, fp, λ, spectra) for fp in axes(h["InstrumentHeader/bad_sample_list"], 2)]
        end
    end
    red_limit = minimum(last(d.wave) for d in footprints)
    blue_limit = maximum(first(d.wave) for d in footprints)
    println("width_nm,lo_nm,hi_nm,median_sigma_per_unit_noise,worst_sigma_per_unit_noise,median_gas_inflation,median_solar_lines,median_o2_blends,median_h2o_blends")
    for width in (0.30, 0.50, 0.65), lo in 771.00:0.02:(red_limit - width)
        lo >= blue_limit || continue
        fits = [score(d, lo, lo + width) for d in footprints]
        any(isnothing, fits) && continue
        σ = getproperty.(fits, :sigma)
        metric(key) = median(getproperty.(fits, key))
        @printf("%.2f,%.2f,%.2f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f\n", width, lo, lo + width,
                median(σ), maximum(σ), metric(:inflation), metric(:solar), metric(:oxygen), metric(:water))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
