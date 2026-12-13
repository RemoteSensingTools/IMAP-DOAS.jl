# `inspect`: a readable listing of a recipe or run (windows, states, priors, linear
# terms and fit groups).

"""Print the same window groups and state order used by the retrieval."""
function inspect(io::IO,r::Recipe)
    println(io,"IMAP-DOAS    ",nameof(typeof(r.algorithm)),"    max_iter=",r.algorithm.max_iter,"    tolerance=",r.algorithm.tol)
    println(io, "Solar source: ", solar_source_name(r.solar))
    println(io, "Radiative transfer: ", transport_name(r.radiative_transfer))
    method = nonlinear_jacobian(r)
    reason = finite_difference_reason(r)
    println(io, "Nonlinear Jacobian: ", jacobian_name(method),
            method === r.nonlinear_jacobian ? "" : " (requested $(jacobian_name(r.nonlinear_jacobian)); $reason)")
    println(io, "Spectral interpolation: ", interpolation_name(r.spectral_interpolant))
    println(io, "ABSCO interpolation: ", absco_interpolation_name(r.absco_interpolation))
    println(io, "Fit acceptance: ", acceptance_description(r.acceptance))
    for ids in connected_windows(r.windows)
        ws = Tuple(r.windows[k] for k in ids)
        println(io,"Fit ",join([w.id for w in ws]," + "))
        for w in ws
            println(io,"  ",w.id,"   ",w.range_nm," nm   report ",w.reference_nm," nm")
            println(io,"    ",path_description(w.path)," → ",nameof(typeof(w.instrument))," → ",fit_space_name(w.fit_space)," likelihood")
            println(io,"    Continuum  ",nameof(typeof(w.polynomial.basis))," degree ",w.degree," ",placement_description(w.continuum))
            println(io,"    Emission  ",emission_description(w.emission))
            isnothing(w.sif_shape) || println(io,"    SIF shape  ",nameof(typeof(w.sif_shape))," at ",w.reference_nm," nm")
            for o in w.detector_offsets
                println(io,"    Detector offset  ",o.id,"  ",nameof(typeof(o.shape))," after ILS")
            end
            for gas in w.fixed_gases
                println(io,"    Fixed absorption  ",gas,"  ",nameof(typeof(get(r.spectroscopy,gas,PreparedDepth()))))
            end
        end
        for w in ws
            isnothing(w.potassium) && continue
            mode = !w.potassium.fire_only ? "all soundings" :
                   haskey(r.detection,w.id) ? "spectral candidates and confirmed fires" : "confirmed fires"
            println(io,"    K I D1 ",w.potassium.center_nm," nm (",mode,")")
        end
        function fit_layout(fire)
            layout(map(ws) do w
                active = scene_window(w,fire)
                states = filter(s->emission_state_enabled(s,active.emission,!isnothing(active.potassium)),window_states(r,w))
                (;window=active,states)
            end)
        end
        linear,states = fit_layout(false)
        println(io,"  Linear: ",join(linear,", "))
        fire_linear,_ = fit_layout(true)
        fire_linear == linear || println(io,"  Confirmed fire linear: ",join(fire_linear,", "))
        if any(w->haskey(r.detection,w.id),ws)
            println(io,"  D1 screen: fit line area and intrinsic FWHM on spectral candidates and catalog fires")
        end
        ordered = Tuple(unique(s->s.id,[s for w in ws for s in window_states(r,w)]))
        for s in ordered
            println(io,"  ",s.id,"  ",state_description(s),"  prior ",prior_description(s.prior)," ",s.unit,"  sequence ",sequence_description(s.sequence),
                    "   bounds ",(s.lower,s.upper),first_guess_description(s.first_guess),
                    "   windows ",join([w.id for w in ws if s.id in w.states],", "))
        end
        modes = filter(s->s.kind isa ProfileMode,ordered)
        for basis in unique(s.kind.basis for s in modes)
            active = filter(s->s.kind.basis===basis,modes)
            println(io,"  Fractional VMR loadings by pressure (hPa)  ",join((s.id for s in active),", "))
            for k in axes(basis.vectors,1)
                println(io,"    (",basis.pressure_edges_hpa[k],", ",basis.pressure_edges_hpa[k+1],"]   ",
                        join((round(basis.vectors[k,s.kind.index];sigdigits=5) for s in active),"   "))
            end
        end
        for s in ordered
            p = s.prior
            if p isa ProfileMarginal && p.index == 1
                println(io,"  Prior covariance  ",join(p.ids,", "),"  (fitted coordinates)")
                show(io,MIME"text/plain"(),p.block.covariance)
                println(io)
            end
        end
    end
    for c in r.column_ratios
        println(io,"Column ratio  ",c.id,"  ",c.species,"  ",c.numerator," / ",something(c.denominator,"reference column"))
    end
    if !isnothing(r.cloud_screen)
        c = r.cloud_screen
        println(io,"Cloud screen  OCO IDP v42_4 using ",join((c.oxygen_ratio,c.co2_ratio,c.water_ratio),", "))
    end
    nothing
end
path_description(::ReflectedSun) = "reflected sunlight (incident + viewing paths)"
path_description(::DirectSun) = "direct sunlight (one atmospheric path)"
placement_description(::BeforeILS) = "before ILS"
placement_description(::AfterILS) = "after ILS"
emission_description(::NoEmission) = "none"
emission_description(::ApparentSIF) = "apparent SIF at sensor"
emission_description(::SurfaceSIF) = "surface SIF, transmitted on viewing path"
state_description(s) = state_description(s.kind,s)
state_description(k::StateKind,s) = string(nameof(typeof(k)))
state_description(k::ProfileMode,s) = "$(s.species) fractional VMR mode $(k.index) of $(size(k.basis.vectors,2)) across $(size(k.basis.vectors,1)) pressure intervals"
state_description(k::ArchivedOCOSubcolumn,s) = "$(s.species) OCO subcolumn multiplier, inclusive pressure fractions $(k.fractions)"
function state_description(k::Union{GasScale,GasLogScale},s)
    lo,hi = s.pressure_hpa
    column = (lo,hi)==(0.,Inf) ? "whole column" : "($lo, $hi] hPa"
    return "$(s.species) $(nameof(typeof(k)))  $column"
end
state_description(k::WavelengthCalibration,s) = "detector wavelength correction, order $(k.order)"
state_description(::Shift,s) = "common detector wavelength shift"
state_description(::SolarStretch,s) = "solar wavelength multiplier"
state_description(::ResidualSolarVelocity,s) = "residual solar LOS velocity, positive recession"
state_description(::ResidualAtmosphericVelocity,s) = "residual atmospheric LOS velocity of the gas absorption, positive recession"
Base.show(io::IO,::MIME"text/plain",r::Recipe) = inspect(io,r)
inspect(r::Recipe) = inspect(stdout,r)
