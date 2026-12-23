using Test, IMAPDOAS
using SparseArrays: sparse

function quick_potassium_fixture(::Type{T}) where T
    ref = 770.0
    fine = collect(-0.4:0.002:0.4)
    detector = collect(-0.328:0.017:0.352)
    response = [abs(λ-d) <= 0.072 ? exp(-((λ-d-0.003)/0.020)^2) : 0.0 for d in detector, λ in fine]
    response ./= sum(response;dims=2)
    matrix = sparse(T.(response))
    R = IMAPDOAS.CachedNativeResponse(matrix,matrix)

    window = Window(:red;range_nm=(769.66,770.36),instrument=IMAPDOAS.PreparedResponse())
    shift = State(:shift,Shift())
    stretch = State(:calibration,IMAPDOAS.WavelengthCalibration(1);lower=-20.0,upper=20.0)
    half = (window.range_nm[2]-window.range_nm[1])/2
    # Independently integrate a Voigt profile with nonzero terrestrial Doppler,
    # a fitted shift and wavelength-dependent detector calibration.
    gauss_nodes = collect(-0.01:0.0002:0.01)
    gauss_weights = exp.(-log(2).*(gauss_nodes ./ 0.002).^2)
    gauss_weights ./= sum(gauss_weights)
    telluric = 1.000024
    cauchy(delta) = 0.015/(π*(delta^2+0.015^2))
    profile = map(fine) do λ
        distance = (ref+λ+0.011+0.009*λ/half)/telluric-770.108
        sum(weight*cauchy(distance-x) for (weight,x) in zip(gauss_weights,gauss_nodes))
    end
    signature = response*profile
    baseline = T.(0.00002 .+ 0.0003 .* detector)
    noise = T.(reshape(6e-5 .* (1 .+ 0.3 .* abs.(sin.(detector .* 90))),:,1))
    w = (;window,states=(shift,stretch),center_nm=ref,λ=T.(fine),detector_offset_nm=T.(detector),response=R,
          flag=zeros(Int,length(detector)),spike=nothing,noise,
          telluric_doppler_factor=T[telluric],telluric_offset_nm=T[ref*(1-telluric)])

    # Include rows of a different group member ahead of red, and give the fit
    # a separate likelihood residual that cannot be used as radiance data.
    other_pixels = 3
    rows = other_pixels .+ (1:length(detector))
    solver_status = IMAPDOAS.OE.BatchConverged
    fit = (;accepted=true,solver_status,newton_decrement=0.0,potassium_products=Dict(),
           names=["red.P0","shift","calibration"],
           product_state=[0.5,11.,9.],mask=trues(other_pixels+length(detector)),
           residual=[zeros(T,other_pixels);baseline],fit_residual=fill(T(NaN),other_pixels+length(detector)))
    return (;w,fit,rows,signature)
end

@testset "Quick potassium on calibrated detector residuals" begin
    for terms in ([0.04],[0.04,0.20],[0.04,0.20,-0.07])
        center = IMAPDOAS.quick_potassium_center(0.10,terms,0.5,-0.5,0.5)
        @test center+evalpoly(center/0.5,terms) ≈ 0.10 atol=3e-10
    end
    for T in (Float32,Float64)
        (;w,fit,rows,signature) = quick_potassium_fixture(T)
        @test IMAPDOAS.quick_potassium_covers(w)
        direct = (;w...,window=Window(:sun;range_nm=w.window.range_nm,path=DirectSun()))
        @test !IMAPDOAS.quick_potassium_covers(direct)
        @test IMAPDOAS.detect_potassium_emission(direct,fit,rows,1).status isa IMAPDOAS.PotassiumInsufficientData
        @test !IMAPDOAS.quick_potassium_covers((;w...,detector_offset_nm=w.detector_offset_nm .+ T(1)))
        cache = IMAPDOAS.QuickPotassiumCache()
        absent = @inferred IMAPDOAS.detect_potassium_emission(w,fit,rows,1;cache)
        @test absent.status isa IMAPDOAS.PotassiumNotDetected
        @test abs(absent.snr) < 1e-5

        area = 0.0001
        positive = (;fit...,residual=copy(fit.residual))
        positive.residual[rows] .+= T.(area .* signature)
        found = @inferred IMAPDOAS.detect_potassium_emission(w,positive,rows,1;cache)
        exact = IMAPDOAS.detect_potassium_emission(w,positive,rows,1)
        @test found.status === exact.status && found.area ≈ exact.area && found.snr ≈ exact.snr
        @test length(cache) == 1
        @test found.status isa IMAPDOAS.PotassiumCandidate && IMAPDOAS.emission_flag(found.status)
        @test found.area ≈ area rtol=1e-4
        @test found.lorentz_hwhm_pm == 15.0
        @test found.snr > 5
        @test found.core_pixels >= 2

        weak = (;fit...,residual=copy(fit.residual))
        weak.residual[rows] .+= T.(3.1 .* found.area_sigma .* signature)
        tentative = IMAPDOAS.detect_potassium_emission(w,weak,rows,1;cache)
        @test tentative.status isa IMAPDOAS.PotassiumWeakCandidate && IMAPDOAS.emission_flag(tentative.status)
        @test tentative.snr ≈ 3.1 rtol=1e-4

        # Where the residual scatters more than the noise, the scatter sets the uncertainty: noise that is
        # too small by a factor of ten claims no more significance.
        scattered = (;positive...,residual=copy(positive.residual))
        scattered.residual[rows] .+= 2 .* vec(w.noise) .* (-1) .^ eachindex(rows)
        understated = (;w...,noise=w.noise ./ 10)
        @test IMAPDOAS.detect_potassium_emission(understated,scattered,rows,1).snr ≈
              IMAPDOAS.detect_potassium_emission(w,scattered,rows,1).snr rtol=1e-5

        negative = (;fit...,residual=copy(fit.residual))
        negative.residual[rows] .-= T.(area .* signature)
        absorption = IMAPDOAS.detect_potassium_emission(w,negative,rows,1;cache)
        @test absorption.status isa IMAPDOAS.PotassiumNotDetected
        @test absorption.area ≈ -area rtol=1e-4
        @test absorption.snr < -5

        spike = (;fit...,residual=copy(fit.residual))
        peak = argmax(signature)
        spike.residual[rows[peak]] += 0.01
        lone = IMAPDOAS.detect_potassium_emission(w,spike,rows,1;cache,parameters=potassium_screen_parameters(Dict("min_snr"=>2.5)))
        @test lone.snr > 2.5 && lone.status isa IMAPDOAS.PotassiumNotDetected

        masked = (;positive...,mask=copy(positive.mask))
        core = findall(>=(maximum(signature)/8),signature)
        masked.mask[rows[core]] .= false
        @test IMAPDOAS.detect_potassium_emission(w,masked,rows,1;cache).status isa IMAPDOAS.PotassiumInsufficientData
        flagged = (;w...,flag=copy(w.flag))
        flagged.flag[core] .= 1
        @test IMAPDOAS.detect_potassium_emission(flagged,positive,rows,1;cache).status isa IMAPDOAS.PotassiumInsufficientData
        spike_flags = falses(length(signature),1)
        spike_flags[core,1] .= true
        spiked = (;w...,spike=(;triggered=spike_flags,usable=trues(size(spike_flags))))
        @test IMAPDOAS.detect_potassium_emission(spiked,positive,rows,1;cache).status isa IMAPDOAS.PotassiumInsufficientData

        chi2_rejected = (;positive...,accepted=false)
        @test IMAPDOAS.detect_potassium_emission(w,chi2_rejected,rows,1).status isa IMAPDOAS.PotassiumCandidate
        refused = (;fit...,accepted=false,solver_status=IMAPDOAS.OE.BatchIterationLimit)
        modeled_line = (;fit...,potassium_products=Dict("red"=>nothing))
        @test IMAPDOAS.detect_potassium_emission(w,refused,rows,1).status isa IMAPDOAS.PotassiumInsufficientData
        @test IMAPDOAS.detect_potassium_emission(w,modeled_line,rows,1).status isa IMAPDOAS.PotassiumInsufficientData
    end
end

@testset "Quick potassium parameters and typed outcomes" begin
    I = IMAPDOAS
    p = I.DEFAULT_POTASSIUM_SCREEN_PARAMETERS
    # The shipped defaults are the values the screen was introduced with.
    @test p.center_nm == 770.108 && p.gaussian_hwhm_nm == 0.002
    @test p.lorentz_hwhm_pm == [7.5,15.0,30.0,45.0]
    # One width bank in pm: the templates' nm widths, and the fitted detection's default.
    @test p.lorentz_hwhm_pm .* I.NANOMETERS_PER_PICOMETER == [0.0075,0.015,0.030,0.045]
    # The one pm-to-nm conversion: the same bits as dividing the bank by 1000, in the requested precision.
    @test I.pm_to_nm.(p.lorentz_hwhm_pm) == p.lorentz_hwhm_pm ./ 1000
    @test I.pm_to_nm(7.5f0,Float32) isa Float32 && I.pm_to_nm(7.5f0) === 7.5f0*0.001
    @test PotassiumDetection().lorentz_hwhm_pm == p.lorentz_hwhm_pm
    @test (PotassiumDetection().min_snr,PotassiumDetection().min_core_pixels) == (3.0,2)
    @test (p.half_window_nm,p.flank_fraction,p.core_sensitivity_fraction) == (0.22,0.5,0.25)
    @test (p.min_flank_pixels,p.min_detector_pixels,p.min_core_pixels) == (2,7,2)
    @test (p.min_snr,p.min_leave_one_out_snr,p.weak_min_snr,p.weak_min_leave_one_out_snr) == (5.0,2.0,2.5,1.5)
    @test PotassiumResidualScreen().parameters === p
    @test fieldcount(PotassiumScreenParameters) == length(I.POTASSIUM_SCREEN_DEFAULT_TABLE)
    @test all(isconcretetype,fieldtypes(PotassiumScreenParameters))

    stricter = potassium_screen_parameters(Dict("min_snr"=>6,"lorentz_hwhm_pm"=>[10.0]))
    @test stricter.min_snr === 6.0 && stricter.lorentz_hwhm_pm == [10.0] && stricter.weak_min_snr == p.weak_min_snr
    @test_throws "unknown" potassium_screen_parameters(Dict("minimum_snr"=>6))
    for bad in (Dict("min_snr"=>-1),Dict("min_snr"=>true),Dict("min_snr"=>"5"),Dict("min_snr"=>Inf),
                Dict("min_core_pixels"=>0),Dict("min_core_pixels"=>2.5),Dict("flank_fraction"=>1.5),
                Dict("lorentz_hwhm_pm"=>Float64[]),Dict("lorentz_hwhm_pm"=>[10.0,10.0]),Dict("lorentz_hwhm_pm"=>10.0),
                Dict("lorentz_hwhm_nm"=>[0.01]),
                Dict("weak_min_snr"=>7.0),Dict("weak_min_leave_one_out_snr"=>3.0),
                Dict("min_detector_pixels"=>6),Dict("min_flank_pixels"=>3),Dict("min_core_pixels"=>3))
        @test_throws ArgumentError potassium_screen_parameters(bad)
    end
    # Fewer detector pixels than two flanks, the core and one residual degree of freedom.
    @test_throws "min_detector_pixels must be at least 7" potassium_screen_parameters(Dict("min_detector_pixels"=>6))
    @test potassium_screen_parameters(Dict("min_flank_pixels"=>3,"min_detector_pixels"=>9)).min_flank_pixels == 3
    # Parameters and screens compare and hash by value.
    same = potassium_screen_parameters(Dict("min_snr"=>6,"lorentz_hwhm_pm"=>[10]))
    @test same !== stricter && same == stricter && hash(same) == hash(stricter) && same != p
    @test PotassiumResidualScreen(same) == PotassiumResidualScreen(stricter) && PotassiumResidualScreen(same) != PotassiumResidualScreen()
    @test hash(PotassiumResidualScreen(same)) == hash(PotassiumResidualScreen(stricter))

    # A run whose windows do not hold the line cannot be screened.
    far = RetrievalModel((Window(:co2;range_nm=(1612.,1614.)),))
    @test_throws "contains the K I line at 770.108 nm; the windows are co2" Run(far;scene="scene.h5",output="out.nc",emission_screen=PotassiumResidualScreen())

    # One label and one product code per status, in code order; flags and ranks by dispatch.
    @test map(I.status_label,I.POTASSIUM_SCREEN_STATUSES) == ("insufficient_data","not_detected","weak_candidate","candidate")
    @test map(I.emission_flag,I.POTASSIUM_SCREEN_STATUSES) == (nothing,false,true,true)
    @test map(I.status_rank,I.POTASSIUM_SCREEN_STATUSES) == (0,1,2,3)
    codes = I.Enumeration(map(I.status_label,I.POTASSIUM_SCREEN_STATUSES))
    @test [I.encode(codes,UInt8,s) for s in I.POTASSIUM_SCREEN_STATUSES] == 0x00:0x03
    @test I.quick_potassium_flag(nothing) === nothing
    @test I.quick_potassium_flag(I.quick_potassium_insufficient()) === nothing

    # Without a screen a run evaluates nothing and declares no columns.
    @test I.screen_cache(NoEmissionScreen()) === nothing
    @test I.screen_product(NoEmissionScreen(),nothing,nothing,nothing,nothing) === nothing
    @test isempty(I.screen_columns(NoEmissionScreen())) && length(I.screen_columns(PotassiumResidualScreen())) == 7
    @test I.screen_cache(PotassiumResidualScreen()) isa I.QuickPotassiumCache
    attributes = Dict{String,Any}()
    I.screen_provenance!(attributes,NoEmissionScreen())
    @test isempty(attributes)
    I.screen_provenance!(attributes,PotassiumResidualScreen(stricter))
    @test attributes["potassium_quick_min_snr"] == 6.0 && attributes["potassium_quick_lorentz_hwhm_pm"] == [10.0]
    @test count(startswith("potassium_quick_"),keys(attributes)) == fieldcount(PotassiumScreenParameters)+1

    # A threshold from the run parameters decides the status.
    (;w,fit,rows,signature) = quick_potassium_fixture(Float64)
    positive = (;fit...,residual=copy(fit.residual))
    positive.residual[rows] .+= 0.0001 .* signature
    found = I.detect_potassium_emission(w,positive,rows,1)
    @test found.status isa I.PotassiumCandidate
    demanding = potassium_screen_parameters(Dict("min_snr"=>found.snr+1))
    @test I.detect_potassium_emission(w,positive,rows,1;parameters=demanding).status isa I.PotassiumWeakCandidate
    @test I.detect_potassium_emission(w,positive,rows,1;parameters=potassium_screen_parameters(Dict("min_detector_pixels"=>length(w.detector_offset_nm)+1))).status isa
          I.PotassiumInsufficientData
end

@testset "Native quick potassium template interpolation" begin
    for T in (Float32,Float64)
        (;w,fit,rows) = quick_potassium_fixture(T)
        w = (;w...,states=(first(w.states),))
        cache = IMAPDOAS.QuickPotassiumCache()
        for factor in (1-4.9e-5,1.0,1+4.9e-5), (shift,width_pm) in zip((-32.65,-21.25,-8.73,0.23,35.13),
                                                                         (7.5,15.0,30.0,45.0,15.0))
            width = width_pm*IMAPDOAS.NANOMETERS_PER_PICOMETER
            shifted = (;w...,telluric_doppler_factor=T[factor],telluric_offset_nm=T[w.center_nm*(1-factor)])
            result = (;fit...,product_state=[0.5,shift,0.0],residual=copy(fit.residual))
            center = (770.108-w.center_nm)*shifted.telluric_doppler_factor[1]-shifted.telluric_offset_nm[1]-shift/1000
            profile = IMAPDOAS.potassium_profile.((Float64.(w.λ) .- center)./shifted.telluric_doppler_factor[1],0.002,width)
            result.residual[rows] .+= T.(0.0001 .* (w.response.matrix*profile))
            cached = IMAPDOAS.detect_potassium_emission(shifted,result,rows,1;cache)
            exact = IMAPDOAS.detect_potassium_emission(shifted,result,rows,1)
            @test cached.status === exact.status === IMAPDOAS.PotassiumCandidate()
            @test cached.lorentz_hwhm_pm == exact.lorentz_hwhm_pm == width_pm
            @test cached.core_pixels == exact.core_pixels
            @test cached.area ≈ exact.area rtol=4e-4
            @test cached.snr ≈ exact.snr rtol=4e-4
        end
        @test !isempty(only(values(cache)).profiles)

        factor = 1+7.5e-5
        unusual = (;w...,telluric_doppler_factor=T[factor],telluric_offset_nm=T[w.center_nm*(1-factor)])
        positive = (;fit...,residual=copy(fit.residual))
        center = (770.108-w.center_nm)*unusual.telluric_doppler_factor[1]-unusual.telluric_offset_nm[1]-0.011
        profile = IMAPDOAS.potassium_profile.((Float64.(w.λ) .- center)./unusual.telluric_doppler_factor[1],0.002,0.015)
        positive.residual[rows] .+= T.(0.0001 .* (w.response.matrix*profile))
        fallback_cache = IMAPDOAS.QuickPotassiumCache()
        fallback = IMAPDOAS.detect_potassium_emission(unusual,positive,rows,1;cache=fallback_cache)
        exact = IMAPDOAS.detect_potassium_emission(unusual,positive,rows,1)
        @test fallback.status === exact.status === IMAPDOAS.PotassiumCandidate()
        @test fallback.lorentz_hwhm_pm == exact.lorentz_hwhm_pm
        @test fallback.snr ≈ exact.snr atol=1e-12
        @test isempty(only(values(fallback_cache)).profiles)
    end
end
