using IMAPDOAS
using Test

struct ComponentInstrument end
struct ComponentPriorProvider end

@testset "Typed State and Window constructors" begin
    water = State(:water,GasLogScale();species=:H2O)
    @test (water.id,water.species,water.unit,water.pressure_hpa) == ("water","H2O","1",(0.0,Inf))
    @test water.prior isa Uninformative && water.sequence isa Independent
    @test (water.mean,water.sigma,water.lower,water.upper,water.step) == (0.,Inf,-Inf,Inf,0.001)
    @test !water.legacy_prior
    @test State("dry",GasScale();species="CO2").mean == 1
    relative = State(:f,RelativeSIF())
    @test relative.prior isa GaussianPrior && (relative.mean,relative.sigma) == (0.,1.)

    prior = GaussianPrior(PhysicalEstimate(ComponentPriorProvider()),Specified(0.4;unit="pm"))
    walk = PreviousAccepted(0.2,5.)
    shift = State(:shift,Shift();prior,sequence=walk,lower=-5,upper=5)
    @test shift.prior === prior && shift.sequence === walk
    @test (shift.lower,shift.upper,shift.step,shift.unit) == (-5.,5.,0.05,"pm")
    @test State(:width,PotassiumWidth();upper=90).step == 0.1
    @test_throws "requires a species name" State(:water,GasLogScale())
    @test_throws "does not take a gas profile" State(:shift,Shift();pressure_hpa=(0,1000))
    @test_throws "must contain increasing" State(:water,GasScale();species="H2O",pressure_hpa=(1000,500))
    @test_throws "unit must be pm" State(:shift,Shift();unit="nm")
    @test_throws "within state bounds" State(:shift,Shift();lower=-5,upper=5,prior=Uninformative(6))
    @test_throws "invalid states.shift.step" State(:shift,Shift();step=Inf)
    @test_throws "finite upper potassium width bounds" State(:width,PotassiumWidth())
    @test_throws "requires a shift state" State(:water,GasLogScale();species="H2O",sequence=walk)

    instrument = ComponentInstrument()
    ids = [:shift,:water]
    window = Window(:red; range_nm=(758,759),reference_nm=757,states=ids,
                    continuum_degree=2,emission=ApparentSIF(),fixed_gases=(:O2,),instrument)
    push!(ids,:later)
    @test window.id == "red" && window.states == ["shift","water"] && window.fixed_gases == ["O2"]
    @test (window.range_nm,window.reference_nm,window.degree) == ((758.,759.),757.,2)
    @test window.instrument === instrument
    @test window.continuum isa BeforeILS && window.path isa ReflectedSun
    logarithmic = Window(:historical;range_nm=[758.,759.],fit_space=LogRadianceSpace(),
                         states=(:f,),emission=ApparentSIF())
    @test logarithmic.continuum isa AfterILS && logarithmic.reference_nm == 758.5
    @test_throws "distinct names" Window(:bad;range_nm=(758,759),states=(:shift,"shift"))
    @test_throws "positive and finite" Window(:bad;range_nm=(758,Inf))
    @test_throws "nonnegative integer" Window(:bad;range_nm=(758,759),continuum_degree=-1)
    @test_throws "post_ils" Window(:bad;range_nm=(758,759),fit_space=LogRadianceSpace(),continuum=BeforeILS())
    # A reporting wavelength far from the window is a mistyped one (16130 for 1613 nm).
    @test_throws "reference_nm = 16130.0 lies more than" Window(:bad;range_nm=(1612,1614),reference_nm=16130,emission=ApparentSIF())
    @test_throws "requires emission" Window(:bad;range_nm=(758,759),path=DirectSun(),emission=ApparentSIF())
    line = IMAPDOAS.PotassiumLine(770.108,0.01,0.02,SurfaceSIF())
    @test Window(:fire;range_nm=(769,771),potassium=line).potassium === line
    @test_throws "lie in the window" Window(:bad;range_nm=(758,759),potassium=line)
    @test_throws "cannot fit fire emission" Window(:bad;range_nm=(769,771),path=DirectSun(),potassium=line)
    @test_throws "distinct positive native pixel IDs" Window(:bad;range_nm=(758,759),
        spike_eof=IMAPDOAS.SpikeEOFPolicy(Dict(0=>[3,3]),false))
    policy = IMAPDOAS.SpikeEOFPolicy(Dict(4=>[3]),false)
    spike = Window(:spike;range_nm=(758,759),spike_eof=policy)
    diagnostics(fp) = IMAPDOAS.spike_weights!(ones(2,1),ones(2,1),Dict(),spike,[758.,759.],
                                             1:2,[3,4],Int[],fp,false)
    @test diagnostics(4).protected == [true,false]
    @test diagnostics(5).protected == [false,false]

    raw_state = State("unsafe",Shift(),"","nm",(0.,Inf),Uninformative(),Independent(),false,-5.,5.,0.05,RecipeFirstGuess())
    @test_throws "unit must be pm" IMAPDOAS.validate_state_options(raw_state)
    @test_throws "nonnegative integer" Window("unsafe",(758.,759.),758.5,-1,BeforeILS(),NoEmission(),String[],String[],
                        instrument,ReflectedSun(),nothing,nothing,RadianceSpace())

    @test IMAPDOAS.parse_window("historical",Dict("range_nm"=>[758,759],"fit_space"=>"log_radiance",
        "emission"=>"apparent","states"=>["f"])).continuum isa AfterILS
    converted = IMAPDOAS.parse_window("solar",Dict("range_cm1"=>[13000,13200],"path"=>"direct_sun"))
    @test converted.range_nm == (1e7/13200,1e7/13000) && converted.path isa DirectSun
    legacy = IMAPDOAS.parse_state("f",Dict("kind"=>"relative_sif"))
    @test legacy.legacy_prior && (legacy.mean,legacy.sigma) == (relative.mean,relative.sigma)
end

@testset "Detector convolution counts of a run" begin
    I = IMAPDOAS
    # Operators are labelled by type: any operator without its own method is a sparse product.
    @test I.convolution_of(zeros(Float32,2,3)) === SparseConvolution()
    @test map(I.convolution_name,I.DETECTOR_CONVOLUTIONS) == ("cusparse","footprint_kernel")
    tally = I.ConvolutionTally()
    operator = zeros(Float32,2,3)
    # Outside a run and on the CPU nothing is counted; the operator passes through.
    @test I.counted_response!(NVIDIA(),operator) === operator && isempty(tally.counts)
    Base.ScopedValues.with(I.CONVOLUTION_TALLY => tally) do
        @test I.counted_response!(CPU(),operator) === operator
        # Tasks started inside the run inherit its tally.
        fetch(Threads.@spawn I.counted_response!(NVIDIA(FootprintConvolution()),operator))
        I.counted_response!(NVIDIA(),operator)
    end
    @test tally.counts == Dict{I.DetectorConvolution,Int}(SparseConvolution() => 2)
    # Every known convolution is reported, zero when unused.
    @test I.detector_convolution_counts(NVIDIA(),tally) ==
          Dict{String,Any}("detector_convolution_cusparse_responses" => 2,"detector_convolution_footprint_kernel_responses" => 0)
    @test isempty(I.detector_convolution_counts(CPU(),tally))
end
