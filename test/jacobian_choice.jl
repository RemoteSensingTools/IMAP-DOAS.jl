# The nonlinear Jacobian is a typed recipe choice: analytic unless a state kind
# or transport has no analytic derivative, when the whole recipe falls back to
# finite differences and says why; products record the requested and the used
# Jacobian and the interpolation scheme.
using IMAPDOAS, Test, HDF5
const IJac = IMAPDOAS
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures

function check_jacobian_selection()
    recipe, _ = rich_window_scene()
    @test recipe.nonlinear_jacobian === AnalyticJacobian() && IJac.nonlinear_jacobian(recipe) === AnalyticJacobian()
    @test isempty(IJac.analytic_jacobian_gaps(recipe))
    forced, _ = rich_window_scene(;jacobian=FiniteDifferenceJacobian())
    @test IJac.nonlinear_jacobian(forced) === FiniteDifferenceJacobian()
    @test_throws TypeError rich_window_scene(;jacobian=:symbolic)
    table = Dict("recipe_version"=>1,"solver"=>Dict("jacobian"=>"finite_difference"),
        "windows"=>Dict("a"=>Dict("range_nm"=>[758.,759.],"states"=>["o2"])),
        "states"=>Dict("o2"=>Dict("kind"=>"scale","species"=>"O2","mean"=>1.,"sigma"=>1.)))
    @test Recipe(table).nonlinear_jacobian === FiniteDifferenceJacobian()
    @test Recipe(merge(table,Dict("solver"=>Dict()))).nonlinear_jacobian === AnalyticJacobian()
    @test_throws ArgumentError Recipe(merge(table,Dict("solver"=>Dict("jacobian"=>"automatic"))))
    # The interpolation scheme is chosen by name once, at parsing, and kept as a type parameter.
    @test Recipe(table).spectral_interpolant === CatmullRomInterpolant()
    linear = Recipe(merge(table,Dict("spectral_interpolation"=>"linear")))
    @test linear.spectral_interpolant === LinearInterpolant() && isconcretetype(typeof(linear))
    @test fieldtype(typeof(linear),:spectral_interpolant) === LinearInterpolant
    @test fieldtype(typeof(linear),:nonlinear_jacobian) === FiniteDifferenceJacobian
    @test_throws ArgumentError Recipe(merge(table,Dict("spectral_interpolation"=>"cubic_spline")))
    # The ABSCO lookup stencil is a separate typed choice, Catmull–Rom by default.
    AAm = IJac.AA
    @test Recipe(table).absco_interpolation === AAm.CatmullRomSpectralInterpolation()
    absco_linear = Recipe(merge(table,Dict("absco_interpolation"=>"linear")))
    @test absco_linear.absco_interpolation === AAm.LinearSpectralInterpolation() && isconcretetype(typeof(absco_linear))
    @test fieldtype(typeof(absco_linear),:absco_interpolation) === AAm.LinearSpectralInterpolation
    @test absco_linear.spectral_interpolant === CatmullRomInterpolant()
    @test_throws ArgumentError Recipe(merge(table,Dict("absco_interpolation"=>"cubic")))
    @test IJac.absco_interpolation_name(absco_linear.absco_interpolation) == "linear"
    # Rebuilding a recipe from its type keeps every policy the type names; the
    # acceptance parameters are passed, so a shorter rebuild is refused.
    policies = Recipe(merge(table,Dict("absco_interpolation"=>"linear","spectral_interpolation"=>"linear",
                                       "solver"=>Dict("jacobian"=>"finite_difference","acceptance"=>"decrement_bounded","acceptance_decrement_bound"=>0.2))))
    R = typeof(policies)
    fields = (policies.windows,policies.states,policies.algorithm,policies.spectroscopy,policies.solar,policies.detection)
    rebuilt = R(fields...,nothing,policies.acceptance)
    @test typeof(rebuilt) === R
    @test rebuilt.absco_interpolation === AAm.LinearSpectralInterpolation()
    @test rebuilt.spectral_interpolant === LinearInterpolant()
    @test rebuilt.nonlinear_jacobian === policies.nonlinear_jacobian === FiniteDifferenceJacobian()
    @test rebuilt.acceptance === policies.acceptance && rebuilt.acceptance.policy.bound == 0.2
    @test rebuilt.states === policies.states
    @test_throws ArgumentError R(fields...)
    @test_throws ArgumentError R(fields...,nothing)
    # A state kind or transport without an analytic derivative makes the whole
    # recipe fit with finite differences and names the reason.
    extension = (; nonlinear_jacobian=AnalyticJacobian(), radiative_transfer=NonScattering(),
                   states=[(;id="tilt",kind=UndifferentiatedKind()),(;id="o2",kind=GasScale())])
    @test !IJac.analytic_derivative(UndifferentiatedKind())
    @test IJac.analytic_jacobian_gaps(extension) == ["state tilt (UndifferentiatedKind)"]
    @test IJac.nonlinear_jacobian(extension) === FiniteDifferenceJacobian()
    @test IJac.nonlinear_jacobian(merge(extension,(;states=extension.states[2:2]))) === AnalyticJacobian()
    # A state kind defined outside IMAPDOAS joins the analytic Jacobian with
    # its own term, without changes to the kernel.
    @test IJac.analytic_derivative(InertKind())
    inert, _ = rich_window_scene(;extra=(State(:inert,InertKind();prior=GaussianPrior(0.,1.)),))
    @test IJac.nonlinear_jacobian(inert) === AnalyticJacobian()
    tilted, _ = rich_window_scene(;extra=(State(:tilt,UndifferentiatedKind();prior=GaussianPrior(0.,1.)),))
    @test IJac.nonlinear_jacobian(tilted) === FiniteDifferenceJacobian()
    @test occursin("Nonlinear Jacobian: analytic\n",sprint(inspect,recipe))
    @test occursin("Nonlinear Jacobian: finite_difference (requested analytic; no analytic derivative for state tilt (UndifferentiatedKind))",
                   sprint(inspect,tilted))
    # A recipe resolved to the analytic Jacobian never falls back for one group.
    _, scene = rich_window_scene()
    @test IJac.use_analytic(AnalyticJacobian(),only(scene.groups)) && !IJac.use_analytic(FiniteDifferenceJacobian(),only(scene.groups))
end

# Products record the requested and the used Jacobian, and why a recipe that
# requested the analytic one fell back to finite differences.
function check_jacobian_products()
    tilt = State(:tilt,UndifferentiatedKind();prior=GaussianPrior(0.,1.))
    reason = "no analytic derivative for state tilt (UndifferentiatedKind)"
    for (options,requested,used,why,scheme) in (((;),"analytic","analytic",nothing,"catmull_rom"),
                                         ((;extra=(tilt,)),"analytic","finite_difference",reason,"catmull_rom"),
                                         ((;jacobian=FiniteDifferenceJacobian()),"finite_difference","finite_difference",nothing,"catmull_rom"),
                                         # A scheme defined outside IMAPDOAS is named by its type.
                                         ((;interpolant=NaturalCubicSpline()),"analytic","analytic",nothing,"NaturalCubicSpline"))
        recipe, input = rich_window_input(;options...)
        mktempdir() do dir
            path = joinpath(dir,"rich.h5")
            h5open(path,"w") do file
                group = create_group(file,"windows/rich")
                for (name,value) in input
                    group[name] = value
                end
            end
            h5open(run_retrieval(Run(recipe;scene=path,output=joinpath(dir,"fit.h5")))) do file
                a = attributes(file)
                @test read(a["nonlinear_jacobian_requested"]) == requested
                @test read(a["nonlinear_jacobian"]) == used
                @test haskey(a,"nonlinear_jacobian_finite_difference_reason") == !isnothing(why)
                isnothing(why) || @test read(a["nonlinear_jacobian_finite_difference_reason"]) == why
                @test read(a["spectral_interpolation"]) == scheme
            end
        end
    end
end

@testset "Typed Jacobian choice and its product record" begin
    check_jacobian_selection()
    check_jacobian_products()
end
