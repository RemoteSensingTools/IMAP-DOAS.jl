# Dump CPU forward designs, analytic Jacobians and fits of the test fixtures, for a
# bitwise comparison of two source trees (AGENTS.md, "Refactors keep the numbers").
#
#     julia --project=<tree>/test <tree>/test/tools/bitwise_dump.jl <tree> <out.jls>
#
# Run each tree's own copy of this script (for example in a worktree of the
# base commit and in the working tree; the fixtures it includes have moved
# between versions) and compare the two files with bitwise_compare.jl. `<tree>` is
# the repository root whose test fixtures are included; the package itself is
# the one the `--project` environment loads, so point both at the same tree.
using IMAPDOAS, LinearAlgebra, Test, HDF5, Serialization
const IJac = IMAPDOAS
root, out = ARGS
include(joinpath(root,"test","fixtures.jl")); using .TestFixtures
BLAS.set_num_threads(1)
# The analytic Jacobian fixtures as dumped before the test suite trimmed its
# cases: every pair of continuum basis and emission before the ILS, and the
# other fixtures under their original names.
function bitwise_cases()
    cases = Pair{String,Function}[]
    for basis in (Legendre(),Chebyshev(),Monomial()), emission in (SurfaceSIF(),ApparentSIF())
        push!(cases,"BeforeILS $(nameof(typeof(basis))) $(nameof(typeof(emission)))" =>
                    (T -> rich_window_scene(;precision=T,basis,emission)))
    end
    push!(cases,"AfterILS" => (T -> rich_window_scene(;precision=T,placement=AfterILS())))
    push!(cases,"no emission, detector offset" =>
                (T -> rich_window_scene(;precision=T,emission=NoEmission(),offsets=(DetectorOffset(:straylight),))))
    push!(cases,"log radiance with relative SIF" => (T -> mixed_fit_scene(;precision=T)[1:2]))
    push!(cases,"AfterILS shift and log water" => (T -> ((r,s) = stacked_scenes(;precision=T); (r,first(s)))))
    push!(cases,"reflector, potassium width, solar velocity" =>
                (T -> ((r,s) = effective_surface_scenes(;precision=T); (r,first(s)))))
    push!(cases,"profile modes and log scale" => (T -> ((;recipe,scene) = profile_mode_problem(;precision=T); (recipe,scene))))
    push!(cases,"archived OCO subcolumns" => (T -> ((;model,scene) = archived_subcolumn_problem(;precision=T); (model,scene))))
    push!(cases,"state kind defined outside IMAPDOAS" =>
                (T -> rich_window_scene(;precision=T,extra=(State(:inert,InertKind();prior=GaussianPrior(0.,1.)),))))
    return cases
end
# Stacked fixtures and the soundings they stack.
const BITWISE_STACKED_FIXTURES = ((stacked_scenes,(1,2,3,6)),(effective_surface_scenes,(1,2,3)))
results = Dict{String,Any}()
for (name,make) in bitwise_cases(), T in (Float64,Float32), scheme in (CatmullRomInterpolant(),LinearInterpolant())
    recipe, scene = make(T)
    for (gi,prepared) in enumerate(scene.groups)
        group = with_interpolant(prepared,scheme)
        args = IJac.group_inputs(group,scene,IJac.walk_history(T);acceptance=IJac.DEFAULT_FIT_ACCEPTANCE)
        ids = String[s.id for s in args.states]
        affine = any(IJac.requires_affine,group)
        n, p, q, b = size(args.y,1), length(args.linear), length(ids), size(args.y,2)
        θ = T.(clamp.(args.initial .+ STATE_OFFSET_FRACTION .* args.steps,args.lo,args.hi))
        designs = IJac.window_designs(group,ids,CPU(),1:b)
        design! = IJac.group_design(designs,group,CPU();affine_offset=affine)
        jacobian! = IJac.group_jacobian(designs,group,ids,CPU();affine_offset=affine)
        D = copy(design!(zeros(T,n,p+affine,b),θ))
        c = T.(repeat([0.85 - 0.84*(i-1)/max(p-1,1) for i in 1:p],1,b))
        Dj, G = zeros(T,n,p+affine,b), zeros(T,n,q,b)
        jacobian!(Dj,G,θ,c)
        results["$name|$T|$(nameof(typeof(scheme)))|$gi"] = (D,Dj,G)
    end
    fits = retrieve(recipe,scene)
    results["fit|$name|$T"] = [(f.state,f.modeled,f.covariance,f.status) for g in fits for f in g.fits]
end
# Stacked designs with padded grids and a separately prepared surface column.
for (make,keep) in BITWISE_STACKED_FIXTURES, T in (Float64,Float32), scheme in (CatmullRomInterpolant(),LinearInterpolant())
    recipe, scenes = make(;precision=T)
    groups = [with_interpolant(only(scenes[k].groups),scheme) for k in keep]
    args = [IJac.group_inputs(g,scenes[k],IJac.walk_history(T);acceptance=IJac.DEFAULT_FIT_ACCEPTANCE) for (g,k) in zip(groups,keep)]
    ids = String[s.id for s in first(args).states]
    n, p, q, b = size(first(args).y,1), length(first(args).linear), length(ids), length(keep)
    affine = any(IJac.requires_affine,first(groups))
    θ = T.(reduce(hcat,[clamp.(a.initial .+ STATE_OFFSET_FRACTION .* a.steps,a.lo,a.hi) for a in args]))
    c = T.(repeat([0.85 - 0.84*(i-1)/max(p-1,1) for i in 1:p],1,b) .+ 0.01 .* (1:b)')
    designs = (IJac.stacked_window_design([only(g) for g in groups],ids,CPU(),IJac.design_response(CPU(),only(first(groups)))),)
    D, G = zeros(T,n,p+affine,b), zeros(T,n,q,b)
    IJac.group_jacobian(designs,first(groups),ids,CPU();affine_offset=affine)(D,G,θ,c)
    results["stacked|$(nameof(make))|$T|$(nameof(typeof(scheme)))"] = (D,G)
end
serialize(out,results)
println(length(results)," entries")
