# Float32 purity on the device (docs/src/regression.md, "Float32 on the
# device"). In a Float32 run, the code that runs on the device computes in
# Float32 alone and receives Float32 arrays. The host prepares in Float64 and
# converts before the upload; that boundary is described in the guide.
#
# On a GPU, test/cuda_fp32.jl owns the device check: no kernel compiled for
# the native OCO recipes or the fixtures has double-precision PTX. GitHub CI
# has no GPU, so this file checks a proxy on the CPU through Julia's inferred
# code: the bodies of IMAPDOAS's own kernels (KernelAbstractions compiles one
# body for both), the host code of the design and Jacobian evaluations that
# launch them, and the arrays a stacked design hands to the device
# (`check_device_precision` of batched_layer_optics.jl). Broadcasts, fills and
# reductions from GPUArrays are checked on the GPU only.
using IMAPDOAS, LinearAlgebra, Test
import InstrumentOperator
isdefined(Main, :TestFixtures) || Base.include(Main, joinpath(@__DIR__, "fixtures.jl"))
using Main.TestFixtures
# `batched_optics_scenes`, `AnyBackendLayerSums` and `check_device_precision`.
include(drop_testsets, joinpath(@__DIR__, "batched_layer_optics.jl"))

"""
Base's libm functions that CUDA replaces on the device by single-precision
intrinsics for these argument types (`@device_override` in CUDA.jl's
device/intrinsics/math.jl), so the walk does not enter them. On the CPU some
compute in Float64 inside; on the device test/cuda_fp32.jl checks their code.
Any other signature, `x^2.0` for instance, is walked.
"""
const DEVICE_LIBRARY = Union{
    (Tuple{typeof(f),Float32} for f in (acos, acosh, asin, asinh, atan, atanh, cbrt, cos, cosh, cospi, exp, exp10, exp2,
                                         expm1, log, log10, log1p, log2, sin, sincos, sincospi, sinh, sinpi, tan, tanh))...,
    Tuple{typeof(atan),Float32,Float32}, Tuple{typeof(hypot),Float32,Float32}, Tuple{typeof(rem),Float32,Float32},
    Tuple{typeof(^),Float32,Float32}, Tuple{typeof(^),Float32,Int32}, Tuple{typeof(^),Float32,Int64},
    Tuple{typeof(fma),Float32,Float32,Float32}, Tuple{typeof(ldexp),Float32,Int32}}

"""
IMAPDOAS's kernels: KernelAbstractions turns `@kernel function k` into the
functions `cpu_k` and `gpu_k`.
"""
function package_kernels()
    defined = Set(names(IMAPDOAS; all=true))
    return sort!([name for name in defined if Symbol("cpu_", name) in defined && Symbol("gpu_", name) in defined])
end

"""
Compiled argument types of kernel `name`'s CPU body for a Float32 output, its
first array argument (after the function and the KernelAbstractions context).
"""
function float32_specializations(name)
    body = getfield(IMAPDOAS, Symbol("cpu_", name))
    found = Type[]
    for method in methods(body), instance in Base.specializations(method)
        types = instance.specTypes
        Base.isdispatchtuple(types) && types.parameters[3] <: AbstractArray{Float32} && push!(found, types)
    end
    return found
end

"""Whether type `T` is Float64 or holds it as a parameter or union member."""
holds_float64(::Type{Float64}) = true
holds_float64(T::DataType) = any(holds_float64, T.parameters)
holds_float64(T::Union) = holds_float64(T.a) || holds_float64(T.b)
holds_float64(parameter) = false

"""Whether the call `types` is one CUDA replaces on the device ([`DEVICE_LIBRARY`](@ref))."""
in_device_library(types) = types <: DEVICE_LIBRARY

"""
Whether `statement` calls a generic function through run-time dispatch. Calls
of builtins and intrinsics (`Core.Builtin`) are compiled directly.
"""
dynamic_call(statement) = Meta.isexpr(statement, :call) && !builtin(callee_value(first(statement.args)))
callee_value(f::GlobalRef) = isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : f
callee_value(f) = f
builtin(::Core.Builtin) = true
builtin(f) = false

"""(statement, inferred type) pairs of optimized code; none for code that was not inferred."""
typed_statements(code::Core.CodeInfo) = zip(code.code, code.ssavaluetypes)
typed_statements(code) = ()

"""Inferred types that are a constant: the statement computes nothing at run time."""
constant(::Core.Const) = true
constant(inferred) = false

"""Argument types of the method instance an `:invoke` statement calls, or `nothing`."""
invoked_types(callee::Core.CodeInstance) = invoked_types(callee.def)
invoked_types(callee::Core.MethodInstance) = callee.specTypes
invoked_types(callee) = nothing

"""Whether module `m` is IMAPDOAS or one of its submodules."""
in_package(m::Module) = m === IMAPDOAS || (parentmodule(m) !== m && in_package(parentmodule(m)))

"""
Statements with a Float64 value in the optimized inferred code of the call
`types` and every call it makes that is not inlined, except into the device
library and calls that never return (error paths, inferred `Union{}`). A call
in IMAPDOAS's code resolved only at run time is reported too, since the walk
cannot follow it. (KernelAbstractions launches a kernel through one such call
on the host; the kernel bodies are checked separately.) Each is (call,
statement, type).
"""
function float64_statements(types, found=Any[], seen=WALKED)
    types in seen && return found
    push!(seen, types)
    package = in_package(Base.which(types).module)
    for (code, _) in Base.code_typed_by_type(types; optimize=true), (statement, inferred) in typed_statements(code)
        constant(inferred) && continue
        type = Core.Compiler.widenconst(inferred)
        type === Union{} && continue
        holds_float64(type) && push!(found, (types, statement, type))
        package && dynamic_call(statement) && push!(found, (types, statement, "resolved at run time"))
        Meta.isexpr(statement, :invoke) || continue
        callee = invoked_types(first(statement.args))
        isnothing(callee) || in_device_library(callee) || float64_statements(callee, found, seen)
    end
    return found
end

"""
Calls already walked in this file. Fixtures and kernels share most of their
callees; each is inferred and checked once, and a statement it holds is
reported under the first entry that reaches it.
"""
const WALKED = Set{Any}()

"""Number of offending statements a failure prints."""
const REPORTED_STATEMENTS = 5

"""Report the statements `float64_statements` finds under `label`, and pass when there are none."""
function check_no_float64(label, types)
    found = float64_statements(types)
    isempty(found) || @error "Float64 values or run-time dispatch in the Float32 code of $label: $(length(found)) statements; the first:\n" *
                             join(("in $(first(call.parameters)): $statement::$type" for (call, statement, type) in first(found, REPORTED_STATEMENTS)), "\n")
    # The count, not the statements, so that a failure prints one line besides the message above.
    @test length(found) == 0
end

"""
Evaluate the Float32 design and analytic Jacobian of every group of every
fixture case on the CPU, which compiles the kernels for them: each case with
the recipes' Catmull–Rom scheme, and the linear interpolant on the cases whose
wavelength columns run its own slope code (`LINEAR_SLOPE_CASES`). Return the
host calls of these evaluations by label, each distinct call once.
"""
function float32_design_calls()
    T, calls = Float32, Dict{Any,String}()
    for (name, make) in analytic_jacobian_cases()
        _, scene = make(T)
        for scheme in (CatmullRomInterpolant(), LinearInterpolant()), group in scene.groups
            checked_with(scheme, name) || continue
            e = group_evaluation(with_interpolant(group, scheme), scene, T)
            θ, D, G, c = T.(e.args.initial), zeros(T, e.n, e.p + e.affine, e.b), zeros(T, e.n, e.q, e.b), ones(T, e.p, e.b)
            e.design!(D, θ)
            e.jacobian!(D, G, θ, c)
            label = "$name with $(nameof(typeof(scheme)))"
            get!(calls, Tuple{typeof(e.design!), typeof(D), typeof(θ)}, "the design of $label")
            get!(calls, Tuple{typeof(e.jacobian!), typeof(D), typeof(G), typeof(θ), typeof(c)}, "the Jacobian of $label")
        end
    end
    return calls
end

@testset "Device code computes in Float32" begin
    calls = float32_design_calls()
    @testset "host code of the designs and Jacobians" foreach(((types, label),) -> check_no_float64(label, types), calls)
    # A stacked design of deferred layer sums: only Float32 values and integer indices reach the device.
    check_device_precision(CPU(); opt=isdefined(@__MODULE__, :JET) ? device_precision_opt : nothing)
    # Every kernel was compiled for Float32 here, and no specialization computes in Float64.
    @test !isempty(package_kernels())
    @testset "$name" for name in package_kernels()
        compiled = float32_specializations(name)
        @test !isempty(compiled)
        foreach(types -> check_no_float64("kernel $name", types), compiled)
    end
end
