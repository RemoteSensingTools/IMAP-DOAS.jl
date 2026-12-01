module IMAPDOAS

using HDF5: h5open, attributes, Dataset, File, Group, create_group
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index
using LinearAlgebra: Diagonal, dot, tr, rank, SingularException, PosDefException, LAPACKException
using SparseArrays: sparse, SparseMatrixCSC
using SHA: sha256
using TOML: parsefile
import OptimalEstimation as OE

export Recipe, Window, State, Run, CPU, NVIDIA, read_recipe, read_run, inspect,
    prepare, simulate, retrieve, retrieve_batch, run_retrieval, validate, main,
    optical_depth, response_matrix, GasScale, GasLogScale, Shift, ReflectorPressure,
    BeforeILS, AfterILS, NoEmission, ApparentSIF, SurfaceSIF, SpectralScene

include("providers.jl")
include("recipe.jl")
include("absorption.jl")
include("scene.jl")
include("forward.jl")
include("retrieval.jl")
include("run.jl")

end
