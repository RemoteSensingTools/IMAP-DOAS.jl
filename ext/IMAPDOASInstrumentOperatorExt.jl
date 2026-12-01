module IMAPDOASInstrumentOperatorExt

import IMAPDOAS as I
import InstrumentOperator as IO
using SparseArrays: sparse

function I.response_matrix(op::IO.CompactVariableKernelInstrument)
    rows,cols = Int[],Int[]
    weights = eltype(op.weights)[]
    for i in eachindex(op.ν_out), k in 1:op.lengths[i]
        push!(rows,i)
        push!(cols,op.first_indices[i]+k-1)
        push!(weights,op.weights[k,i])
    end
    sparse(rows,cols,weights,length(op.ν_out),length(op.ν_in))
end
function I.response_matrix(wavelength_nm,detector_nm,g)
    op = IO.prepare_compact_ils(wavelength_nm,detector_nm,
        Float64.(I.sample(g,"ils_response")),Float64.(I.sample(g,"ils_delta_nm")))
    I.response_matrix(op)
end
end
