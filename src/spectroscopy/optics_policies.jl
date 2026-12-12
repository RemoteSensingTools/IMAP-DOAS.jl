# Layer-optics policies (full layers, archived ABSCO subcolumns, batched device sums) and
# the policy for Float32 ABSCO table nodes, with their run-file labels.

abstract type AbstractLayerOptics end

"""Compute layer-resolved optical depths before assembling fitted coefficients."""
struct FullLayerOptics <: AbstractLayerOptics end

"""Accumulate eligible archived OCO linear ABSCO subcolumns on CUDA."""
struct ArchivedAbscoSubcolumnOptics <: AbstractLayerOptics end

"""
Sum eligible layer optical depths per fitted state on the device, batched over
the soundings of one stacked solve. Windows or providers without a batched
evaluation, and runs fitted one sounding at a time, keep full host layers.
"""
struct BatchedLayerOptics <: AbstractLayerOptics end

layer_optics_name(::FullLayerOptics) = "full_layers"
layer_optics_name(::ArchivedAbscoSubcolumnOptics) = "archived_absco_subcolumns"
layer_optics_name(::BatchedLayerOptics) = "batched_layer_sums"

"""
What a run does when a Float64 run, or batched device layer sums, would read
ABSCO tables with Float32 node wavenumbers (see `check_table_nodes`). Rounding
the nodes shifts every spectral line of the table, so such tables bias exact
lookups. The run key `float32_table_nodes` selects one: `"warn"` (default),
`"error"` or `"allow"`.
"""
abstract type TableNodePolicy end
"""Warn about Float32 table nodes and continue (the default)."""
struct WarnTableNodes <: TableNodePolicy end
"""Refuse Float32 table nodes."""
struct ErrorTableNodes <: TableNodePolicy end
"""Accept Float32 table nodes without a message."""
struct AllowTableNodes <: TableNodePolicy end

const FLOAT32_TABLE_NODE_POLICIES = Dict("warn" => WarnTableNodes(), "error" => ErrorTableNodes(), "allow" => AllowTableNodes())

"""Layer-optics policies accepted by the run key `layer_optics`."""
const LAYER_OPTICS = label_table(layer_optics_name,
                                 (FullLayerOptics(), ArchivedAbscoSubcolumnOptics(), BatchedLayerOptics()))
