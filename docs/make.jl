using Documenter
using DocumenterVitepress
using IMAPDOAS

const DOCS = @__DIR__
const REPOSITORY = dirname(DOCS)
const MANUAL = joinpath(DOCS, "src")

# Keep the guides beside the code they describe. Turn their repository-relative
# links into site links, or link directly to files in the repository.
const GUIDES = [
    "AGENTS.md" => "repository.md",
    "docs/scene.md" => "scene.md",
    "docs/source-map.md" => "source-map.md",
    "docs/oco-sif-validation.md" => "oco-sif-validation.md",
    "docs/red-window-study.md" => "red-windows.md",
    "examples/gosat/README.md" => "gosat.md",
    "examples/tccon/README.md" => "tccon.md",
    "examples/oco2/native/README.md" => "native-oco.md",
    "examples/oco2/native/effective_oxygen_pressure.md" => "reflecting-pressure.md",
    "examples/oco2/native/oco3_grid.md" => "oco3-grid.md",
    "examples/oco2/native/barren_support.md" => "barren-support.md",
    "examples/oco2/native/grid_convergence.md" => "sif-grid.md",
    "examples/oco2/native/mission_seasonal.md" => "seasonal-sif.md",
    "examples/oco2/legacy/README.md" => "historical-oco.md",
    "examples/oco2/legacy/four_window.md" => "oco-preprocessor.md",
    "examples/oco2/legacy/gas_grid.md" => "gas-grid.md",
    "examples/oco2/legacy/fine_absco_replay.md" => "fine-absco.md",
    "examples/oco2/legacy/oxygen_grid.md" => "oxygen-grid.md",
    "examples/oco2/legacy/ratio_validation.md" => "oco-screen-validation.md",
    "examples/oco2/native/trace_gas/README.md" => "trace-gas.md",
]

function stage_guide!(dest, source, pages)
    links = r"\[([^\[\]]+)\]\(([^()\s]+)\)"
    page = replace(read(source, String), links => function (link)
        label, target = match(links, link).captures
        startswith(target, r"^([a-zA-Z][a-zA-Z0-9+.-]*:|#|@ref)") && return link
        path, anchor = first(split(target, '#')), last(split(target, '#'; limit=2))
        file = normpath(joinpath(dirname(source), path))
        # A link into a sibling checkout (another repository) cannot be checked in a
        # fresh clone; its path is shown as written. Links inside this repository must exist.
        inside = startswith(file, joinpath(REPOSITORY, ""))
        inside || return "$label (`$target`, outside this repository)"
        ispath(file) || error("Broken checkout link in $source: $target")
        startswith(target, "assets/") && return link
        suffix = occursin('#', target) ? "#" * anchor : ""
        if haskey(pages, file)
            return "[$label]($(pages[file])$suffix)"
        end
        relative = relpath(file, REPOSITORY)
        view = isdir(file) ? "tree" : "blob"
        return "[$label](https://github.com/RemoteSensingTools/IMAP-DOAS.jl/$view/main/$relative$suffix)"
    end)
    write(dest, page)
end

DocMeta.setdocmeta!(IMAPDOAS, :DocTestSetup, :(using IMAPDOAS); recursive=true)

mktempdir() do staging
    src = joinpath(staging, "src")
    cp(MANUAL, src)
    pages = Dict(normpath(joinpath(MANUAL, f)) => f for f in readdir(MANUAL) if endswith(f, ".md"))
    pages[joinpath(REPOSITORY, "README.md")] = "index.md"
    for (path, name) in GUIDES
        pages[joinpath(REPOSITORY, path)] = name
    end
    for name in readdir(MANUAL)
        endswith(name, ".md") && stage_guide!(joinpath(src, name), joinpath(MANUAL, name), pages)
    end
    for (path, name) in GUIDES
        stage_guide!(joinpath(src, name), joinpath(REPOSITORY, path), pages)
    end
    makedocs(;
        root=DOCS, source=src, build="build",
        sitename="IMAP-DOAS.jl", modules=[IMAPDOAS],
        remotes=nothing, checkdocs=:exports, warnonly=false,
        format=DocumenterVitepress.MarkdownVitepress(;
            repo="github.com/RemoteSensingTools/IMAP-DOAS.jl",
            devbranch="main", deploy_decision=Documenter.DeployDecision(all_ok=false),
            description="Gas and fluorescence retrievals from resolved absorption spectra.",
        ),
        pages=[
            "Run a retrieval" => ["index.md", "co2.md", "fluorescence.md", "two-gases.md", "matlab.md"],
            "Understand the science" => ["retrieval.md", "limits.md", "absorbers.md", "profiles.md", "priors.md"],
            "Use your own spectra" => ["recipes.md", "scene.md", "operational-spectra.md", "products.md"],
            "Develop the model" => ["model.md", "source-map.md", "transport.md", "repository.md", "regression.md", "api.md"],
            "Measured spectra" => ["native-oco.md", "historical-oco.md", "oco-preprocessor.md", "trace-gas.md", "gosat.md", "tccon.md"],
            "Validation" => ["performance.md", "oco-screen-validation.md", "oco-sif-validation.md", "seasonal-sif.md", "reflecting-pressure.md", "oxygen-grid.md", "gas-grid.md", "fine-absco.md", "sif-grid.md", "oco3-grid.md", "barren-support.md", "red-windows.md"],
        ],
    )
end
