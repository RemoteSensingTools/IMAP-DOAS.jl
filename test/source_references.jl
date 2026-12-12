# Every file or directory that the contributor guide and the source map point
# to exists, so a moved or renamed file cannot leave a stale reference.
using Test

const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, ".."))
"""Guides whose references are checked, relative to the repository root."""
const REFERENCE_GUIDES = ("AGENTS.md", joinpath("docs", "source-map.md"))
"""Top-level directories whose paths the guides cite in running text and commands."""
const CITED_DIRECTORIES = ("src", "test", "ext", "docs", "examples", "lib", "bin", "benchmarks")
"""
Cited paths that a command creates rather than the checkout holds, so the
check skips them. `docs/build/1` is the site that `docs/make.jl` writes
(DocumenterVitepress puts the built pages in a numbered subdirectory of
`docs/build`); AGENTS.md cites it in the command that serves the manual
locally. Add a path here only when a guide cites the output of a documented
command.
"""
const GENERATED_PATHS = ("docs/build/1",)

const MARKDOWN_LINK = r"\[[^\[\]]+\]\(([^()\s]+)\)"
const EXTERNAL_TARGET = r"^([a-zA-Z][a-zA-Z0-9+.-]*:|#)"
# A repository path in running text: a cited top-level directory, then path
# characters, not preceded by a character that would make it part of a longer path.
const BARE_PATH = Regex("(?<![\\w/.\$-])(?:" * join(CITED_DIRECTORIES, "|") * ")/[\\w./+-]*\\w")

"""Link targets of `text` that name checkout files, with their anchors removed."""
linked_paths(text) = [String(first(split(m.captures[1], '#'))) for m in eachmatch(MARKDOWN_LINK, text)
                      if !startswith(m.captures[1], EXTERNAL_TARGET)]
"""Repository paths cited outside links (code spans and shell commands)."""
bare_paths(text) = unique!([String(m.match) for m in eachmatch(BARE_PATH, replace(text, MARKDOWN_LINK => ""))])

@testset "Paths cited in $guide exist" for guide in REFERENCE_GUIDES
    file = joinpath(REPOSITORY_ROOT, guide)
    text = read(file, String)
    links = linked_paths(text)
    @test !isempty(links)
    # Links are relative to the guide; bare paths are relative to the repository root.
    for target in links
        @test ispath(normpath(joinpath(dirname(file), target)))
    end
    for path in bare_paths(text)
        path in GENERATED_PATHS && continue
        @test ispath(joinpath(REPOSITORY_ROOT, path))
    end
end

@testset "The reference check finds broken references" begin
    text = "See [the kernel](src/forward_model/missing.jl#L3), [docs](https://example.org/a.jl) and `test/absent_file.jl`; " *
           "run `julia --project=. test/\$f.jl`."
    @test linked_paths(text) == ["src/forward_model/missing.jl"]
    @test bare_paths(text) == ["test/absent_file.jl"]
end

"""Julia source files of the package and its extensions, relative to the repository root."""
source_files() = sort!([relpath(joinpath(root, file), REPOSITORY_ROOT)
                        for dir in ("src", "ext") for (root, _, files) in walkdir(joinpath(REPOSITORY_ROOT, dir))
                        for file in files if endswith(file, ".jl")])

# One nested test set per file, so a failure names the file.
@testset "Every source file starts with a header comment" begin
    @testset "$file" for file in source_files()
        @test startswith(readline(joinpath(REPOSITORY_ROOT, file)), "# ")
    end
end

@testset "The source map lists every source file" begin
    map_file = joinpath(REPOSITORY_ROOT, "docs", "source-map.md")
    cited = Set(normpath(joinpath("docs", target)) for target in linked_paths(read(map_file, String)))
    @testset "$file" for file in source_files()
        @test file in cited
    end
end

"""Source files whose code, with comments removed, contains an `isa` test."""
files_with_isa() = filter(source_files()) do file
    any(line -> occursin(r"\bisa\b", first(split(line, '#'))), eachline(joinpath(REPOSITORY_ROOT, file)))
end

@testset "The source map names every file with an isa test" begin
    text = read(joinpath(REPOSITORY_ROOT, "docs", "source-map.md"), String)
    heading = "\n## Remaining isa tests\n"
    @test occursin(heading, text)
    section = first(split(last(split(text, heading; limit=2)), "\n#"; limit=2))
    named = Set(normpath(joinpath("docs", target)) for target in linked_paths(section)
                if startswith(target, "../src/") || startswith(target, "../ext/"))
    found = Set(files_with_isa())
    @test isempty(setdiff(found, named))
    @test isempty(setdiff(named, found))
end
