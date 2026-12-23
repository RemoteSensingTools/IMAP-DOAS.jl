# Complete output files only (`write_output`): an output is written under a temporary name and moved
# into place when it is finished, it never replaces an existing file, and one run at a time writes
# to an output path.

"""Path of the spectra table next to a main product path (`orbit.nc` -> `orbit.spectra.nc`)."""
spectra_table_path(path::AbstractString) = (p = splitext(path); string(p[1], ".", SPECTRA_FILE_TAG, p[2]))
hidden_sibling(path, ending) = joinpath(dirname(path), string(".", basename(path), ending))
temporary_product_path(path) = hidden_sibling(path, string(".partial-", getpid(), "-", time_ns()))
output_lock_path(path) = hidden_sibling(path, ".lock")

"""
    write_output(f, path; companion=nothing)

Call `f(partial)`, which writes the output for `path` under the temporary name `partial`, then move it
to `path`, and return what `f` returned. `companion(p)` names a second file that belongs to an output
at `p` and that `f` may write beside `partial`. It moves first, so an output in place always has its
companion. A failure leaves neither file. An existing output, or another run that is writing it, is an
error before `f` starts.
"""
function write_output(f, path::AbstractString; companion=nothing)
    names(p) = isnothing(companion) ? (p,) : (companion(p), p)
    mkpath(dirname(path))
    return with_output_lock(path) do
        check_new(names(path))
        partial = temporary_product_path(path)
        try
            result = f(partial)
            move_into_place(names(partial), names(path))
            return result
        finally
            foreach(p -> rm(p; force=true, recursive=true), names(partial))
        end
    end
end

check_new(paths) = foreach(p -> ispath(p) && throw(ArgumentError("output already exists: $p")), paths)

"""
    check_output(path; companion=nothing)

Refuse an output path that `write_output` would refuse now: an existing output, a directory that
cannot be written or created, or another run that is writing it. Leaves no file and creates no
directory.
"""
function check_output(path::AbstractString; companion=nothing)
    check_new(isnothing(companion) ? (path,) : (companion(path), path))
    directory = dirname(abspath(path))
    parent = directory
    while !ispath(parent)
        parent = dirname(parent)
    end
    isdir(parent) && iswritable(parent) ||
        throw(ArgumentError("cannot write the output $path: $parent is not a directory with write permission"))
    parent == directory && with_output_lock(() -> nothing, path)
    return nothing
end

"""
Run `f` while a lock file beside `path` keeps other runs, also on other computers, from writing the
same output. A killed run leaves its lock file behind. The file counts as abandoned, and is replaced,
once its run no longer renews it (`OUTPUT_LOCK_STALE_SECONDS`), so it never blocks a path for good.
"""
function with_output_lock(f, path)
    lock = trymkpidlock(output_lock_path(path); stale_age=OUTPUT_LOCK_STALE_SECONDS)
    # `trymkpidlock` returns `false` when another run holds the lock.
    lock isa Bool && throw(ArgumentError("another run is writing $path (lock file $(output_lock_path(path))). " *
        "If that run was killed, try again in a few minutes or delete the lock file"))
    try
        return f()
    finally
        close(lock)
    end
end

"""Move the files `partial` (the main one last) to the names `final`; when one fails, none stays there."""
function move_into_place(partial, final)
    ispath(last(partial)) || throw(ArgumentError("no output was written for $(last(final))"))
    moved = String[]
    try
        for (from, to) in zip(partial, final)
            ispath(from) || continue            # a companion this output does not have
            move_new(from, to)
            push!(moved, to)
        end
    catch
        foreach(p -> rm(p; force=true, recursive=true), moved)
        rethrow()
    end
    return nothing
end

"""
Move the file or directory `from` to `to`, which must not exist. Creating a hard link never replaces
a file, also on NFS; a rename would, if another process put one there in the same moment.
"""
function move_new(from, to)
    try
        hardlink(from, to)
    catch
        # Directories (Zarr) and some file systems have no hard links. `mv` refuses an existing `to`.
        return mv(from, to)
    end
    rm(from)
    return to
end
