include("compare_757.jl")

compare_771(resultfile,l1bfile,idpfile,destination; kwargs...) =
    compare_sif(resultfile,l1bfile,idpfile,destination,SIF_771;kwargs...)

if abspath(PROGRAM_FILE) == @__FILE__
    no_spectra = !isempty(ARGS) && first(ARGS) == "--no-spectra"
    arguments = no_spectra ? ARGS[2:end] : ARGS
    length(arguments) == 4 || error("usage: compare_771.jl [--no-spectra] RESULT.nc L1B.h5 IDP.h5 NEW_DIRECTORY")
    # Keep orbit output when an official wavelength grid cannot be verified.
    compare_771(arguments...;spectra=!no_spectra,strict=!no_spectra)
end
