function to_backend(::NVIDIA, a)
    throw(ArgumentError("load CUDA in the active Julia environment to select backend=cuda"))
end
