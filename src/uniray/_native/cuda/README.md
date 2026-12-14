# Native CUDA migration boundary

A future CUDA backend should include `include/uniray/geometry.h`, consume the
same host-built flat BVH arrays, and implement the Metal-equivalent stages with
CUDA kernels and the caller's current Torch CUDA stream.

Do not fork the public lifecycle, output conventions, or narrow-phase math.
Keep Warp available as the conformance oracle and default until per-profile
CUDA-event and end-to-end benchmarks demonstrate no regression. See
`docs/native-backends.md` for the performance/adoption decision.
