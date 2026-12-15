# Native CUDA migration boundary

The OptiX backend in `_native/optix` includes `include/uniray/geometry.h` and
implements the native stages with CUDA kernels, OptiX acceleration structures,
and the caller's current Torch CUDA stream. A future non-OptiX CUDA backend can
consume the same host-built flat BVH arrays.

Do not fork the public lifecycle, output conventions, or narrow-phase math.
Keep Warp available as the conformance oracle and default until per-profile
CUDA-event and end-to-end benchmarks demonstrate no regression. See
`docs/native-backends.md` for the performance/adoption decision.
