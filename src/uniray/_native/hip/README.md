# HIP kernels

HIPRTC compiles `kernels.hip` with `include/uniray/geometry.h`. Keep the
`TraceParams` and `TensorLayout3` layouts in sync with `backends/hip/native.py`.
The last launch argument is the element count, supplied by `Module.launch`.

The cold path builds immutable mesh BVHs and shared scene topology. A leaf
thread publishes its bounds before incrementing the parent arrival counter.
The second arriving child merges both bounds and proceeds upward. Traversal
uses a fixed-size stack for each BVH level.
All allocation and launch ordering follows the caller's Torch stream.

See [HIP setup and measurements](../../../../docs/hip.md).
