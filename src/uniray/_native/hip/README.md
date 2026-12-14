# HIP backend reservation

HIP shares `include/uniray/geometry.h` and the flat `BvhData` / `MeshDeviceData`
layout with Metal. The intended implementation stages are:

1. `__global__` pose, geometry, AABB, arrival-counter refit, validation, and trace kernels.
2. HIP atomic refit with the same parent/child links and fixed traversal stack.
3. Torch HIP tensor pointers and `hipGetCurrentStream` integration without copies.
4. Deferred environment-ID validation on an explicit cold-path boundary.
5. Cross-backend numerical conformance and separately scoped GPU-event benchmarks.

The Python entry point is deliberately fail-closed. No placeholder class claims
HIP capabilities and no silent CPU fallback is allowed.
