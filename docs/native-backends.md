# Native backend architecture: Metal, CUDA, and HIP

## Why native Metal

The Warp backend owns the public UniSim semantics, but Warp does not provide an
Apple Metal runtime. The Metal backend therefore implements the same lifecycle
and numerical behavior directly with Metal compute and PyTorch MPS storage. It
does not use a NumPy round trip, a hidden contiguous copy, or a CPU ray-cast
fallback.

Select it explicitly:

```python
caster = uniray.create_ray_caster(
    num_envs=256,
    num_rays=512,
    collision=collision,
    backend="metal",  # or device="mps" with backend="auto"
    device="mps",
)
```

Matching native wheels load both libraries directly. Other environments compile
them lazily on caster creation and require Xcode command-line tools, PyTorch
with MPS, and Ninja; install the `uniray[metal]` extra. Metal shader compilation
also happens on this cold path through `Metal.framework`.

### ABI boundary

`libuniray_metal.dylib` owns devices, pipelines, persistent scene/BVH buffers,
and kernel dispatch. Its public entry points in `_native/metal/core.h` are a
versioned C ABI built only from scalar values, byte views, and opaque Metal
buffer/encoder pointers. `_native/metal/core.mm` includes neither Torch nor
pybind11 and can be compiled, loaded, and initialized independently.

The much smaller `binding.mm` is the only PyTorch ABI-specific component. It
validates MPS tensors, extracts their `MTLBuffer` and byte offset, obtains the
current MPS command encoder, and synchronizes at existing cold-path boundaries.
This keeps zero-copy tensor and caller-stream semantics while isolating the
Python/Torch compatibility matrix from the ray-casting core. CUDA and HIP can
use the same separation: an ABI-independent native core plus a thin Torch stream
adapter.

## Shared semantic and data contracts

`uniray.bvh` builds deterministic flat arrays on the cold path:

- `lower` / `upper`: `float32[node, 3]`, indexed by **node**, not primitive;
- `links`: `int32[node, 4]` = left, right, parent, primitive;
- `leaf_nodes`: public primitive ID to node index;
- mesh triangle indices and node child/primitive indices are global after asset
  concatenation.

`uniray._native.include.uniray.geometry.h` contains only scalar math, vector /
matrix types, analytic intersections, triangle intersection, normals, and AABB
tests. It has no Metal runtime dependency and uses the C++ subset accepted by
Metal, CUDA, and HIP. This is the narrow-phase sharing boundary; backend files
own address spaces, atomics, launch configuration, streams, and tensor interop.

Both Metal and future native backends use the same stages:

1. write caller-owned body poses into persistent state;
2. optionally write per-environment dynamic geometry;
3. compute world geom transforms and leaf AABBs;
4. clear arrival counters and refit top-level nodes in parallel;
5. validate environment rows and trace rays into persistent outputs.

Environment ID errors are device-side and reported at the next cold-path
boundary, matching the asynchronous CUDA policy. `min_distance` is inclusive,
`max_distance` exclusive, equal-distance geom ties choose the lower geom ID,
miss distances equal `max_distance`, miss IDs are `-1`, and normals face against
the incoming ray. Mesh normals are geometric face normals.

## Metal acceleration structure

The top level has one set of bounds per environment and shared topology. Its
host-built median tree is immutable until `rebuild`; pose and geometry updates
refit it on device. One GPU thread starts at each leaf. An arrival counter makes
the second child refit the parent, so internal nodes are processed without a
host readback or one-thread-per-environment serial tree walk.

Each immutable mesh asset has its own bottom-level triangle BVH, built once at
materialize/rebuild. Mesh vertices cannot stream per frame. Dynamic geometry
can switch between already materialized mesh assets, disable slots, and change
sizes/local transforms exactly as in Warp.

Traversal uses a fixed 64-entry stack and shrinks the AABB cutoff after every
better hit. Shared rays are read directly with an indexing flag rather than
expanded into an `(env, ray, 3)` staging buffer. Optional outputs are written
only when requested. The bridge encodes work into PyTorch's current MPS stream
and accounts for tensor storage offsets and validated packet strides.

## Local Metal measurements

The following results were measured on the local Apple `arm64` machine with
PyTorch 2.15.0, 256 environments, 512 rays per environment (131,072 rays), and
20 timed iterations. They are **synchronization-scoped end-to-end** timings:
Python dispatch plus MPS completion, not isolated GPU-kernel or CUDA-event
timings. Throughput uses the arithmetic mean.

| Profile | Normal output | Pose update / refit | Mean | Median | Mean throughput |
| --- | --- | --- | ---: | ---: | ---: |
| Analytic primitives | No | No | 0.380 ms | 0.290 ms | 344.7 M rays/s |
| Analytic primitives | Yes | Yes | 0.480 ms | 0.400 ms | 272.9 M rays/s |
| Two-level mesh BVH | No | No | 0.646 ms | 0.375 ms | 202.9 M rays/s |

These numbers establish a reproducible local baseline only. They must not be
compared directly with published Warp/RTX 4090 figures, which use different
hardware and timing boundaries. Run `benchmarks/bench_metal.py` to reproduce
or extend the matrix.

## Should NVIDIA move from Warp to native CUDA?

**Architecturally, yes for the long term; unconditionally for performance, no.**
A native CUDA implementation can use the same geometry header, BVH arrays,
public caster validation, result cache, and stage ordering as Metal/HIP. That
removes Warp DSL differences and gives direct control over launch fusion,
memory layout, CUDA graphs, stream capture, profiling, and specialized kernels.
It also avoids maintaining a separate semantic implementation for every new
query feature.

Performance must be decided by measurements, not by the language choice:

| Workload | Native CUDA potential | Main risk |
| --- | --- | --- |
| Analytic primitives | Fewer framework abstractions, easier fusion and specialization | A custom BVH may not beat Warp's tuned traversal |
| Static/shared meshes | Exact control of two-level layout and ray scheduling | Warp mesh BVHs are already highly optimized |
| Dynamic pose/refit | Custom refit/build policy and stream/graph integration | Rebuild quality and atomic overhead can dominate |
| Rich outputs/filters | Fuse optional work and avoid generic dispatch overhead | More kernels alone do not guarantee lower latency |

Recommended adoption sequence:

1. Keep Warp as the default CUDA/CPU reference and conformance oracle.
2. Add `backends/cuda` and `_native/cuda` using the shared arrays/header.
3. Validate every existing semantic test before benchmarking.
4. Measure primitives, shared meshes, hfields, and dynamic refit separately with
   CUDA events and end-to-end caller-stream timings.
5. Enable native CUDA by default only for profiles that win without semantic or
   memory-regression; otherwise keep Warp for that profile.

A direct rewrite done before this comparison would add maintenance cost and
could regress mesh performance. The new structure makes the rewrite incremental
rather than a disruptive second project.

## NVIDIA OptiX backend

Select the OptiX implementation explicitly with `backend="optix"` and a CUDA
device. It uses the same public caster validation, result cache, geometry math,
and caller-stream contract as Warp. The ABI-independent `libuniray_optix.so`
core accepts raw CUDA pointers through a C ABI, so there is no PyBind/Torch ABI
component. The manylinux wheel packages a prebuilt core and PTX shared by all
supported Python versions. The universal wheel falls back to an `nvcc` build on
first use; OptiX 9.0 SDK headers are packaged under `_native/optix/include`.
`uniray info` reports the selected source and compatibility, and
`UNIRAY_REQUIRE_PREBUILT=1` disables the JIT fallback for release verification.

Mesh assets have immutable hardware triangle GASes. Each analytic geom has a
small custom-primitive GAS and an OptiX intersection program; planes are
intersected directly in ray generation because they are infinite. Every
environment owns a TLAS over its mesh and analytic instances. Pose updates
rewrite instance transforms and refit those TLASes without allocation or host
readback. Geometry updates also refit analytic AABBs and rebuild TLASes to allow
mesh-asset switches. Any-hit programs apply filters and the contract's
inclusive minimum, exclusive maximum, and lower-geom-ID equal-distance tie
rule.

This structure favors static/shared mesh tracing and repeated queries between
pose changes. A scene with `E` environments currently requires `E` OptiX TLAS
update calls per pose update, so dynamic pose/refit can be slower than Warp even
when tracing alone is faster. Keep Warp as the default and choose OptiX per
workload after measuring `benchmarks/bench_optix.py`; do not assume that using
RT cores improves every profile.

The benchmark checks hit masks, geom IDs, and distances against
`mujoco_warp.rays` before timing and asserts that its requested backend did not
fall back. Its `warp-optix` 0.3/OptiX 9.1 path requires Python 3.12 and an R590
or newer driver. `--mjwarp-backend warp` provides the equivalent Warp-BVH
control, while `--skip-mjwarp` measures uniray alone.

## AMD HIP backend

On Linux, install ROCm PyTorch and `uniray[hip]`, then select
`backend="hip", device="cuda:0"`. ROCm uses PyTorch's `cuda` device names.
Warp remains the default on Linux.

HIPRTC compiles the kernels for the selected GPU on first use. The backend
uses PyTorch storage and the caller's current stream. It packs mesh BVHs into
32-byte nodes for stackless traversal and refits scene bounds on the device.

Run `uniray smoke-test --backend hip` to check the installation. From a source
checkout, run `python -m benchmarks.bench_hip` to time queries with and without
pose updates.

## UniSim capability compatibility

`unisim-core 2.10.0` validates only `cpu` and `cuda` capability labels. The Metal
caster uses a small `RayCasterCapabilities` subclass that extends only the
device-label grammar to `mps` and preserves the other profile invariants. This
compatibility subclass should be removed after UniSim formally accepts MPS.
