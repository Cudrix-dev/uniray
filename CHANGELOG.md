# Changelog

## Unreleased

- Added an opt-in NVIDIA OptiX backend with hardware triangle GAS traversal, analytic intersection programs, per-environment TLAS refit, dynamic geometry, static filters, rich Torch outputs, and caller-stream execution.
- Added a Python/Torch-ABI-independent prebuilt OptiX manylinux wheel, source/JIT fallback, manifest diagnostics, and `uniray compile` / `smoke-test` backend selection.
- Added OptiX/Warp parity tests and a reproducible uniray/mujoco-warp OptiX correctness and throughput benchmark.

## 0.2.1 - 2026-12-14

- Added a native Apple Metal backend selected by `device="mps"` or `backend="metal"`, with zero-copy Torch MPS tensors, analytic primitives, two-level static mesh BVHs, parallel device refit, dynamic geometry, filters, rich outputs, and cold-path rebuild.
- Added prebuilt Apple-silicon Metal wheels for CPython 3.11–3.13, exact Python/Torch/platform manifest validation, a user-level JIT cache, and the `uniray info`, `uniray compile`, and `uniray smoke-test` installation tools. Other environments retain the source/JIT path.
- Split the ABI-independent Metal core into a versioned C ABI dynamic library, keeping a thin CPython/PyTorch bridge and validating the core ABI during prebuilt loading.
- Split Warp implementation files under `uniray.backends.warp` while preserving the legacy import shims; added shared BVH construction and Torch validation/output policies.
- Optimized Warp batch ray tracing with specialized normal-free and normal kernels, direct shared-ray indexing, cached full-batch environment IDs, isolated selected-environment mappings, SAH mesh BVHs, and lean grid launches.
- Reserved a fail-closed HIP backend and documented the shared native CUDA/HIP architecture and per-profile CUDA migration criteria.
- Added `uniray[metal]`, Metal/Warp numerical parity tests, backend-neutral BVH tests, and sync-scoped MPS and CUDA/mjwarp benchmarks.

## 0.2.0 - 2026-12-12

- **Breaking:** made the ray caster GPU-resident and tensor-only. Removed NumPy `update_pose()`, `update_geometry()`, `trace()`, host result buffers, and the host capability flags; the public runtime is `bind_pose_layout()` / `update_pose_tensor()` / `update_geometry_tensor()` / `trace_tensor()`.
- Migrated to UniSim's neutral perception names and package paths: `GeomType`, `MeshDescription`, `PoseTensorView`, `SiteFrameDescription`, `geom_type`, and `unisim.perception.ray_query`.
- Kept `RayGeometryState` only as a cold-path descriptor; runtime geometry updates use `RayGeometryTensorView` on the caller's device and stream.
- Raised the runtime dependency to `unisim-core>=2.10.0` for the tensor-only ray-query contract.
- Raised the `mujoco` extra and dev floor to `mujoco>=4.1.0` and relaxed `motrixsim-core` to `>=1.0.0`, matching UniSim's current MuJoCo and MotrixSim baselines; the dev-only `mujoco-warp` pin moves to `~=4.1.0` to match MuJoCo 4.1.
- Raised `requires-python` to `>=3.11,<3.14` and removed the Python 3.10 classifier (Motphys/UniLab#2722). Ruff and mypy target Python 3.11, and CI tests on Python 3.11.
- Updated the `motrix` extra from `motrixsim-core==0.10.1` (cp310-only wheels) to `motrixsim-core==1.0.0` and added it to the default dev group so CI exercises the MotrixSim profile.

## 0.1.1 - 2026-10-31

- Renamed the Python namespace and import package to `uniray`, including the source directory, build module, workflows, tests, examples, and documentation.
- Moved the MuJoCo, MJWarp, and MotrixSim cold-path adapters under `uniray.backends` and updated every public import path.
- Added the adapted UniSim contract as the `third_party/unisim` submodule for local and CI testing.
- Depends on `unisim-core>=2.3.0`, which registers the `uniray` ray-caster identity.

## 0.1.0 - 2026-10-26

- Initial PyPI release of `uniray`, the Warp-accelerated ray caster plugin for the UniSim ray-query contract.
- Ships the NumPy and Torch-native caster profiles, including shared/per-environment ray batches, caller-stream tensor execution, persistent tensor outputs, static filters, inclusive minimum distance, optional world-space normals, and hit/geom/body outputs.
- Includes primitive, static mesh, hfield, MuJoCo batch, MJWarp, and Motrix descriptor profiles where their optional runtimes are installed.
- Adds per-environment primitive sizes, local geom transforms, optional-slot enablement, and immutable mesh-asset selection without vertex streaming.
- Depends on `unisim-core>=2.2.0`; Warp, MuJoCo, Motrix, and visualization runtimes remain optional extras.
