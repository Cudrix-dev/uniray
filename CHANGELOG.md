# Changelog

## 0.3.0 - 2026-12-15

- Added an opt-in NVIDIA OptiX backend with hardware triangle GAS traversal, analytic intersection programs, per-environment TLAS refit, dynamic geometry, static filters, rich Torch outputs, and caller-stream execution.
- Added a Python/Torch-ABI-independent prebuilt OptiX manylinux wheel, source/JIT fallback, manifest diagnostics, and `uniray compile` / `smoke-test` backend selection.
- Added OptiX/Warp parity tests and a reproducible uniray/mujoco-warp OptiX correctness and throughput benchmark.
- Implemented the UniRay half of the UniSim perception co-design (unilabsim/unisim#632); see [docs/perception-codesign.md](docs/perception-codesign.md) for the impact assessment. Requires a `unisim-core` that carries the public projections.
- Added `uniray.UNISIM_PERCEPTION_CONTRACT_VERSION` (`1`), the perception contract version the package is built against; the UniSim plugin factory refuses a plugin built against another version.
- Added `tests/test_perception_conformance.py`: UniSim's frozen reference consumer and contract vectors (`assert_perception_stack_conformance`) run with the real UniRay caster over the reference producer on CPU, MuJoCo (`HOST_BRIDGE` packet published to CUDA), MJWarp (`DEVICE_RESIDENT` aliased pose view), and Motrix, covering body order, quaternions, static and dynamic rows, selected rows, reset, rebuild, device, and close.
- Declared `RayCasterCapabilities.supports_rebuild=True` on `WarpRayCaster` and `MetalRayCaster`, which already implement the cold-path `rebuild`.
- **Changed:** the three native builders (`uniray.backends.mjbatch`, `mjwarp`, `motrix`) no longer hold a private copy of the scene conversion. Each validates its model and delegates to the public UniSim projection of its engine, so a builder returns the descriptor the matching UniSim backend serves, and geometry the projection refuses is reported as `UnsupportedCapabilityError`. A `unisim-core` without the projections raises `OptionalDependencyError` naming the upgrade. Removed the private duplicates (`_ModelSceneData`, `_build_collision_description`, `_extract_meshes`, `_triangulate_hfield`, `_scene_data_from_*`, and the shape-code tables).
- **Changed (descriptor contents):** only collision geoms are projected (a geom with `contype == conaffinity == 0`, or one Motrix marks visual-only, is no longer raycast); bodies carry their public names (`world`, a named body's own name, `body_<i>` for an unnamed body, `body_<i + 1>` for Motrix link `i`) instead of `body_<i>` everywhere; `geom_names`, `geom_tags`, and `body_parent_ids` are filled; asset IDs are `mujoco:mesh:<name>` / `mujoco:hfield:<name>` (the index for a nameless Warp model) and `motrix:hfield:<name>` instead of `mesh:<i>`. Read `collision.scene.body_names` for the pose order; the caster's hit distances are unchanged.
- **Changed (plane size):** the MuJoCo builders carry a plane's size as the model spells it instead of zeroing it. The contract plane is infinite and the caster ignores the size.
- **Changed (Motrix):** a heightfield is projected as the double-sided top surface the engine's ray test reads, without the skirt walls the old build added, so a side ray below the surface misses as it does in the engine (measured against `raycast_closest` on 165 rays from above, below, and every side). A finite `Shape.Plane` is served as the infinite plane, which is how the engine raycasts it, instead of failing closed. A scene without a body is a world-only axis.
- Raised the runtime dependency from `unisim-core>=2.10.0` to `unisim-core~=2.11.0`, the release that publishes the public projections and the perception co-design contract this package is built against. The `third_party/unisim` submodule is pinned to the UniSim 2.11.0 release commit, and the release workflow's wheel metadata check expects the new specifier.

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
