# Conformance and correctness evidence (#299)

This page records the correctness sweeps, contract semantics, hot-path
audits, and segmented timings for the mjbatch Warp ray caster
(`WarpRayCaster`). Everything listed here is enforced by tests under
`tests/` or reproducible via `benchmarks/bench_mjbatch.py`. The mjwarp (#300)
and motrix (#301) profiles — the same descriptor and caster sourced from a
`mujoco_warp.Model` or a `motrixsim.SceneModel` — are documented in
[docs/backends.md](backends.md).

## Numeric tolerances

The caster computes in float32 on device; the CPU reference
(`mujoco.mj_ray`) is float64. All sweeps use the fixed tolerance
**`ATOL = 1e-4`** on hit distances, with strict hit/miss and nearest-geom-id
agreement (a geom-id mismatch is only accepted when both backends report tied
distances within tolerance). Primitive normal parity uses `mju_rayGeom` with a
fixed `1e-3` component tolerance; exact shared-edge rays are excluded because
either adjacent face normal is geometrically valid.

| Sweep | Rays | Worst observed \|Δt\| | Tolerance |
|---|---|---|---|
| Primitive scene, 6 random freejoint poses × 2 envs (`tests/test_conformance_primitives.py`) | 6144 | 5.16e-05 | 1e-4 |
| Capsule/cylinder rotated axes, 2000 random rays (mirrors MuJoCo-LiDAR's `test_warp_backend_capsule_cylinder_match_cpu`) | 2000 (73 hits, misses agree) | 4.31e-06 | 1e-4 |
| Static meshes (triangulated UV sphere + tetrahedron, `tests/test_conformance_mesh.py`) | 1024 (654 hits, misses agree) | 1.72e-06 | 1e-4 |
| Primitive normals vs `mju_rayGeom` | 6144 hits + 2000-ray capsule/cylinder sweep | 1.0e-3 component tolerance | 1e-3 |
| Mesh/hfield face normals vs public descriptor geometry | 1 known face each | 2e-4 / 1e-5 | 2e-4 / 1e-5 |

Measured on warp-lang 1.17.0 / mujoco 3.14.0 / RTX 4090.

## CPU reference adjustments

`mujoco.mj_ray` is not exactly the contract reference, so the sweeps compare
against a contract-faithful CPU reference (`_cpu_reference` in
`tests/test_conformance_primitives.py`):

- `mj_ray` has no cutoff; hits beyond `max_distance` are misses under the
  contract and are clipped accordingly in the reference.
- `mj_ray` only reports plane hits approached from the upper (+normal) side
  and treats a nonzero plane size as a finite grid. The contract plane is the
  **infinite, double-sided** local `z = 0` plane (as in `FakeRayCaster`), so
  the reference adds an analytic double-sided plane for world-attached plane
  geoms.

## Known-semantics resolutions

Pinned by `tests/test_known_semantics.py`:

1. **Rays originating inside a primitive** report the forward *exit*
   distance, matching `mujoco.mj_ray`. uniray deliberately deviates from the
   upstream MuJoCo-LiDAR kernels here (they reported 0.0): sphere/box/
   ellipsoid use the far root, and the capsule is intersected as the cylinder
   side plus cap spheres restricted to their exposed hemispheres
   (`|z| >= half_length`) — the upstream flat cylinder caps are interior
   planes of a capsule, and unclamped cap-sphere roots report interior points
   for inside-origin rays.
2. **Planes are infinite and double-sided** per the contract, even when a
   `RaySceneDescription` carries a nonzero plane size (sizes are zeroed when
   the device descriptor is built). `mj_ray`'s finite-grid, single-sided
   plane behavior is a documented difference, not a bug.
3. A surface exactly at `max_distance` reads as a miss: the trace kernel
   accepts `t < max_distance` strictly (pinned boundary convention).

## Lifecycle and semantics coverage

`tests/test_lifecycle.py` and `tests/test_semantics.py` pin: the exact miss
convention (`distance == max_distance`, `hit == False`, `geom_id`/`body_id`
`-1`), cutoff behavior, selected rows (`env_ids`), shared and per-env ray
profiles, batch shape validation, double-materialize/closed-caster failures,
`close()` idempotence, result-buffer view-reuse (`distance`/`hit`/`geom_id`
are views into reused caster-owned buffers; `hit_point`/`body_id` are fresh
per call), empty selections, and zero-geom scenes (all-miss).

`tests/test_rich_queries.py` pins the #472 rich-query path: a public
`RayCollisionDescription` materializes without a backend-specific builder, static tags
and `min_distance` select the nearest valid hit behind a rejected candidate,
host/tensor normals agree, and a two-layer mesh returns the second surface when
the first lies below `min_distance`. Native primitive normals are checked
against `mju_rayGeom`; known mesh and hfield faces check the public descriptor's
geometric face normal. `tests/test_hfield.py` adds the same
filter/minimum-distance/normal host-tensor parity on a public hfield descriptor.

## Hot-path audits

`tests/test_hotpath.py` proves, as executable tests:

- **No MuJoCo on the hot path**: in a subprocess, after materialize the
  `mujoco` module is removed from `sys.modules`, blocked on the meta path,
  and `uniray.backends.mjbatch.build_collision_description` is poisoned to raise;
  a 10-iteration `update_pose`/`trace` loop still succeeds. No `MjData`
  access and no XML parsing can occur.
- **No descriptor/BVH/mesh rebuilds, no unbounded allocation**: `wp.Bvh` is
  constructed exactly once at materialize (and `wp.Mesh` once per unique
  mesh); spies on `wp.array`/`wp.zeros`/`wp.empty`/`wp.full`/`wp.Bvh`/
  `wp.Mesh` count **zero** calls across 25 `update_pose` + `trace`
  iterations after warmup, and a spy on `WarpRayCaster.rebuild` proves the
  hot path never invokes the cold-path rebuild. Bounded per-call host-side
  NumPy work (input validation/staging, `hit_point`/`body_id` computation)
  is by design.
- The hot-path iteration also requests normals, applies a static geom filter,
  and sets `min_distance`; after the first filter mask upload, the same zero
  allocation/rebuild invariant holds.

## Dynamic per-row geometry (#479)

`WarpRayCaster` implements both host and tensor geometry sync. Public state is
aligned to `RayCollisionDescription.geom_names` and carries per-row primitive
sizes, local geom transforms, optional-slot masks, and public mesh-asset IDs.
The Warp kernels update geom world transforms and per-environment AABBs, then
refit the BVH on the caller's ordering boundary. Mesh vertices remain static
assets; only which immutable mesh asset a geom row uses can change without a
rebuild. `tests/test_dynamic_geometry.py` checks host/tensor size parity and
optional-slot disablement.

## Hfield support (#2)

Hfield geoms are triangulated once at descriptor build by the UniSim
projection (`unisim.backend.mujoco_projection.hfield_triangles`; its
closed-solid strategy is adapted from MuJoCo-LiDAR's `_build_hfield_mesh`)
and bound as static meshes, so the runtime geom-pose transform applies
unchanged. The solid is the exact closed solid `mj_rayHfield` intersects
(mujoco 3.14
`src/engine/engine_ray.c`): the top surface grid (`z = elevation * z_scale`,
same per-cell diagonal as the engine), the four skirt walls of the elevation
box clipped below the boundary surface line (z from 0 up to the edge
heights), and the full base box (z in `[-base_depth, 0]`, including the
interior-facing top at z = 0, replicating the engine's base-box hit for
inside-base rays). MuJoCo's XML parser stores `hfield_data` with the first
elevation text row at +y; the triangulation reads the compiled
`hfield_data` exactly as the engine does. The Motrix projection triangulates
the same grid as its double-sided top surface only, which is what the Motrix
ray test reads ([docs/backends.md](backends.md)).

`tests/test_hfield.py` sweeps 512 rays in three families — from above, from
the sides at all heights (skirt walls), and from below the base (bottom
face) — against `mujoco.mj_ray`: **zero hit-mask mismatches, worst |dt|
6.0e-07** at the shared `ATOL = 1e-4` (a 20k-ray exploratory sweep over a
second terrain peaked at 8.5e-06). A second test attaches the hfield geom to
a freejoint body and verifies pose sync on both env rows. Because the
triangulation matches the engine's solid, the tolerance is the float32
device tolerance, not an approximation budget. Hfield throughput vs
mujoco-warp is benchmarked in docs/benchmark-mjwarp.md (including the
finding that mujoco-warp's BVH ray mode covers only the hfield top surface);
the segmented hfield timings are in the table below.

The public hfield descriptor test additionally verifies tensor/host parity for
distance, hit, geom ID, and finite unit normals under a static filter and
`min_distance=0.05`.

## Explicit rebuild path (#2)

The contract requires a second `materialize` to fail, so scene replacement
goes through `WarpRayCaster.rebuild(collision=... | scene=...)`, with
`uniray.backends.mjbatch.rebuild_caster_from_model(caster, mj_model)` as the
MjModel convenience. Cold-path semantics: all scene-dependent device arrays,
wp.Mesh objects, and the BVH are reallocated/rebuilt (`num_bodies` and
`num_geoms` may change); the fixed `(num_envs, num_rays)` batch buffers are
untouched, and body poses reset to identity. `tests/test_rebuild.py` pins:
geom size/local-pose randomization tracked against `mj_ray` on the mutated
model (`ATOL = 1e-4`), mesh replacement plus scene shape change,
scene-only rebuild reusing the bound descriptor's mesh data, identity-pose
reset, and the validation surface (exactly-one-of, materialized-first,
closed, descriptor mismatch, wrong caster type). Rebuild-path timings (full
rebind with a changed mesh, scene-only randomization, post-rebuild trace
parity, and an amortized rebuild-every-100-traces figure) are measured by
`benchmarks/bench_rebuild.py` and recorded in docs/benchmark-mjwarp.md.
Both native casters declare `RayCasterCapabilities.supports_rebuild`, which
`unisim.perception.PerceptionStack` negotiates before it rebuilds.

## Perception co-design conformance (#632)

`tests/test_perception_conformance.py` runs UniSim's frozen reference
consumer and contract vectors — the same functions UniSim runs against its
own backends — with the real UniRay caster:

- `uniray.UNISIM_PERCEPTION_CONTRACT_VERSION` equals
  `unisim.PERCEPTION_CONTRACT_VERSION`; the UniSim plugin factory refuses a
  plugin built against another version.
- `assert_perception_stack_conformance` binds a `PerceptionStack` over the
  reference producer (`FakeBackend`, CPU), MuJoCo (`HOST_BRIDGE`, a CPU packet
  published to a CUDA caster), MJWarp (`DEVICE_RESIDENT`, an aliased
  device-resident pose view, no transfer), and Motrix (its compiled scene).
  The vectors cover body order, the quaternion convention, static and dynamic
  rows, selected rows, reset, rebuild, the device declaration, and close.
  There is no engine branch in the test beyond building each backend.
- The engine slices need their optional runtimes (`mjbatch` for the MuJoCo
  backend, `mujoco_warp`, `motrixsim`) and a CUDA device; without them they
  skip, as the CI-skip discipline below requires.

The builders themselves delegate to the UniSim projections and hold no
engine-to-contract conversion; [docs/backends.md](backends.md) lists what a
descriptor carries.

## Runtime measurement boundary

The current runtime is tensor-only. There is no host readback or host-side
ray/pose update path to time. Performance acceptance uses `trace_tensor`
end-to-end measurements and explicitly scoped native-kernel measurements;
host-device copies and implicit synchronizations are excluded from the render
hot path. The former host-profile segmented table has been removed rather
than presented as a property of the current implementation.

## Rich-query tensor performance (#472)

`benchmarks/bench_rich_queries.py` fixes the device, Warp version, batch,
distance window, geometry profile, normal request, and filter density. It
reports sync-scoped intersection-kernel launch time separately from
end-to-end `trace_tensor` (it is not a pure CUDA-event kernel measurement);
literal continuation is disabled because #472 uses nearest-valid-hit semantics.
This is a fixed-profile regression measurement, not a throughput or convergence
claim.

Recorded on RTX 4090, Warp 1.17.0, CUDA Toolkit 12.9, batch 256×512,
`max_distance=10.0`, `min_distance=0.1`, 20 timed iterations:

| geometry | geoms | normal | filter density | intersection kernel (ms) | `trace_tensor` e2e (ms) | hit fraction |
|---|---:|---|---:|---:|---:|---:|
| primitives | 6 | false | 1.0 | 0.069 | 0.142 | 1.000 |
| primitives | 6 | false | 0.5 | 0.229 | 0.131 | 1.000 |
| primitives | 6 | true | 1.0 | 0.091 | 0.144 | 1.000 |
| primitives | 6 | true | 0.5 | 0.149 | 0.139 | 1.000 |
| shared-mesh | 5 | false | 1.0 | 0.534 | 0.696 | 1.000 |
| shared-mesh | 5 | false | 0.5 | 0.383 | 0.384 | 1.000 |
| shared-mesh | 5 | true | 1.0 | 0.491 | 0.665 | 1.000 |
| shared-mesh | 5 | true | 0.5 | 0.325 | 0.458 | 1.000 |
| hfield | 1 | false | 1.0 | 0.270 | 0.328 | 1.000 |
| hfield | 1 | false | 0.5 | 0.265 | 0.476 | 1.000 |
| hfield | 1 | true | 1.0 | 0.269 | 0.333 | 1.000 |
| hfield | 1 | true | 0.5 | 0.416 | 0.348 | 1.000 |

## CI-skip discipline

GPU/runtime tests skip cleanly when warp, mujoco, or CUDA are absent:
`tests/test_ci_skip.py` runs the whole suite in a subprocess with `warp` and
`mujoco` blocked on the meta path (raising `ModuleNotFoundError`, what a
genuinely missing package produces and what `pytest.importorskip` keys on)
and asserts the run passes with skips instead of failures. The pure contract
and import-boundary tests always run.

## Known limitations

- float32 device math; worst observed distance error 5.2e-05 on the
  primitive sweep (tolerance 1e-4).
- Normals are optional (`supports_tensor_normal`); mesh normals are geometric
  face normals, not smooth normals.
- Per-frame dynamic meshes (vertex streaming without a rebuild) fail closed;
  mesh/hfield data changes require the explicit cold-path rebuild.
- Hfield ray hits match `mj_rayHfield`'s solid model, which includes the
  base box and skirt walls; terrain rendered top-surface-only elsewhere may
  differ below the boundary surface line.
- The default device is `cuda:0` when a CUDA device is present, else `cpu`;
  both paths are exercised (GPU for the full suite, CPU verified separately).
