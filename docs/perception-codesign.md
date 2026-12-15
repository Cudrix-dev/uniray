# Impact assessment: UniSim × UniRaster × UniRay perception co-design (#632)

The decision lives in UniSim:
[ADR — UniSim × UniRaster × UniRay Perception Co-Design](https://github.com/unilabsim/unisim/blob/main/docs/en/adr-perception-codesign.md).
This page is the UniRay half of the M0 assessment: what the decision keeps,
changes, and removes in this repository, what a caller sees, and how to
migrate. The user guide of the boundary is UniSim's
[perception co-design](https://github.com/unilabsim/unisim/blob/main/docs/en/perception-codesign.md).

## What the decision says for a plugin

UniSim owns the conversion from physics-engine state to the perception
contracts. A plugin is engine-agnostic: it consumes a detached scene on the
cold path and a caller-owned pose view on the hot path, never a native model.
Render and ray read one body-pose plane, `SimBackend.bind_body_pose()`.
`PerceptionStack` is the frozen reference consumer, the canonical scene and
its vectors are the shared test core, and `PERCEPTION_CONTRACT_VERSION`
versions the plugin contract.

## Kept

| Interface | Why |
| --- | --- |
| `RayCaster` runtime: `materialize` → `bind_pose_layout` / `update_pose_tensor` → `trace_tensor` → `close` | The plugin contract itself; a caster already reads only a `PoseTensorView` |
| Device-resident kernels, BVH, persistent outputs, rich queries (`geom_id`, `body_id`, normals, filters, `min_distance`) | Hot-path behaviour is outside the decision |
| Dynamic per-row geometry (`update_geometry_tensor`) | A cold-path descriptor plus a caller-owned tensor view; no engine model involved |
| `uniray.backends.{mjbatch,mjwarp,motrix}.build_collision_description`, `create_ray_caster`, `rebuild_caster_from_*` | The entry points for a caller that holds a native model and no backend keep their names, signatures, and return types |
| `RayCaster.rebuild(collision=... | scene=...)` on both native casters | Already the cold-path scene replacement the contract names |

## Changed

| Interface | Change |
| --- | --- |
| Every native builder | Validates its model and delegates to the public UniSim projection of its engine (`ray_collision_from_mujoco_model`, `ray_collision_from_mujoco_warp_model`, `ray_collision_from_motrix_scene`). Geometry the projection refuses is reported as `UnsupportedCapabilityError`; a `unisim-core` without the projections raises `OptionalDependencyError` naming the upgrade |
| `RayCasterCapabilities.supports_rebuild` | Declared `True` by `WarpRayCaster` and `MetalRayCaster`, which implement `rebuild`; `PerceptionStack` negotiates it before a rebuild |
| `uniray.UNISIM_PERCEPTION_CONTRACT_VERSION` | Declared (`1`); the UniSim plugin factory refuses a plugin built against another version |
| `tests/test_perception_conformance.py` | Runs UniSim's `assert_perception_stack_conformance` with the real caster over the reference producer, MuJoCo, MJWarp, and Motrix |

## Removed

UniRay no longer holds a second copy of the scene conversion. The private
duplicates of the MuJoCo projection are gone:

- `uniray.backends.mjbatch._ModelSceneData`, `_MeshData`,
  `_build_collision_description`, `_extract_meshes`, `_triangulate_hfield`,
  `_nondegenerate_faces`, and the MuJoCo geom-code table;
- `uniray.backends.mjwarp._scene_data_from_mjwarp` and
  `uniray.backends.motrix._scene_data_from_motrix` with its shape-code
  tables.

They were private names, so no public import changes. The heightfield
triangulation the MuJoCo sweeps validated now lives once, in UniSim
(`unisim.backend.mujoco_projection.hfield_triangles`); `tests/test_hfield.py`
still pins its 512-ray agreement with `mj_ray`.

## What a caller sees

A descriptor from a builder is now the descriptor the matching UniSim backend
serves, which differs from the old private build in six ways:

1. **Collision geoms only.** A geom with `contype == conaffinity == 0`, or
   one Motrix marks visual-only, is no longer raycast. The old build kept
   every geom, so a visual-only sphere could block a LiDAR ray that the
   engine's own collision world does not contain. If a scene relied on
   hitting visual geometry, give that geometry a collision group.
2. **Public body names.** The world is `world` (was `body_0`), a named body
   keeps its name (was `body_<i>`), an unnamed body stays `body_<i>`, and a
   Motrix link `i` is `body_<i + 1>`. A caller that hard-coded `body_<i>`
   must read `collision.scene.body_names`, which every example and the
   README already do.
3. **Identity.** `geom_names`, `geom_tags` (`mujoco:geom_group:<n>`,
   `motrix:collision_group:<n>`), and `body_parent_ids` are filled, so a
   tag or body filter selects by name instead of by position.
4. **Asset identities.** `mesh:<i>` became `mujoco:mesh:<name>` and
   `mujoco:hfield:<name>` (the index for a nameless Warp model), and a Motrix
   heightfield is `motrix:hfield:<name>`. Rich queries that name an asset
   by its ID must use the new spelling.
5. **A plane's rendering grid.** The MuJoCo build zeroed a plane's size; the
   projection carries it as the model spells it. The contract plane is the
   infinite `z = 0` plane and the caster ignores the size
   (`tests/test_known_semantics.py`), so hit distances do not change.
6. **A Motrix heightfield is its top surface.** The old build closed it with
   skirt walls down to `z = 0`; the Motrix ray test reads the double-sided
   top surface only, so a side ray below the surface that used to hit a wall
   now misses, as it does in the engine
   (`tests/test_motrix.py::test_heightfield_rays_match_the_engine_from_every_side`).
   A finite `Shape.Plane` is served as the infinite plane, which is how the
   engine raycasts it; the old build refused it.

## Dependency and ordering

- The builders need a `unisim-core` that carries the projections. In this
  repository that is the `third_party/unisim` submodule; the pull request of
  this assessment pins it to the UniSim co-design branch and must be re-pinned
  to the merged `main` commit before it merges, after the UniSim pull request.
- `pyproject.toml` keeps `unisim-core>=2.10.0`. The runtime floor is raised
  with the UniSim release that publishes the co-design, in the same release
  change that bumps this package; until then a `unisim-core` without the
  projections fails with a diagnostic that names the upgrade.
- The MuJoCo engine slice of the conformance suite needs the `mjbatch`
  runtime of the MuJoCo backend (the `mujoco` extra of `unisim-core`); without
  it, and without `mujoco_warp` or `motrixsim`, the slice skips.

## Follow-ups outside this repository

- A Motrix render projection, mesh vertex streaming, and per-environment
  scenes remain UniSim follow-ups of #632; the Motrix builder keeps failing
  closed on a collision mesh.
- #614 owns the UniLab read-plan and observation consumer; UniLab is not a
  fourth contract owner.
