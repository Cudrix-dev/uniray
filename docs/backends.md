# Backend profiles: mjbatch, mjwarp, and motrix (#300, #301, #632)

uniray ships three cold-path profiles that bind the **same** caster,
pose-sync contract, and kernels. None of them converts an engine model into a
descriptor itself: UniSim owns the conversion from physics-engine state to the
perception contracts, and every builder below validates its input and
delegates to the public UniSim projection of its engine (#632). The three
builders are the entry points for a caller that holds a native model and no
backend; a caller that owns a backend binds plugins through
`unisim.perception.PerceptionStack` or `backend.get_ray_collision_description()`
and never builds a descriptor here.

| Profile | Builder | UniSim projection | Input |
|---|---|---|---|
| mjbatch | `uniray.backends.mjbatch.build_collision_description` | `unisim.backend.ray_scene.ray_collision_from_mujoco_model` | `mujoco.MjModel` |
| mjwarp | `uniray.backends.mjwarp.build_collision_description` | `unisim.backend.mjwarp.ray_scene.ray_collision_from_mujoco_warp_model` | `mujoco_warp.Model` (e.g. from `mujoco_warp.put_model`) |
| motrix | `uniray.backends.motrix.build_collision_description` | `unisim.backend.motrix.ray_scene.ray_collision_from_motrix_scene` | `motrixsim.SceneModel` (e.g. from `motrixsim.load_model` / `load_mjcf_str`) |

Because one projection serves the builders and the UniSim backends, a
descriptor built here is the descriptor the matching backend serves. Geometry
the projection cannot read fails closed with
`unisim.errors.UnsupportedCapabilityError`; nothing is dropped or substituted.
Each profile's runtime import (`mujoco` / `mujoco_warp` / `motrixsim`) is lazy
and confined to its module; no engine types appear in the returned objects
(plain NumPy descriptor, plain `unisim.perception.ray_query.RayCaster`).

## What a descriptor carries

- **Collision geoms only.** A geom with `contype == conaffinity == 0` (a
  MuJoCo visual-only geom) or one Motrix marks `visual_only` is not part of the
  collision world and is not projected. Geoms keep their native order.
- **A public body axis.** The world is `world`, a named body keeps its name,
  and an unnamed body takes the alias `body_<i>` (MuJoCo and MJWarp) or
  `body_<i + 1>` for link `i` (Motrix, where the world is not a link). Feed
  poses in the order of `descriptor.scene.body_names`.
- **Identity.** `geom_names` (`geom_<i>` for an unnamed geom), source-qualified
  `geom_tags` (`mujoco:geom_group:<n>` or `motrix:collision_group:<n>`), and
  `body_parent_ids` on the same axis.
- **Assets.** `mujoco:mesh:<name>` and `mujoco:hfield:<name>` (the index when
  a model carries no names), `motrix:hfield:<name>`; deduplicated per asset.
- **A plane's rendering grid.** `geom_sizes` carries MuJoCo's plane size as the
  model spells it. The contract plane is the infinite `z = 0` plane and the
  caster ignores the size (`tests/test_known_semantics.py`).

## mjwarp profile usage

```python
import mujoco
import mujoco_warp as mjw

mj_model = mujoco.MjModel.from_xml_string(SCENE_XML)
mjw_model = mjw.put_model(mj_model)

# Option A: descriptor + the UniSim plugin factory (same as mjbatch).
from uniray.backends.mjwarp import build_collision_description
from unisim.factory import create_ray_caster

collision = build_collision_description(mjw_model)
caster = create_ray_caster("uniray", num_envs=256, num_rays=512, collision=collision)
caster.materialize(collision.scene)

# Option B: one-call convenience (build + create + materialize).
from uniray.backends.mjwarp import create_ray_caster as create_mjwarp_caster

caster = create_mjwarp_caster(mjw_model, num_envs=256, num_rays=512)

# Geometry randomization re-put_model's the mutated MjModel and goes through
# the explicit cold-path rebuild.
from uniray.backends.mjwarp import rebuild_caster_from_mjwarp

rebuild_caster_from_mjwarp(caster, mjw.put_model(mutated_mj_model))
```

`update_pose_tensor`/`trace_tensor`/`rebuild` semantics are exactly the mjbatch
ones; the hot path receives public body-pose tensors and never sees an
`MjModel`, `mjwarp.Model`, or `mjwarp.Data`.

## Bind a caster to a backend instead

The profile builders are for a native model without a backend. With a UniSim
backend the same public code binds the caster for every engine, with no
engine branch:

```python
import unisim
from unisim.perception import PerceptionStack

backend = unisim.create_backend("mjwarp", scene, num_envs=256, body_state_required=True)
report = backend.get_perception_capabilities()
unisim.require_perception_support(report, "body_pose", "ray_collision")

stack = PerceptionStack(
    backend,
    ray_caster=lambda collision: unisim.create_ray_caster(
        "uniray", num_envs=256, num_rays=512, collision=collision, device="cuda"
    ),
    device="cuda",
)
for ctrl in policy:
    backend.step_tensor(ctrl)
    stack.publish()  # one pose-plane read feeds every bound plugin
    hits = stack.ray_caster.trace_tensor(origins, directions, 10.0)
stack.close()
```

The pose plane is `PoseTransfer.ALIASED` on MJWarp, where the caster reads the
backend's device-resident tensors without a transfer, and
`PoseTransfer.PACKED_PACKET` on MuJoCo and Motrix.
`tests/test_perception_conformance.py` runs the frozen contract vectors of
UniSim through this stack for the reference producer, MuJoCo, MJWarp, and
Motrix.

## Parity with mjbatch

`tests/test_mjwarp.py` builds the same static scene (plane + hfield + two
mesh geoms + primitive body) through both profiles and traces identical poses
and rays: hit masks and geom ids are identical and distances agree within
**ATOL = 1e-4** — worst observed |Δt| **0.0** (bitwise identical on the test
scene). The only descriptor difference between profiles is float32 rounding
of the model fields the mjwarp side sources (sizes/local poses ~3e-8), which
the caster's own float32 device conversion absorbs, and the names a Warp model
does not carry. Mesh data, including the triangulated hfield, is bitwise
identical across profiles.

## Device-resident pose boundary

The only runtime lifecycle is `bind_pose_layout` → `update_pose_tensor` →
`trace_tensor`, with Torch/Warp zero-copy pose aliases, device-side
pose/AABB/BVH kernels, persistent Torch outputs, and caller-owned stream/event
ordering. There is no NumPy pose-update or host-readback alternative. Backend
producers pass public tracked-body views only; `MjData`, `mujoco_warp.Data`,
Warp arrays, pointers, and streams never cross the ray-query boundary.

## MotrixSim profile (#301)

`motrixsim-core>=1.0.0` publishes cp311–cp313 wheels and is installed by both
the `motrix` extra and the default dev group on Python 3.11–3.13:

```bash
uv sync --extra motrix
uv run pytest tests/test_motrix.py -q
```

Usage mirrors the mjwarp profile; the input is a loaded `motrixsim.SceneModel`:

```python
import motrixsim as ms
from uniray.backends.motrix import build_collision_description, create_ray_caster

model = ms.load_mjcf_str(SCENE_XML)          # or ms.load_model(path)
collision = build_collision_description(model)  # cold path, plain NumPy out
caster = create_ray_caster(model, num_envs=256, num_rays=512)  # build + bind
```

The builder reads the **compiled** `SceneModel`, never the source MJCF:
Motrix compiles the source, its fragments, and its generated terrain into one
native scene, and that scene is not the source (heightfield elevations are
renormalized and their rows are flipped). A scene without a body is a
world-only axis.

### Consumer pose mapping (pose-sync profile)

The hot path is device-resident, exactly like the other profiles — nothing
Motrix-side runs per frame. Consumers read link poses from their `SceneData`
and construct the full tensor pose view on the caster's device:

```python
import torch
from unisim import PoseTensorView

data = ms.SceneData(model)
link_poses = np.asarray(model.get_link_poses(data))  # (num_links, 7), xyz + xyzw
body_pos = np.concatenate([np.zeros((1, 3)), link_poses[:, :3]])[None]
link_quat_wxyz = link_poses[:, 3:7][:, [3, 0, 1, 2]]  # xyzw -> wxyz
body_quat = np.concatenate([[[1.0, 0.0, 0.0, 0.0]], link_quat_wxyz])[None]
caster.update_pose_tensor(
    PoseTensorView(
        collision.scene.body_names,
        torch.as_tensor(body_pos, dtype=torch.float32, device=caster_device),
        torch.as_tensor(body_quat, dtype=torch.float32, device=caster_device),
    )
)
```

MotrixSim links are the rigid bodies; the world is not a link, so the
descriptor numbers the world body 0 and link `i` as body `i + 1`, named by its
link name. Note `get_link_poses` at init returns the origin for a free joint —
MotrixSim does not seed the joint from the XML body `pos` the way MuJoCo's
`qpos0` does (verified on 1.0.0).

### Capability audit

Each row is justified by a test in `tests/test_motrix.py` or by a probe of the
SDK (motrixsim-core 1.0.0, probed on RTX 4090 / Linux x86_64). "Exact" means
the caster's answer equals the engine's own `SceneModel.raycast_closest`.

| Geometry kind | Support | Evidence / notes |
|---|---|---|
| Infinite plane (`Shape.InfinitePlane`) | **exact** | Maps to the contract's infinite double-sided plane; trace test |
| Finite plane (`Shape.Plane`) | **exact** | The engine raycasts it as the infinite plane: a ray 100 m outside a 1×1 plane hits at the same distance as one over its centre (probed). The projection serves the infinite plane and drops the size |
| Sphere / cuboid / capsule / cylinder / ellipsoid | **exact** | Same size conventions as MuJoCo (radius, half extents, `(radius, half_length)`, radii); capsule z-axis alignment verified via `get_local_aabb`; descriptor + trace tests |
| HField (`Shape.HField`) | **exact** | Triangulated from the compiled `HField.height_matrix` as the double-sided top surface. `tests/test_motrix.py::test_heightfield_rays_match_the_engine_from_every_side` compares 165 rays from above, below, and every side with `raycast_closest`: identical hit masks and distances |
| Mesh (`Shape.Mesh`) | **unsupported, fails closed** | motrixsim-core 1.0.0 exposes no mesh vertex/face introspection (`GeomMesh` offers only `mesh_name`/scale/transform/AABB; `SceneModel` has no mesh data getter). Building from the AABB would silently change the collision world, so the descriptor build raises `UnsupportedCapabilityError` (test-pinned) |
| SDF (`Shape.Sdf`) | **unsupported, fails closed** | No contract equivalent |
| Profile: pose-sync | **implemented** | Tensor body-pose sync through `update_pose_tensor`, shared caster; link-pose mapping above is test-pinned |
| Profile: native | **not used on the hot path** | `SceneModel.raycast_closest` is a single-ray API (`motrixsim.low.enable_immediate_raycast`); uniray batches with its own kernels and uses the native raycast only as the test reference |
| Outputs | as uniray core | distance/hit/geom_id/body_id/hit_point and optional normals are exact; rich filters and `min_distance` follow the shared core contract |

### MuJoCo-vs-MotrixSim semantic differences found

1. **Hfield height normalization**: MuJoCo computes heights as
   `elevation * z_scale` raw; MotrixSim renormalizes to
   `(elevation − min) / (max − min) * z_scale` (probed: elevation range
   1..4 with z scale 0.5 yields heights 0..0.5). The projection consumes the
   compiled `height_matrix` directly, so it matches the **MotrixSim**
   collision world — scenes sharing one MJCF produce *different* terrains in
   the two engines, by the engines' own choice.
2. **Hfield solid**: `mj_ray` intersects a closed solid (top surface, skirt
   walls, base box), which the MuJoCo projections build. The Motrix ray test
   reads the double-sided top surface only: a ray from below reaches it from
   underneath, and a ray from the side below the surface misses (measured
   against `raycast_closest`; every solid form disagrees on side rays). The
   Motrix projection builds the surface.
3. **Quaternion convention**: MotrixSim poses are `(x, y, z, qx, qy, qz,
   qw)` (xyzw); MuJoCo and the contract are wxyz. Converted on the cold
   path (descriptor) and required in the consumer pose mapping above.
4. **Bodies vs links**: MotrixSim's rigid bodies are links (the world is
   not one); `num_bodies = num_links + 1` with world at index 0.
5. **Free-joint init**: `get_link_poses` at init returns the origin for a
   free joint; MotrixSim does not seed from the XML body `pos` (MuJoCo's
   `qpos0` does).
6. **Geom and link naming**: MJCF geom and body names are optional and come
   back as `None`; the fail-closed diagnostics fall back to the geom index,
   and an unnamed link takes its `body_<i + 1>` alias.

### MotrixSim environment notes

- `motrixsim-core>=1.0.0` initializes fine on this machine (RTX 4090,
  driver 13.0); scene loading and descriptor extraction are host-side, and
  uniray's caster runs on warp as usual — no MotrixSim GPU requirement was
  hit.
- The builders never touch `SceneData`; it appears only in the *consumer*
  pose mapping (and in tests).

## Fail-closed surface (shared by mjbatch)
- Unknown geom types, a mesh Motrix cannot expose, and an SDF geom raise
  `UnsupportedCapabilityError` at descriptor build, naming the geometry;
  hfields are supported via cold-path triangulation.
- A `unisim-core` that predates the projections raises
  `OptionalDependencyError` naming the upgrade, instead of an `ImportError`
  from inside a builder.
- The legacy `device_output=True` creation kwarg fails closed; the supported
  tensor profile is selected through `bind_pose_layout` after materialization.
- Dynamic geometry has no hot-path API: a second `materialize` fails, and
  mesh/hfield/geom-data changes require the explicit cold-path `rebuild`
  (`rebuild_caster_from_mjwarp` for the mjwarp profile), declared through
  `RayCasterCapabilities.supports_rebuild`.
- `mujoco_warp` missing → `OptionalDependencyError` naming the extra;
  `import uniray`, `uniray.backends.mjwarp`, and factory discovery are unaffected.

## Known limitations

- The mjwarp profile reads the **static model only**; it never touches
  `mjwarp.Data` — per-frame physics state enters exclusively through
  `update_pose_tensor` poses.
- Model fields are sourced in float32 on the mjwarp profile (vs float64 from
  `MjModel`); observable descriptor difference is ≤ ~3e-8 and below the
  caster's own float32 device precision.
