"""Cold-path ``motrixsim.SceneModel`` → collision descriptor builder (#301).

UniSim owns the conversion from a physics-engine model to the perception
contracts (#632); the Motrix projection is
``unisim.backend.motrix.ray_scene.ray_collision_from_motrix_scene``, which
reads a loaded ``motrixsim.SceneModel`` (e.g. from ``motrixsim.load_model`` or
``load_mjcf_str``). This module is the uniray entry point for a caller that
holds the native scene and no backend: it checks its input, delegates to that
projection, and reports geometry the projection cannot read as the
fail-closed :class:`~unisim.errors.UnsupportedCapabilityError`. A caller that
owns a backend binds plugins through ``unisim.perception.PerceptionStack`` or
``backend.get_ray_collision_description()`` and never builds a descriptor
here. The caster, the pose-sync contract, and the hot path are identical for
all profiles, and no ``motrixsim`` API is touched after descriptor
construction.

What the compiled ``SceneModel`` is, verified against the Motrix runtime and
pinned by tests/test_motrix.py:

- It is not the source MJCF. Motrix compiles the source, its fragments, and
  its generated terrain into one native scene; heightfield elevations are
  renormalized and their rows are flipped, so re-parsing the source would
  describe a different world.
- Geom ``local_pose`` is ``(x, y, z, qx, qy, qz, qw)``; the contract uses wxyz
  quaternions, so the quat part is reordered.
- MotrixSim links are the rigid bodies; the world is not a link. The
  descriptor numbers the world body 0, named ``world``, and link ``i`` as body
  ``i + 1``, named by its link name (``body_<i + 1>`` for an unnamed link).
  Consumers read link poses via ``SceneModel.get_link_poses(data)``
  (``(num_links, 7)``, xyz + xyzw), prepend the identity world row, convert
  to wxyz, and pass them to ``update_pose`` in the order of
  ``descriptor.scene.body_names`` — the pose-sync profile.
- Only collision geoms are projected: a geom Motrix marks visual-only has no
  collision group or affinity and is dropped, as the engine drops it.
- A heightfield is triangulated from the compiled ``HField.height_matrix``
  (metres, row 0 at y = −ry, col 0 at x = −rx) as the double-sided top
  surface the Motrix ray test reads: MotrixSim has none of the skirt walls and
  base box ``mj_ray`` intersects.
- ``Shape.Mesh`` fails closed: motrixsim-core 1.0.0 exposes no mesh
  vertex/face introspection (only name/AABB), so a mesh descriptor cannot be
  built without silently changing the collision world. ``Shape.Sdf`` and an
  unknown shape have no contract equivalent and likewise fail closed. A
  ``Shape.Plane`` compiles to the infinite plane and collides as one, so its
  source size is not geometry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from unisim.errors import OptionalDependencyError
from unisim.perception.ray_query import RayCollisionDescription

from ._common import project_collision, unisim_projection

if TYPE_CHECKING:
    from unisim.perception.ray_query import RayCaster


def _import_motrixsim() -> Any:
    try:
        import motrixsim
    except ImportError as error:
        raise OptionalDependencyError(
            "uniray.backends.motrix requires the optional dependency 'motrixsim-core==1.0.0', "
            "which is not installed; install the 'uniray[motrix]' extra (see docs/backends.md)"
        ) from error
    return motrixsim


def _link_names(scene_model: Any) -> tuple[str, ...]:
    """Name every link body in link-index order: its link name, or ``body_<i + 1>``.

    Motrix spells an unnamed link ``None``; the alias is the one the
    MuJoCo-family projection gives an unnamed body.
    """
    return tuple(
        str(link.name) if link.name else f"body_{int(link.index) + 1}" for link in scene_model.links
    )


def build_collision_description(scene_model: Any) -> RayCollisionDescription:
    """Read a ``motrixsim.SceneModel`` once and freeze it into a descriptor.

    The descriptor is the UniSim projection of the compiled scene: collision
    geoms on their public body axis and heightfields triangulated once from
    the compiled ``height_matrix`` as the surface the engine raycasts.
    Unsupported shapes (mesh, SDF, unknown) fail closed with
    :class:`unisim.errors.UnsupportedCapabilityError`; nothing is silently
    dropped or replaced.
    """
    motrixsim = _import_motrixsim()
    if not isinstance(scene_model, motrixsim.SceneModel):
        raise TypeError(
            f"scene_model must be a motrixsim.SceneModel, got {type(scene_model).__name__}"
        )
    return project_collision(
        "Motrix scene",
        lambda: unisim_projection(
            "unisim.backend.motrix.ray_scene", "ray_collision_from_motrix_scene"
        )(scene_model, link_names=_link_names(scene_model)),
    )


def create_ray_caster(
    scene_model: Any,
    num_envs: int = 1,
    num_rays: int = 1,
    **kwargs: Any,
) -> RayCaster:
    """Build the descriptor from ``scene_model`` and return a bound caster.

    Convenience for the MotrixSim profile: equivalent to
    ``uniray.create_ray_caster(num_envs, num_rays, collision=
    build_collision_description(scene_model), **kwargs)`` followed by
    ``materialize``. The returned object is a plain
    :class:`unisim.perception.ray_query.RayCaster`; body poses are the contract-specified
    identity until the first ``update_pose``.
    """
    import uniray

    collision = build_collision_description(scene_model)
    caster = uniray.create_ray_caster(
        num_envs=num_envs, num_rays=num_rays, collision=collision, **kwargs
    )
    caster.materialize(collision.scene)
    return caster


def rebuild_caster_from_motrix(caster: Any, scene_model: Any) -> RayCollisionDescription:
    """Re-read an updated ``motrixsim.SceneModel`` and rebuild ``caster``'s scene.

    The MotrixSim-profile counterpart of
    ``uniray.backends.mjbatch.rebuild_caster_from_model``: geometry randomization
    produces a fresh ``SceneModel``, which this binds through the explicit
    cold-path ``rebuild``. Never invoked by ``update_pose``/``trace``.
    """
    from ._common import require_rebuildable_caster

    require_rebuildable_caster(caster)
    collision = build_collision_description(scene_model)
    caster.rebuild(collision)
    return collision


__all__ = [
    "build_collision_description",
    "create_ray_caster",
    "rebuild_caster_from_motrix",
]
