"""Cold-path ``mujoco.MjModel`` → collision descriptor builder.

UniSim owns the conversion from a physics-engine model to the perception
contracts (#632); the MuJoCo-family projection is
``unisim.backend.ray_scene.ray_collision_from_mujoco_model``. This module is
the uniray entry point for a caller that holds a native model and no backend:
it checks its input, delegates to that projection, and reports geometry the
projection cannot read as the fail-closed
:class:`~unisim.errors.UnsupportedCapabilityError`. A caller that owns a
backend binds plugins through ``unisim.perception.PerceptionStack`` or
``backend.get_ray_collision_description()`` and never builds a descriptor
here.

The result is the descriptor every UniSim MuJoCo-family backend serves:
collision-enabled geoms only (``contype`` or ``conaffinity`` nonzero), public
body names (the world is ``world``, a named body keeps its name, an unnamed
one is ``body_<i>``), geom names and group tags, and mesh and heightfield
assets closed into the solid ``mj_ray`` intersects.

The ``mujoco`` import is lazy and confined to the input check; the hot path
(``update_pose``/``trace``) never sees an ``MjModel`` or ``MjData``.
"""

from __future__ import annotations

from typing import Any

from unisim.errors import OptionalDependencyError
from unisim.perception.ray_query import RayCollisionDescription

from ._common import project_collision, unisim_projection


def build_collision_description(mj_model: Any) -> RayCollisionDescription:
    """Read a ``mujoco.MjModel`` once and freeze it into a collision descriptor.

    The descriptor is the UniSim projection of the model: collision-enabled
    geoms on their public body axis, heightfields triangulated once in the
    geom-local frame as the solid ``mj_ray`` intersects, and bound as static
    meshes. Geometry the projection cannot read fails closed with
    :class:`~unisim.errors.UnsupportedCapabilityError`.
    """
    try:
        import mujoco
    except ImportError as error:
        raise OptionalDependencyError(
            "uniray.backends.mjbatch requires the optional dependency 'mujoco>=3.2.0', "
            "which is not installed; install the 'uni-ray[mujoco]' extra to build "
            "collision descriptors from an MjModel"
        ) from error
    if not isinstance(mj_model, mujoco.MjModel):
        raise TypeError(f"mj_model must be a mujoco.MjModel, got {type(mj_model).__name__}")
    return project_collision(
        "MuJoCo model",
        lambda: unisim_projection("unisim.backend.ray_scene", "ray_collision_from_mujoco_model")(
            mj_model
        ),
    )


def rebuild_caster_from_model(caster: Any, mj_model: Any) -> RayCollisionDescription:
    """Re-read an updated ``MjModel`` and rebuild ``caster``'s scene (cold path).

    Convenience for geometry randomization: mutate geom sizes/local poses,
    hfield or mesh data in the model, then call this instead of recreating
    the caster. Equivalent to ``caster.rebuild(build_collision_description(
    mj_model))``; returns the rebuilt descriptor. Never invoked by
    ``update_pose``/``trace`` — the hot path only accepts body poses.
    """
    from ._common import require_rebuildable_caster

    require_rebuildable_caster(caster)
    collision = build_collision_description(mj_model)
    caster.rebuild(collision)
    return collision


__all__ = [
    "build_collision_description",
    "rebuild_caster_from_model",
]
