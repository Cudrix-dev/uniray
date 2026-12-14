"""Cold-path ``mujoco_warp.Model`` → collision descriptor builder (#300).

UniSim owns the conversion from a physics-engine model to the perception
contracts (#632); the Warp projection is
``unisim.backend.mjwarp.ray_scene.ray_collision_from_mujoco_warp_model``,
which snapshots the Warp arrays of a compiled ``mujoco_warp.Model`` (e.g.
from ``mujoco_warp.put_model``) into the model protocol the MuJoCo-family
projection reads. This module is the uniray entry point for a caller that
holds a Warp model and no backend: it checks its input, delegates to that
projection, and reports geometry the projection cannot read as the
fail-closed :class:`~unisim.errors.UnsupportedCapabilityError`. A caller that
owns a backend binds plugins through ``unisim.perception.PerceptionStack`` or
``backend.get_ray_collision_description()`` and never builds a descriptor
here.

The result is the MuJoCo projection of the source model, with the two
differences a nameless Warp model carries: a body other than the world has
its ``body_<i>`` alias and an asset is identified by its index. Values are
float32 on the Warp side. The descriptor is plain NumPy and the caster a
plain :class:`unisim.perception.ray_query.RayCaster`; no warp or
``mujoco_warp`` type leaks into either. The ``mujoco_warp`` import is lazy
and confined to the input check.

Pose boundary: this module builds a descriptor and never reads a
``mujoco_warp.Data``. Body poses reach the caster on the hot path through the
tensor contract only: a UniSim MJWarp backend publishes its device-resident
pose view through ``unisim.perception.PerceptionStack``, which the caster
aliases without a transfer; see docs/backends.md for the evaluation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from unisim.errors import OptionalDependencyError
from unisim.perception.ray_query import RayCollisionDescription

from ._common import project_collision, unisim_projection

if TYPE_CHECKING:
    from unisim.perception.ray_query import RayCaster


def _import_mujoco_warp() -> Any:
    try:
        import mujoco_warp
    except ImportError as error:
        raise OptionalDependencyError(
            "uniray.backends.mjwarp requires the optional dependency 'mujoco-warp>=3.2.0', "
            "which is not installed; install it to build collision descriptors "
            "from a mujoco_warp.Model"
        ) from error
    return mujoco_warp


def build_collision_description(mjw_model: Any) -> RayCollisionDescription:
    """Read a ``mujoco_warp.Model`` once and freeze it into a collision descriptor.

    Same semantics as ``uniray.backends.mjbatch.build_collision_description``:
    collision-enabled geoms on their public body axis, heightfields
    triangulated once in the geom-local frame and bound as static meshes, and
    geometry the projection cannot read reported as
    :class:`~unisim.errors.UnsupportedCapabilityError`. The model's warp
    arrays are copied to host NumPy here and never touched again; no
    ``mujoco_warp.Data`` is involved at any point.
    """
    mujoco_warp = _import_mujoco_warp()
    if not isinstance(mjw_model, mujoco_warp.Model):
        raise TypeError(f"mjw_model must be a mujoco_warp.Model, got {type(mjw_model).__name__}")
    return project_collision(
        "mujoco_warp model",
        lambda: unisim_projection(
            "unisim.backend.mjwarp.ray_scene", "ray_collision_from_mujoco_warp_model"
        )(mjw_model),
    )


def create_ray_caster(
    mjw_model: Any,
    num_envs: int = 1,
    num_rays: int = 1,
    **kwargs: Any,
) -> RayCaster:
    """Build the descriptor from ``mjw_model`` and return a bound caster.

    Convenience for the mjwarp profile: equivalent to
    ``uniray.create_ray_caster(num_envs, num_rays, collision=
    build_collision_description(mjw_model), **kwargs)`` followed by
    ``materialize``. The returned object is a plain
    :class:`unisim.perception.ray_query.RayCaster`; body poses are the contract-specified
    identity until the first ``update_pose``.
    """
    import uniray

    collision = build_collision_description(mjw_model)
    caster = uniray.create_ray_caster(
        num_envs=num_envs, num_rays=num_rays, collision=collision, **kwargs
    )
    caster.materialize(collision.scene)
    return caster


def rebuild_caster_from_mjwarp(caster: Any, mjw_model: Any) -> RayCollisionDescription:
    """Re-read an updated ``mujoco_warp.Model`` and rebuild ``caster``'s scene.

    The mjwarp-profile counterpart of
    ``uniray.backends.mjbatch.rebuild_caster_from_model``: geometry randomization
    produces a fresh ``mujoco_warp.Model`` (``mujoco_warp.put_model`` on the
    mutated MjModel), which this binds through the explicit cold-path
    ``rebuild``. Never invoked by ``update_pose``/``trace``.
    """
    from ._common import require_rebuildable_caster

    require_rebuildable_caster(caster)
    collision = build_collision_description(mjw_model)
    caster.rebuild(collision)
    return collision


__all__ = [
    "build_collision_description",
    "create_ray_caster",
    "rebuild_caster_from_mjwarp",
]
