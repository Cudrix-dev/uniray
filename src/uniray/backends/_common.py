"""Small backend-neutral checks shared by cold-path descriptor adapters."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

from unisim.errors import OptionalDependencyError, UnsupportedCapabilityError
from unisim.perception.ray_query import RayCollisionDescription


def require_rebuildable_caster(caster: Any) -> Any:
    """Accept either native runtime without importing its optional SDK."""
    from .metal import MetalRayCaster
    from .warp import WarpRayCaster

    if not isinstance(caster, (WarpRayCaster, MetalRayCaster)):
        raise TypeError(
            "caster must be a WarpRayCaster or MetalRayCaster, "
            f"got {type(caster).__name__}"
        )
    return caster


def unisim_projection(module: str, name: str) -> Any:
    """Return one public UniSim projection, or report a unisim-core that predates it.

    uniray holds no engine-to-contract conversion of its own (#632): every
    native builder delegates to the projection UniSim owns. The import stays
    inside the builder so that ``import uniray`` never pulls a projection in.
    """
    try:
        projection = getattr(import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise OptionalDependencyError(
            f"uniray projects native models through '{module}.{name}', which the installed "
            "unisim-core does not provide; upgrade unisim-core to a release that carries the "
            "perception co-design (unilabsim/unisim#632)"
        ) from error
    return projection


def project_collision(
    model_label: str, project: Callable[[], RayCollisionDescription]
) -> RayCollisionDescription:
    """Run one UniSim projection and report geometry it cannot read as fail-closed.

    The projections raise ``NotImplementedError`` for geometry they refuse.
    uniray reports it as the ``UnsupportedCapabilityError`` its callers catch;
    no geometry is dropped or substituted on the way.
    """
    try:
        return project()
    except NotImplementedError as error:
        raise UnsupportedCapabilityError(
            f"uniray does not support this {model_label}: {error}. "
            "No geometry was dropped or substituted; remove the unsupported geometry or use "
            "a different profile"
        ) from error


__all__ = ["project_collision", "require_rebuildable_caster", "unisim_projection"]
